"""Optional, local-only LoRA fine-tuning for an authorized Capri SFT export.

Install compatible torch, transformers, and peft packages in the training
environment. Model weights must already exist locally; this module never
downloads model files, accesses the network, or exposes the test partition to the trainer.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .adaptation import (
    TrainingAuthorization,
    check_training_authorization,
    check_training_export_active,
    hash_local_model_directory,
    load_authorized_partition,
)
from .learning import LearningDataError, LearningStore


def _positive_int(value: object, label: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise LearningDataError(f"{label} must be an integer between 1 and {maximum}")
    return value


def _finite_number(value: object, label: str, minimum: float, maximum: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise LearningDataError(f"{label} must be a finite number between {minimum} and {maximum}")
    return float(value)


def _tokenize_example(tokenizer: Any, prompt: str, completion: str, max_length: int) -> dict[str, list[int]]:
    if not isinstance(prompt, str) or not isinstance(completion, str) or not completion:
        raise LearningDataError("every SFT example needs a prompt and non-empty completion")

    if getattr(tokenizer, "chat_template", None):
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion},
            ],
            tokenize=True,
            add_generation_prompt=False,
        )
        prompt_ids = list(prompt_ids)
        full_ids = list(full_ids)
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise LearningDataError("tokenizer chat template does not preserve the prompt prefix")
        completion_ids = full_ids[len(prompt_ids):]
    else:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        completion_ids = tokenizer.encode(completion, add_special_tokens=False)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise LearningDataError("the local tokenizer must define an EOS token")
    if not completion_ids:
        raise LearningDataError("completion produced no trainable tokens")
    if completion_ids[-1] != eos_id:
        completion_ids.append(eos_id)

    if len(completion_ids) >= max_length:
        completion_ids = completion_ids[:max_length]
        prompt_ids = []
    elif len(prompt_ids) + len(completion_ids) > max_length:
        prompt_ids = prompt_ids[-(max_length - len(completion_ids)):]
    input_ids = list(prompt_ids) + list(completion_ids)
    labels = ([-100] * len(prompt_ids)) + list(completion_ids)
    if not input_ids or not any(label != -100 for label in labels):
        raise LearningDataError("tokenized example contains no completion targets")
    return {"input_ids": input_ids, "labels": labels}


def _collate(batch: list[dict[str, list[int]]], pad_token_id: int, torch: Any) -> dict[str, Any]:
    width = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_mask = []
    labels = []
    for item in batch:
        padding = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * padding)
        attention_mask.append([1] * len(item["input_ids"]) + [0] * padding)
        labels.append(item["labels"] + [-100] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _evaluate(model: Any, loader: Any, device: Any, torch: Any) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            moved = {key: value.to(device) for key, value in batch.items()}
            loss = model(**moved).loss
            numeric_loss = float(loss.detach().cpu())
            if not math.isfinite(numeric_loss):
                raise LearningDataError("validation produced a non-finite loss")
            total_loss += numeric_loss
            batches += 1
    if not batches:
        raise LearningDataError("validation partition is empty")
    return total_loss / batches


def run_local_lora_sft(
    store: LearningStore,
    artifact_path: str | Path,
    authorization: TrainingAuthorization,
    *,
    model_path: str | Path,
    output_dir: str | Path,
    epochs: int = 1,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 0.0002,
    max_length: int = 1024,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    seed: int = 42,
    device: str = "auto",
    max_train_examples: int = 10_000,
    max_validation_examples: int = 2_000,
) -> dict[str, object]:
    """Fine-tune a locally cached causal LM with LoRA; never exposes test rows.

    The output is a new adapter directory, never an in-place base-model edit.
    A successful return is a completed training run, not evidence of improved
    capability. A separate frozen holdout evaluation is still required.
    """
    epochs = _positive_int(epochs, "epochs", 10)
    batch_size = _positive_int(batch_size, "batch_size", 128)
    gradient_accumulation_steps = _positive_int(
        gradient_accumulation_steps, "gradient_accumulation_steps", 1024,
    )
    max_length = _positive_int(max_length, "max_length", 8192)
    if max_length < 8:
        raise LearningDataError("max_length must be at least 8 tokens")
    lora_rank = _positive_int(lora_rank, "lora_rank", 256)
    lora_alpha = _positive_int(lora_alpha, "lora_alpha", 4096)
    seed = _positive_int(seed, "seed", 2**31 - 1)
    max_train_examples = _positive_int(max_train_examples, "max_train_examples", 1_000_000)
    max_validation_examples = _positive_int(
        max_validation_examples, "max_validation_examples", 1_000_000,
    )
    learning_rate = _finite_number(learning_rate, "learning_rate", 1e-8, 1.0)
    lora_dropout = _finite_number(lora_dropout, "lora_dropout", 0.0, 0.999)
    if device not in ("auto", "cpu", "cuda"):
        raise LearningDataError("device must be auto, cpu, or cuda")

    check_training_authorization(store, artifact_path, authorization)
    base_path = Path(model_path)
    target_path = Path(output_dir)
    if base_path.is_symlink() or not base_path.is_dir():
        raise LearningDataError("model_path must be an existing local model directory")
    if hash_local_model_directory(base_path) != authorization.model_artifact_sha256:
        raise LearningDataError("local model bytes do not match the authorized model artifact")
    if target_path.exists() or target_path.is_symlink():
        raise LearningDataError("output_dir must not already exist")
    parent_path = target_path.parent
    if parent_path.exists() and (
        parent_path.is_symlink()
        or os.path.realpath(parent_path) != os.path.abspath(parent_path)
    ):
        raise LearningDataError("output parent must not contain symlink ancestors")
    parent_path.mkdir(parents=True, exist_ok=True)
    if parent_path.is_symlink() or os.path.realpath(parent_path) != os.path.abspath(parent_path):
        raise LearningDataError("output parent must not contain symlink ancestors")
    if target_path.resolve().is_relative_to(base_path.resolve()):
        raise LearningDataError("adapter output must not be inside the base model directory")

    train_rows = load_authorized_partition(
        store, artifact_path, authorization,
        partition="train", max_examples=max_train_examples,
    )
    validation_rows = load_authorized_partition(
        store, artifact_path, authorization,
        partition="validation", max_examples=max_validation_examples,
    )

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from torch.utils.data import DataLoader
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local LoRA training requires compatible torch, transformers, and peft packages"
        ) from exc

    if device == "cuda" and not torch.cuda.is_available():
        raise LearningDataError("CUDA was requested but is not available")
    selected_device = torch.device(
        "cuda" if device == "cuda" or (device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # local_files_only=True and trust_remote_code=False prevent implicit downloads
    # and execution of repository-provided model code.
    tokenizer = AutoTokenizer.from_pretrained(
        str(base_path), local_files_only=True, trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise LearningDataError("tokenizer needs a pad token or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_items = [
        _tokenize_example(tokenizer, row["prompt"], row["completion"], max_length)
        for row in train_rows
    ]
    validation_items = [
        _tokenize_example(tokenizer, row["prompt"], row["completion"], max_length)
        for row in validation_rows
    ]
    collate = lambda batch: _collate(batch, tokenizer.pad_token_id, torch)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_items, batch_size=batch_size, shuffle=True,
        generator=generator, collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_items, batch_size=batch_size, shuffle=False, collate_fn=collate,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(base_path), local_files_only=True, trust_remote_code=False,
    )
    candidate_modules = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "query_key_value",
    }
    available_modules = {
        name.rsplit(".", 1)[-1]
        for name, _module in model.named_modules()
        if "." in name
    }
    target_modules = sorted(candidate_modules.intersection(available_modules))
    if not target_modules:
        raise LearningDataError(
            "could not identify supported attention/MLP projection modules for LoRA"
        )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        ),
    )
    model.to(selected_device)
    model.config.use_cache = False
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_names = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable or not trainable_names:
        raise LearningDataError("LoRA configuration produced no trainable parameters")
    if any("lora_" not in name for name in trainable_names):
        raise LearningDataError("only LoRA adapter parameters may be trainable")

    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    total_steps = epochs * math.ceil(len(train_loader) / gradient_accumulation_steps)
    warmup_steps = max(0, min(total_steps // 20, total_steps - 1))

    def schedule(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        remaining = max(0, total_steps - step)
        decay_steps = max(1, total_steps - warmup_steps)
        return float(remaining) / float(decay_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    epoch_metrics: list[dict[str, float]] = []
    staging = Path(tempfile.mkdtemp(prefix=f".{target_path.name}.staging-", dir=target_path.parent))
    try:
        optimizer_steps = 0
        for epoch in range(epochs):
            check_training_authorization(store, artifact_path, authorization)
            if hash_local_model_directory(base_path) != authorization.model_artifact_sha256:
                raise LearningDataError("base model changed during the training run")
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_train_loss = 0.0
            batch_count = len(train_loader)
            for batch_index, batch in enumerate(train_loader):
                check_training_export_active(store, authorization)
                moved = {key: value.to(selected_device) for key, value in batch.items()}
                loss = model(**moved).loss
                numeric_loss = float(loss.detach().cpu())
                if not math.isfinite(numeric_loss):
                    raise LearningDataError("training produced a non-finite loss")
                total_train_loss += numeric_loss
                group_start = (batch_index // gradient_accumulation_steps) * gradient_accumulation_steps
                group_size = min(
                    gradient_accumulation_steps,
                    batch_count - group_start,
                )
                (loss / group_size).backward()
                is_group_end = (
                    (batch_index + 1) % gradient_accumulation_steps == 0
                    or batch_index + 1 == batch_count
                )
                if is_group_end:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1

            validation_loss = _evaluate(model, validation_loader, selected_device, torch)
            epoch_metrics.append({
                "epoch": float(epoch + 1),
                "train_loss": total_train_loss / batch_count,
                "validation_loss": validation_loss,
            })

        model.save_pretrained(staging, safe_serialization=True)
        tokenizer.save_pretrained(staging)
        manifest = {
            "schema": "capri.lora-run.v1",
            "export_id": authorization.export_id,
            "artifact_sha256": authorization.artifact_sha256,
            "model_artifact_sha256": authorization.model_artifact_sha256,
            "review_digest": authorization.review_digest,
            "model_id": authorization.model_id,
            "license_id": authorization.license_id,
            "authorization_ref": authorization.authorization_ref,
            "base_model_local_path_name": base_path.name,
            "training_partition": "train",
            "evaluation_partition": "validation",
            "test_partition_exposed": False,
            "train_examples": len(train_items),
            "validation_examples": len(validation_items),
            "epochs": epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": target_modules,
            "seed": seed,
            "device": str(selected_device),
            "optimizer_steps": optimizer_steps,
            "epoch_metrics": epoch_metrics,
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "peft_version": importlib.metadata.version("peft"),
        }
        manifest_bytes = json.dumps(
            manifest, sort_keys=True, ensure_ascii=True, indent=2,
        ).encode("utf-8")
        (staging / "capri_training_run.json").write_bytes(manifest_bytes)
        with (staging / "capri_training_run.json").open("rb") as stream:
            manifest_hash = hashlib.sha256(stream.read()).hexdigest()

        # Revoke/modify checks immediately before publishing the adapter.
        load_authorized_partition(
            store, artifact_path, authorization,
            partition="train", max_examples=max_train_examples,
        )
        if hash_local_model_directory(base_path) != authorization.model_artifact_sha256:
            raise LearningDataError("base model changed before adapter publication")
        os.replace(staging, target_path)
        return {
            "trained": True,
            "adapter_path": str(target_path),
            "manifest_sha256": manifest_hash,
            "train_examples": len(train_items),
            "validation_examples": len(validation_items),
            "optimizer_steps": optimizer_steps,
            "epoch_metrics": epoch_metrics,
            "test_partition_exposed": False,
        }
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
