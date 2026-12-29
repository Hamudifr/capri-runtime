"""Phase-5 host policy seam (#246): explicit mode, no silent downgrade."""
from __future__ import annotations
from .checkpoint_writer import CheckpointWriter, CheckpointWriterError
_REQUIRED=("store","signer","verifier","scope_id","registry_position","lifecycle_position","registry_anchor_head","lifecycle_anchor_head","fencing_epoch","fence","pending_markers")
class CheckpointHostPolicy:
    def __init__(self, *, mode, **components):
        if mode not in ("local_only","checkpointed"):
            raise CheckpointWriterError("mode must be explicitly local_only or checkpointed")
        self.mode=mode; self._writer=None
        supplied={k for k,v in components.items() if v is not None}
        unknown=supplied-set(_REQUIRED)-{"clock","min_interval_seconds","min_sequence_advance","max_cas_retries"}
        if unknown: raise CheckpointWriterError(f"unknown components: {sorted(unknown)}")
        if mode=="local_only":
            if supplied: raise CheckpointWriterError("local_only with checkpoint components is ambiguous")
            return
        missing=[k for k in _REQUIRED if components.get(k) is None]
        if missing: raise CheckpointWriterError(f"checkpointed missing components: {missing}")
        self._writer=CheckpointWriter(**components)
    def status(self):
        if self.mode=="local_only":
            return {"mode":"local_only","assurance":"host-local-consistency-only","authentic":False}
        h=self._writer.health()
        return {"mode":"checkpointed","assurance":"checkpointed","health":h.status,"last_generation":h.last_generation}
    def write_once(self):
        if self._writer is None: raise CheckpointWriterError("local_only cannot write checkpoints")
        return self._writer.write_once()
