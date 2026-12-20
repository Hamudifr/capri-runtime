"""Safe, bounded Discord webhook delivery for the GitHub Actions relay."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit


MAX_MESSAGE_LENGTH = 2_000
MAX_RESPONSE_BYTES = 64 * 1024
_CONNECT_TIMEOUT_SECONDS = "5"
_TOTAL_TIMEOUT_SECONDS = "20"
_WEBHOOK_PATH = re.compile(
    r"/api/webhooks/[0-9]{17,20}/[A-Za-z0-9._-]{20,}\Z"
)
_MESSAGE_ID = re.compile(r"[0-9]{17,20}\Z")


class DiscordRelayError(RuntimeError):
    """Raised when a Discord delivery cannot be safely confirmed."""


def validate_webhook_url(value: str) -> str:
    """Accept only the canonical HTTPS Discord incoming-webhook route."""
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(ord(char) < 0x20 or ord(char) == 0x7F for char in value)
    ):
        raise DiscordRelayError("invalid Discord webhook configuration")
    try:
        parsed = urlsplit(value)
    except ValueError:
        raise DiscordRelayError("invalid Discord webhook configuration") from None
    if (
        parsed.scheme != "https"
        or parsed.netloc not in {"discord.com", "discord.com:443"}
        or parsed.query
        or parsed.fragment
        or not _WEBHOOK_PATH.fullmatch(parsed.path)
    ):
        raise DiscordRelayError("invalid Discord webhook configuration")
    return value


def build_payload(content: str, username: str = "") -> dict[str, Any]:
    """Build a bounded payload with mention parsing explicitly disabled."""
    if not isinstance(content, str) or not content or len(content) > MAX_MESSAGE_LENGTH:
        raise DiscordRelayError("Discord message content is invalid or too long")
    if not isinstance(username, str) or len(username) > 80:
        raise DiscordRelayError("Discord username is invalid")
    payload: dict[str, Any] = {
        "content": content,
        "allowed_mentions": {"parse": []},
    }
    if username:
        payload["username"] = username
    return payload


def validate_response(status: int, body: bytes) -> str:
    """Require a persisted Discord message object, not merely an HTTP success."""
    if type(status) is not int or status != 200:
        raise DiscordRelayError("Discord did not confirm message persistence")
    if not isinstance(body, bytes) or len(body) > MAX_RESPONSE_BYTES:
        raise DiscordRelayError("Discord response is invalid")
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise DiscordRelayError("Discord response is invalid") from None
    if not isinstance(payload, dict):
        raise DiscordRelayError("Discord response is invalid")
    message_id = payload.get("id")
    if not isinstance(message_id, str) or not _MESSAGE_ID.fullmatch(message_id):
        raise DiscordRelayError("Discord response did not contain a valid message ID")
    return message_id


def deliver(
    webhook_url: str,
    content: str,
    username: str = "",
    *,
    run: Callable[..., Any] | None = None,
) -> str:
    """Send one message without following redirects or exposing response text."""
    target = validate_webhook_url(webhook_url)
    payload = json.dumps(
        build_payload(content, username),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    runner = run or subprocess.run
    response_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="capri-discord-response-",
            suffix=".json",
            delete=False,
        ) as response_file:
            response_path = response_file.name

        command = [
            "curl",
            "--silent",
            "--noproxy",
            "*",
            "--output",
            response_path,
            "--write-out",
            "%{http_code}",
            "--connect-timeout",
            _CONNECT_TIMEOUT_SECONDS,
            "--max-time",
            _TOTAL_TIMEOUT_SECONDS,
            "--max-filesize",
            str(MAX_RESPONSE_BYTES),
            "--request",
            "POST",
            "--header",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            target + "?wait=true",
        ]
        try:
            completed = runner(
                command,
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=25,
            )
        except (OSError, subprocess.SubprocessError):
            raise DiscordRelayError("Discord delivery failed") from None
        if completed.returncode != 0:
            raise DiscordRelayError("Discord delivery failed")
        if not isinstance(completed.stdout, bytes):
            raise DiscordRelayError("Discord delivery response is invalid")
        status_text = completed.stdout.decode("ascii", "ignore").strip()
        if not re.fullmatch(r"[0-9]{3}", status_text):
            raise DiscordRelayError("Discord delivery response is invalid")
        status = int(status_text)
        if status != 200:
            raise DiscordRelayError("Discord did not confirm message persistence")

        response_file = Path(response_path)
        if response_file.stat().st_size > MAX_RESPONSE_BYTES:
            raise DiscordRelayError("Discord response is too large")
        response_body = response_file.read_bytes()
        return validate_response(status, response_body)
    except DiscordRelayError:
        raise
    except OSError:
        raise DiscordRelayError("Discord delivery failed") from None
    finally:
        if response_path is not None:
            try:
                Path(response_path).unlink()
            except OSError:
                pass


def main() -> int:
    try:
        deliver(
            os.environ.get("DISCORD_WEBHOOK_URL", ""),
            os.environ.get("CONTENT", ""),
            os.environ.get("USERNAME", ""),
        )
    except DiscordRelayError:
        print(
            "::error::Discord delivery failed; verify the configured webhook "
            "secret and message, then retry."
        )
        return 1
    print("::notice::Discord delivery confirmed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
