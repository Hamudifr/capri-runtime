"""Pinned, bounded POSIX subprocess transport for trusted worker programs.

This adapter is a process-lifecycle boundary, not an OS sandbox. It is only
appropriate for host-approved code running with the host user's permissions.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time
from dataclasses import dataclass

from .worker_protocol import MAX_MESSAGE_BYTES
from .worker_transport import WorkerTransportError, WorkerTransportTimeout

_WORKER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_MAX_ARGS = 64
_MAX_ARG_CHARS = 8_192
_MAX_PINNED_FILES = 32
_MAX_ENV_VARS = 64
_MAX_ENV_CHARS = 16_384


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        raise WorkerTransportError("a pinned worker file is unavailable") from None
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class WorkerProcessSpec:
    """Host-approved executable and immutable file pins for one worker identity.

    argv is passed directly to Popen with shell=False. The executable and every
    file-valued argument that exists relative to cwd must be pinned by SHA-256.
    Environment variables are an explicit allowlist; the parent environment is
    never inherited.
    """

    worker_id: str
    argv: tuple[str, ...]
    cwd: str
    pinned_files: tuple[tuple[str, str], ...]
    environment: tuple[tuple[str, str], ...] = ()
    max_runtime_ms: int = 30_000
    max_request_bytes: int = MAX_MESSAGE_BYTES
    max_response_bytes: int = MAX_MESSAGE_BYTES

    def __post_init__(self) -> None:
        if type(self.worker_id) is not str or _WORKER_ID.fullmatch(self.worker_id) is None:
            raise WorkerTransportError("worker process identity is invalid")
        if type(self.argv) is not tuple or not 1 <= len(self.argv) <= _MAX_ARGS:
            raise WorkerTransportError("worker process argv must be a bounded tuple")
        if any(
            type(argument) is not str or not argument or "\x00" in argument
            for argument in self.argv
        ):
            raise WorkerTransportError("worker process argv contains an invalid argument")
        if sum(len(argument) for argument in self.argv) > _MAX_ARG_CHARS:
            raise WorkerTransportError("worker process argv exceeds its size limit")
        if type(self.cwd) is not str or not self.cwd:
            raise WorkerTransportError("worker process working directory is invalid")
        working_directory = Path(self.cwd)
        if not working_directory.is_absolute() or not working_directory.is_dir():
            raise WorkerTransportError("worker process working directory must be an existing absolute directory")
        if type(self.pinned_files) is not tuple or not 1 <= len(self.pinned_files) <= _MAX_PINNED_FILES:
            raise WorkerTransportError("worker process must pin a bounded set of files")
        pins: dict[str, str] = {}
        for item in self.pinned_files:
            if type(item) is not tuple or len(item) != 2:
                raise WorkerTransportError("worker file pin is malformed")
            raw_path, expected_digest = item
            if type(raw_path) is not str or type(expected_digest) is not str:
                raise WorkerTransportError("worker file pin fields are invalid")
            path = Path(raw_path)
            if (
                not path.is_absolute()
                or path.is_symlink()
                or not path.is_file()
                or str(path.resolve(strict=True)) != raw_path
                or _SHA256.fullmatch(expected_digest) is None
            ):
                raise WorkerTransportError("worker file pin path or digest is invalid")
            if raw_path in pins:
                raise WorkerTransportError("worker file pins must be unique")
            pins[raw_path] = expected_digest
        executable = Path(self.argv[0])
        if (
            not executable.is_absolute()
            or executable.is_symlink()
            or str(executable.resolve(strict=True)) not in pins
        ):
            raise WorkerTransportError("the worker executable must be an absolute pinned file")
        for argument in self.argv[1:]:
            candidate = Path(argument)
            candidate_path = None
            if candidate.is_absolute() and candidate.is_file():
                candidate_path = candidate
            elif not candidate.is_absolute():
                local_candidate = working_directory / candidate
                if local_candidate.is_file():
                    candidate_path = local_candidate
            if candidate_path is not None:
                if candidate_path.is_symlink() or str(candidate_path.resolve(strict=True)) not in pins:
                    raise WorkerTransportError("file-valued worker arguments must be pinned")
        if type(self.environment) is not tuple or len(self.environment) > _MAX_ENV_VARS:
            raise WorkerTransportError("worker environment must be a bounded tuple")
        env_keys = set()
        env_chars = 0
        for item in self.environment:
            if type(item) is not tuple or len(item) != 2:
                raise WorkerTransportError("worker environment entry is malformed")
            key, value = item
            if (
                type(key) is not str or _ENV_KEY.fullmatch(key) is None
                or type(value) is not str or "\x00" in value or len(value) > 4_096
                or key in env_keys
            ):
                raise WorkerTransportError("worker environment entry is invalid")
            env_keys.add(key)
            env_chars += len(key) + len(value)
        if env_chars > _MAX_ENV_CHARS:
            raise WorkerTransportError("worker environment exceeds its size limit")
        for value, label, maximum in (
            (self.max_runtime_ms, "runtime", 300_000),
            (self.max_request_bytes, "request size", MAX_MESSAGE_BYTES),
            (self.max_response_bytes, "response size", MAX_MESSAGE_BYTES),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                raise WorkerTransportError(f"worker process {label} limit is invalid")
        self.verify_pins()

    def verify_pins(self) -> None:
        """Re-hash all pinned files before each process launch."""
        for raw_path, expected_digest in self.pinned_files:
            path = Path(raw_path)
            if (
                path.is_symlink()
                or not path.is_file()
                or str(path.resolve(strict=True)) != raw_path
                or _file_sha256(path) != expected_digest
            ):
                raise WorkerTransportError("a pinned worker file changed after approval")


class SubprocessWorkerTransport:
    """One-request-per-process transport with bounded POSIX I/O and process-group kill.

    This adapter does not provide filesystem, network, CPU or memory isolation.
    The configured program is trusted host code and runs with the host user's
    permissions. POSIX process groups are used so ordinary child processes are
    terminated together on timeout or output overflow.
    """

    def __init__(self, spec: WorkerProcessSpec) -> None:
        if type(spec) is not WorkerProcessSpec:
            raise WorkerTransportError("an exact WorkerProcessSpec is required")
        self._spec = spec

    @property
    def authenticated_worker_id(self) -> str:
        # Identity is assigned by the host from the pinned launch specification.
        return self._spec.worker_id

    @staticmethod
    def _terminate(process: subprocess.Popen[bytes]) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                process.kill()
            except OSError:
                pass
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass

    def exchange(self, request: bytes, *, timeout_ms: int) -> bytes:
        if os.name != "posix":
            raise WorkerTransportError("bounded subprocess transport currently requires POSIX process groups")
        if type(request) is not bytes or len(request) > self._spec.max_request_bytes:
            raise WorkerTransportError("worker request is invalid or exceeds its byte limit")
        if type(timeout_ms) is not int or timeout_ms < 1:
            raise WorkerTransportError("worker exchange timeout must be a positive integer")
        effective_timeout_ms = min(timeout_ms, self._spec.max_runtime_ms)
        deadline = time.monotonic() + effective_timeout_ms / 1_000
        self._spec.verify_pins()
        if time.monotonic() >= deadline:
            raise WorkerTransportTimeout("worker process deadline elapsed before launch")
        try:
            process = subprocess.Popen(
                list(self._spec.argv),
                cwd=self._spec.cwd,
                env=dict(self._spec.environment),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
                shell=False,
                bufsize=0,
            )
        except (OSError, ValueError):
            raise WorkerTransportError("trusted worker process could not be started") from None

        selector = selectors.DefaultSelector()
        response = bytearray()
        sent = 0
        stdout_closed = False
        stdin_open = True
        try:
            if process.stdin is None or process.stdout is None:
                raise WorkerTransportError("worker process pipes were not created")
            os.set_blocking(process.stdout.fileno(), False)
            selector.register(process.stdout, selectors.EVENT_READ, "stdout")
            if request:
                os.set_blocking(process.stdin.fileno(), False)
                selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
            else:
                process.stdin.close()
                stdin_open = False

            while not (stdout_closed and process.poll() is not None):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkerTransportTimeout("worker process exceeded its execution deadline")
                events = selector.select(min(remaining, 0.1))
                for key, _mask in events:
                    if key.data == "stdin":
                        try:
                            count = os.write(
                                key.fileobj.fileno(),
                                request[sent:sent + 65_536],
                            )
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                            stdin_open = False
                            if sent < len(request):
                                raise WorkerTransportError("worker process closed request input early") from None
                            continue
                        if count <= 0:
                            raise WorkerTransportError("worker process did not accept request bytes")
                        sent += count
                        if sent == len(request):
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                            stdin_open = False
                    else:
                        try:
                            chunk = os.read(key.fileobj.fileno(), 65_536)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                            stdout_closed = True
                        else:
                            if len(response) + len(chunk) > self._spec.max_response_bytes:
                                raise WorkerTransportError("worker response exceeded its byte limit")
                            response.extend(chunk)
                if process.poll() is not None and stdin_open and sent < len(request):
                    raise WorkerTransportError("worker process exited before receiving the full request")

            if time.monotonic() > deadline:
                raise WorkerTransportTimeout("worker process exceeded its execution deadline")
            exit_code = process.wait(timeout=max(0.01, deadline - time.monotonic()))
            if exit_code != 0:
                raise WorkerTransportError(f"worker process exited with status {exit_code}")
            if not response:
                raise WorkerTransportError("worker process returned an empty response")
            return bytes(response)
        except (WorkerTransportError, WorkerTransportTimeout):
            self._terminate(process)
            raise
        except BaseException:
            self._terminate(process)
            raise WorkerTransportError("worker process exchange failed") from None
        finally:
            selector.close()
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            if process.stdout is not None:
                try:
                    process.stdout.close()
                except OSError:
                    pass
            if process.poll() is None:
                self._terminate(process)


__all__ = [
    "SubprocessWorkerTransport",
    "WorkerProcessSpec",
]
