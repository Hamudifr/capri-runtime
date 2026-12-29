"""Trusted worker transport seam.

A transport adapter is injected by the host. Its authenticated_worker_id must
come from authenticated channel metadata established by the host supervisor,
never from a worker response body. Implementations must bound request/response
frames and enforce the supplied relative timeout where their execution
environment supports it. The coordinator still measures the end-to-end deadline
with the host monotonic clock.

This interface does not itself authenticate, launch, isolate, cancel or execute
workers. In-process fakes are test fixtures, not production isolation. The
optional SubprocessWorkerTransport adapter launches host-pinned trusted programs
on POSIX systems with bounded pipes and process-group termination; it is not an
OS sandbox and must never be treated as safe for untrusted worker code.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


class WorkerTransportError(RuntimeError):
    """A trusted transport could not complete a bounded exchange."""


class WorkerTransportTimeout(WorkerTransportError):
    """The transport reports that its execution deadline elapsed."""


@runtime_checkable
class WorkerTransport(Protocol):
    """Host-injected byte transport bound to one authenticated worker peer."""

    @property
    def authenticated_worker_id(self) -> str:
        """Identity established by the trusted transport/supervisor."""

    def exchange(self, request: bytes, *, timeout_ms: int) -> bytes:
        """Send one bounded request frame and return one bounded response frame.

        The caller validates both frames against the worker protocol and checks
        the host-measured deadline. Implementations must not infer identity from
        request/response JSON and must not silently extend timeout_ms.
        """
