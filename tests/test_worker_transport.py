"""Contract tests for the host-owned worker transport seam."""
from __future__ import annotations

import unittest
from collections.abc import Callable

from capri_runtime.worker_protocol import (
    MAX_MESSAGE_BYTES, WorkerProtocolError, WorkerRequest,
)
from capri_runtime.worker_transport import (
    WorkerTransport, WorkerTransportError, WorkerTransportTimeout,
)


class FakeWorkerTransport:
    """Deterministic in-process test transport; it is not a security boundary.

    The handler runs synchronously. A late return is detected after the handler
    finishes, so this fake cannot prove hard cancellation or process isolation.
    """

    def __init__(
        self,
        authenticated_worker_id: str,
        handler: Callable[[bytes], bytes],
        *,
        clock_ns: Callable[[], int],
    ) -> None:
        self.authenticated_worker_id = authenticated_worker_id
        self._handler = handler
        self._clock_ns = clock_ns
        self.calls = 0

    def exchange(self, request: bytes, *, timeout_ms: int) -> bytes:
        if type(request) is not bytes:
            raise WorkerTransportError("request frame must be bytes")
        if len(request) > MAX_MESSAGE_BYTES:
            raise WorkerTransportError("request frame exceeds the transport limit")
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 120_000:
            raise WorkerTransportError("timeout_ms is outside the transport limit")
        WorkerRequest.from_json(request)
        started_ns = self._clock_ns()
        self.calls += 1
        response = self._handler(request)
        elapsed_ns = self._clock_ns() - started_ns
        if type(elapsed_ns) is not int or elapsed_ns < 0:
            raise WorkerTransportError("test clock moved backwards or returned an invalid value")
        if elapsed_ns > timeout_ms * 1_000_000:
            raise WorkerTransportTimeout("fake transport deadline elapsed")
        if type(response) is not bytes:
            raise WorkerTransportError("response frame must be bytes")
        if len(response) > MAX_MESSAGE_BYTES:
            raise WorkerTransportError("response frame exceeds the transport limit")
        return response


class WorkerTransportTests(unittest.TestCase):
    def setUp(self):
        self.request = WorkerRequest(
            "transport-req-1", "math.factorial", {"value": 5}, 250,
        )
        self.response = (
            b'{"protocol_version":1,"message_type":"response",'
            b'"request_id":"transport-req-1","worker_id":"worker-1",'
            b'"status":"succeeded","duration_ms":1,'
            b'"output":{"value":120},"error":null}'
        )

    def test_transport_protocol_requires_authenticated_peer_and_exchange(self):
        class Adapter:
            authenticated_worker_id = "worker-1"

            def exchange(self, request: bytes, *, timeout_ms: int) -> bytes:
                return self.response

        self.assertIsInstance(Adapter(), WorkerTransport)

    def test_fake_transport_keeps_peer_identity_outside_response_body(self):
        seen = []
        transport = FakeWorkerTransport(
            "worker-1",
            lambda raw: seen.append(WorkerRequest.from_json(raw)) or self.response,
            clock_ns=lambda: 10,
        )
        result = transport.exchange(self.request.to_json().encode(), timeout_ms=250)
        self.assertEqual(result, self.response)
        self.assertEqual(transport.authenticated_worker_id, "worker-1")
        self.assertEqual(seen, [self.request])
        self.assertEqual(transport.calls, 1)

    def test_fake_transport_rejects_malformed_request_before_handler(self):
        calls = []
        transport = FakeWorkerTransport(
            "worker-1", lambda raw: calls.append(raw) or self.response,
            clock_ns=lambda: 10,
        )
        with self.assertRaises(WorkerProtocolError):
            transport.exchange(b'{"message_type":"request"}', timeout_ms=250)
        self.assertEqual(calls, [])
        self.assertEqual(transport.calls, 0)

    def test_fake_transport_rejects_invalid_frame_types_and_sizes(self):
        transport = FakeWorkerTransport(
            "worker-1", lambda raw: "not-bytes",
            clock_ns=lambda: 10,
        )
        with self.assertRaises(WorkerTransportError):
            transport.exchange(self.request.to_json().encode(), timeout_ms=250)
        with self.assertRaises(WorkerTransportError):
            transport.exchange(b"x" * (MAX_MESSAGE_BYTES + 1), timeout_ms=250)
        with self.assertRaises(WorkerTransportError):
            transport.exchange(self.request.to_json().encode(), timeout_ms=True)

    def test_fake_transport_detects_deadline_overrun_after_handler_returns(self):
        ticks = iter((1_000_000, 252_000_001))
        transport = FakeWorkerTransport(
            "worker-1", lambda raw: self.response,
            clock_ns=lambda: next(ticks),
        )
        with self.assertRaises(WorkerTransportTimeout):
            transport.exchange(self.request.to_json().encode(), timeout_ms=250)
        self.assertEqual(transport.calls, 1)

    def test_fake_transport_rejects_response_over_transport_limit(self):
        transport = FakeWorkerTransport(
            "worker-1", lambda raw: b"x" * (MAX_MESSAGE_BYTES + 1),
            clock_ns=lambda: 10,
        )
        with self.assertRaises(WorkerTransportError):
            transport.exchange(self.request.to_json().encode(), timeout_ms=250)


if __name__ == "__main__":
    unittest.main()
