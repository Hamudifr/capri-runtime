"""Host-owned, bounded coordinator for one worker request.

This layer performs no process launch. It accepts only a host-created plan,
requires host callbacks for policy, budget, committed reservation checks and
durable receipt recording, and treats every post-dispatch ambiguity as a
reconciliation requirement. Worker output remains untrusted.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .dispatch import (
    DispatchPlan,
    DispatchReceipt,
    DispatchState,
    advance_receipt,
    dispatch_plan_digest,
    validate_dispatch_plan,
)
from .worker_protocol import WorkerProtocolError, WorkerRequest, WorkerResponse
from .worker_transport import WorkerTransport, WorkerTransportTimeout


class DispatchExecutionError(RuntimeError):
    """Base error for a host dispatch attempt."""


class DispatchRejected(DispatchExecutionError):
    """A pre-dispatch host check denied the request."""


class DispatchAuditError(DispatchExecutionError):
    """A required receipt could not be persisted before dispatch."""


class DispatchQuarantined(DispatchExecutionError):
    """A worker response failed protocol or identity validation."""


class DispatchReconciliationRequired(DispatchExecutionError):
    """The request may have executed, but its outcome cannot be accepted safely."""


@dataclass(frozen=True, slots=True)
class DispatchResult:
    """A validated transport response plus its ordered lifecycle receipts."""

    response: WorkerResponse
    receipts: tuple[DispatchReceipt, ...]

    def __post_init__(self) -> None:
        if type(self.response) is not WorkerResponse:
            raise DispatchExecutionError("response must be an exact WorkerResponse")
        if type(self.receipts) is not tuple or not self.receipts:
            raise DispatchExecutionError("receipts must be a non-empty tuple")
        if any(type(item) is not DispatchReceipt for item in self.receipts):
            raise DispatchExecutionError("receipts contain an invalid event")
        if self.receipts[-1].state is not DispatchState.COMPLETED:
            raise DispatchExecutionError("result must end in a completed dispatch state")


class WorkerDispatcher:
    """Coordinate one request over an injected, host-authenticated transport.

    The caller must provide host-authoritative policy, budget, reservation and
    receipt callbacks. A production receipt callback must be durable and
    append-only. The in-memory callback used by unit tests is not production
    audit storage.

    A completed dispatch means only that a correlated protocol response was
    received and validated. It does not mean the business task succeeded.
    """

    def __init__(
        self,
        transport: WorkerTransport,
        *,
        authorize: Callable[[DispatchPlan], bool],
        reserve_budget: Callable[[DispatchPlan], bool],
        verify_reservation: Callable[[DispatchPlan], bool],
        pre_dispatch_check: Callable[[DispatchPlan], bool],
        release_reservation: Callable[[DispatchPlan], bool],
        record_receipt: Callable[[DispatchPlan, DispatchReceipt], None],
        monotonic_ns: Callable[[], int] | None = None,
    ) -> None:
        if not isinstance(transport, WorkerTransport):
            raise DispatchExecutionError("transport must implement WorkerTransport")
        callbacks = (
            authorize, reserve_budget, verify_reservation, pre_dispatch_check,
            release_reservation, record_receipt,
        )
        if not all(callable(item) for item in callbacks):
            raise DispatchExecutionError("all host dispatch callbacks are required")
        if monotonic_ns is not None and not callable(monotonic_ns):
            raise DispatchExecutionError("monotonic_ns must be callable")
        self._transport = transport
        self._authorize = authorize
        self._reserve_budget = reserve_budget
        self._verify_reservation = verify_reservation
        self._pre_dispatch_check = pre_dispatch_check
        self._release_reservation = release_reservation
        self._record_receipt = record_receipt
        self._clock = monotonic_ns or time.monotonic_ns

    @staticmethod
    def _copy_plan(plan: DispatchPlan) -> DispatchPlan:
        try:
            request = WorkerRequest.from_json(plan.request.to_json())
            return DispatchPlan(
                plan.principal_id, plan.task_id, plan.worker_id,
                plan.descriptor_revision, plan.capability, plan.protocol_version,
                plan.reservation_id_digest, request, plan.request_digest,
            )
        except Exception:
            raise DispatchExecutionError("dispatch plan could not be snapshotted") from None

    def _decision(self, callback: Callable[[DispatchPlan], bool], plan: DispatchPlan) -> bool:
        try:
            return callback(self._copy_plan(plan)) is True
        except Exception:
            return False

    def _now(self) -> int:
        try:
            value = self._clock()
        except Exception:
            raise DispatchReconciliationRequired("host monotonic clock is unavailable") from None
        if type(value) is not int or value < 0:
            raise DispatchReconciliationRequired("host monotonic clock returned an invalid value")
        return value

    def dispatch(self, plan: DispatchPlan) -> DispatchResult:
        """Execute one bounded exchange; never retries or accepts uncertain results."""
        if type(plan) is not DispatchPlan:
            raise DispatchExecutionError("plan must be an exact DispatchPlan")
        validate_dispatch_plan(plan)
        plan = self._copy_plan(plan)
        plan_digest = dispatch_plan_digest(plan)

        receipts: list[DispatchReceipt] = []
        previous: DispatchReceipt | None = None
        dispatch_started = False
        reservation_verified = False
        started_ns: int | None = None

        def elapsed() -> int:
            if started_ns is None:
                return 0
            current = self._now()
            if current < started_ns:
                raise DispatchReconciliationRequired("host monotonic clock moved backwards")
            return current - started_ns

        def emit(
            state: DispatchState,
            error_code: str | None = None,
            elapsed_ns: int | None = None,
        ) -> DispatchReceipt:
            nonlocal previous
            receipt = advance_receipt(
                previous, state, plan_digest=plan_digest,
                elapsed_ns=elapsed() if elapsed_ns is None else elapsed_ns,
                error_code=error_code,
            )
            try:
                self._record_receipt(self._copy_plan(plan), receipt)
            except Exception:
                if dispatch_started:
                    raise DispatchReconciliationRequired(
                        "dispatch receipt persistence failed after dispatch may have started"
                    ) from None
                if reservation_verified and not release_before_dispatch():
                    raise DispatchReconciliationRequired(
                        "receipt persistence failed and the committed worker reservation could not be released"
                    ) from None
                raise DispatchAuditError(
                    "dispatch receipt persistence failed; no worker request was sent"
                ) from None
            previous = receipt
            receipts.append(receipt)
            return receipt

        def release_before_dispatch() -> bool:
            nonlocal reservation_verified
            if not reservation_verified:
                return True
            released = self._decision(self._release_reservation, plan)
            if released:
                reservation_verified = False
                return True
            return False

        def reject(code: str, message: str, *, release: bool = False) -> None:
            if (release or reservation_verified) and not release_before_dispatch():
                emit(DispatchState.RECONCILIATION_REQUIRED, "reservation_release_failed")
                raise DispatchReconciliationRequired(
                    "committed worker reservation could not be released"
                )
            emit(DispatchState.FAILED, code)
            raise DispatchRejected(message)

        emit(DispatchState.PLANNED)

        if not self._decision(self._verify_reservation, plan):
            reject("reservation_unavailable", "committed worker reservation is unavailable")
        reservation_verified = True

        if not self._decision(self._authorize, plan):
            reject("policy_denied", "host policy denied the dispatch")
        emit(DispatchState.POLICY_CHECKED)

        if not self._decision(self._reserve_budget, plan):
            reject("budget_denied", "host dispatch budget was unavailable")
        emit(DispatchState.BUDGET_RESERVED)

        if not self._decision(self._verify_reservation, plan):
            reject("reservation_unavailable", "committed worker reservation changed after budget reservation", release=True)
        emit(DispatchState.WORKER_RESERVED)
        emit(DispatchState.RESERVATION_COMMITTED)

        try:
            worker_id = self._transport.authenticated_worker_id
        except Exception:
            worker_id = None
        if type(worker_id) is not str or worker_id != plan.worker_id:
            reject("worker_identity_mismatch", "transport identity does not match the dispatch plan", release=True)

        if not self._decision(self._pre_dispatch_check, plan):
            reject("pre_dispatch_denied", "final host policy check denied dispatch", release=True)

        try:
            validate_dispatch_plan(plan)
            request_bytes = plan.request.to_json().encode("utf-8")
        except Exception:
            reject("request_invalid", "dispatch request changed or failed protocol validation", release=True)

        # The receipt must be durable before the transport is allowed to send.
        emit(DispatchState.DISPATCH_STARTED)
        dispatch_started = True
        # Receipt sinks are host callbacks too; re-check the authenticated peer
        # after they run and immediately before the transport can send bytes.
        try:
            final_worker_id = self._transport.authenticated_worker_id
        except Exception:
            final_worker_id = None
        if type(final_worker_id) is not str or final_worker_id != plan.worker_id:
            reject(
                "worker_identity_changed",
                "transport identity changed before request transmission",
                release=True,
            )
        try:
            started_ns = self._now()
        except Exception:
            emit(DispatchState.FAILED, "clock_unavailable", 0)
            raise DispatchRejected("host monotonic clock is unavailable") from None

        try:
            raw_response = self._transport.exchange(
                request_bytes, timeout_ms=plan.request.deadline_ms,
            )
        except WorkerTransportTimeout:
            emit(DispatchState.RECONCILIATION_REQUIRED, "transport_timeout")
            raise DispatchReconciliationRequired(
                "worker transport timed out; execution outcome is uncertain"
            ) from None
        except Exception:
            emit(DispatchState.RECONCILIATION_REQUIRED, "transport_failed")
            raise DispatchReconciliationRequired(
                "worker transport failed after dispatch may have started"
            ) from None

        try:
            response_elapsed = elapsed()
        except Exception:
            emit(DispatchState.RECONCILIATION_REQUIRED, "clock_invalid", 0)
            raise DispatchReconciliationRequired(
                "host timing became unreliable after dispatch"
            ) from None
        if response_elapsed > plan.request.deadline_ms * 1_000_000:
            emit(DispatchState.RECONCILIATION_REQUIRED, "deadline_exceeded", response_elapsed)
            raise DispatchReconciliationRequired(
                "worker response arrived after the host deadline"
            )

        emit(DispatchState.RESPONSE_RECEIVED, elapsed_ns=response_elapsed)
        try:
            response = WorkerResponse.from_json(raw_response)
            response.validate_for(
                plan.request,
                expected_worker_id=plan.worker_id,
                elapsed_ns=elapsed(),
            )
        except WorkerProtocolError:
            emit(DispatchState.QUARANTINED, "response_invalid")
            raise DispatchQuarantined(
                "worker response failed protocol, identity or correlation validation"
            ) from None
        except DispatchReconciliationRequired:
            emit(
                DispatchState.RECONCILIATION_REQUIRED, "clock_invalid",
                elapsed_ns=response_elapsed,
            )
            raise

        try:
            final_elapsed = elapsed()
        except Exception:
            emit(DispatchState.RECONCILIATION_REQUIRED, "clock_invalid", response_elapsed)
            raise DispatchReconciliationRequired(
                "host timing became unreliable before response acceptance"
            ) from None
        if final_elapsed > plan.request.deadline_ms * 1_000_000:
            emit(DispatchState.RECONCILIATION_REQUIRED, "deadline_exceeded", final_elapsed)
            raise DispatchReconciliationRequired(
                "response validation exceeded the host deadline"
            )

        emit(DispatchState.RESPONSE_VALIDATED, elapsed_ns=final_elapsed)

        # Receipt persistence is part of the acceptance boundary. A slow audit
        # sink must not allow a response to be accepted after its host deadline.
        try:
            accepted_elapsed = elapsed()
        except Exception:
            emit(
                DispatchState.RECONCILIATION_REQUIRED, "clock_invalid",
                elapsed_ns=final_elapsed,
            )
            raise DispatchReconciliationRequired(
                "host timing became unreliable before response acceptance"
            ) from None
        if accepted_elapsed > plan.request.deadline_ms * 1_000_000:
            emit(
                DispatchState.RECONCILIATION_REQUIRED, "deadline_exceeded",
                elapsed_ns=accepted_elapsed,
            )
            raise DispatchReconciliationRequired(
                "receipt persistence exceeded the host response deadline"
            )

        if not self._decision(self._release_reservation, plan):
            emit(DispatchState.RECONCILIATION_REQUIRED, "reservation_release_failed", final_elapsed)
            raise DispatchReconciliationRequired(
                "worker response was validated but committed capacity could not be released"
            )
        reservation_verified = False

        emit(DispatchState.COMPLETED, elapsed_ns=accepted_elapsed)
        return DispatchResult(response, tuple(receipts))


__all__ = [
    "DispatchAuditError", "DispatchExecutionError", "DispatchQuarantined",
    "DispatchReconciliationRequired", "DispatchRejected", "DispatchResult",
    "WorkerDispatcher",
]
