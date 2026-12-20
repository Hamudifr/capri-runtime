# Host-gate wiring — D1-D4 (#19 + #246)

Implemented recommended defaults, fail-closed. `HOST_GATE_READY` still
never authorizes a write/restore; the host/Hamudi decision does.

- **D1 manual checkpoint:** `ManualCheckpointHost.write_once(gate)` is
  the only path — no scheduler/background. Requires `HOST_GATE_READY`
  bound to the host scope, then writes under a single-writer lease
  (e.g. `PosixSupervisorLock`) via `CheckpointHostPolicy`.
- **D2 HMAC + digest export:** `hmac_pair_from_env("CAPRI_...", key_id)`
  reads one explicitly named host env var (>=32 bytes, never logged).
  After a write, `digest_export` receives digest-only payload
  (scope/generation/checkpoint_sha256/key_id/algorithm/issued_at) for a
  second location such as the Notion ledger — never key or signature.
  Export failure is reported as `export_status="failed"`, not success.
- **D3 read-only sync first:** `ReadOnlyMemorySync(adapter)` exposes
  get/search/search_active/domain_events/export_json; create/correct/
  archive/delete/expire refuse. Writes stay approval-gated elsewhere.
- **D4 outcome-only recording:** `recording_host record-task
  --outcome-only` records success/pass^k with tokens null and refuses
  usage/estimate args. Never backfill tokens from weekly percentages.

`FileCheckpointStore` (`checkpoint_file_store.py`) is the durable
host-local store: one private JSON history per scope, generation CAS
under a file lock, atomic fsynced writes, corrupt/gapped/symlinked/
world-readable state fails closed. It is durability, not an
independently administered trust root -- signature verification plus
the D2 digest export make tampering detectable.

D5 branch deletion is intentionally not implemented here; it needs
explicit authorization naming the branches.

Use `FileLease` for the host lease and writer fence: it is reentrant for the holding thread. Two raw `flock` descriptors on the same path deadlock (observed in the first real drill).

## Supervisor and worker registry (compiled)
Supervisor owns leases and worker lifecycle; workers register with identity, scope, and lease expiry, heartbeat to renew, and stop on lease loss.
Registry claims coordinate work, never authorize it; authorization stays with the host gate.
Protected audit checkpoints bind scope, generation, and digest; verification failure fails closed, never silently repairs.
Worker recovery replays only idempotent, lease-valid work; uncertain outcomes quarantine for host decision.
