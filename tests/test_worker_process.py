"""Tests for pinned, bounded POSIX worker subprocess transport."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

from capri_runtime.worker_process import (
    SubprocessWorkerTransport,
    WorkerProcessSpec,
)
from capri_runtime.worker_protocol import WorkerRequest, WorkerResponse
from capri_runtime.worker_transport import WorkerTransportError, WorkerTransportTimeout


@unittest.skipUnless(os.name == "posix", "POSIX process groups are required")
class SubprocessWorkerTransportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()

    def tearDown(self):
        self.directory.cleanup()

    @staticmethod
    def pin(path: Path):
        resolved = path.resolve()
        return (str(resolved), hashlib.sha256(resolved.read_bytes()).hexdigest())

    def spec_for(self, script: Path, **overrides):
        executable = Path(sys.executable).resolve()
        values = {
            "worker_id": "worker-local-1",
            "argv": (str(executable), "-I", str(script.resolve())),
            "cwd": str(self.root),
            "pinned_files": (self.pin(executable), self.pin(script)),
            "environment": (),
            "max_runtime_ms": 2_000,
            "max_request_bytes": 4_096,
            "max_response_bytes": 4_096,
        }
        values.update(overrides)
        return WorkerProcessSpec(**values)

    def test_pinned_process_round_trip_returns_worker_response(self):
        script = self.root / "worker.py"
        script.write_text(
            "import json,sys\n"
            "request=json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
            "response={'protocol_version':1,'message_type':'response',"
            "'request_id':request['request_id'],'worker_id':'worker-local-1',"
            "'status':'succeeded','duration_ms':2,'output':{'value':120},'error':None}\n"
            "sys.stdout.write(json.dumps(response,separators=(',',':'),sort_keys=True))\n",
            encoding="utf-8",
        )
        transport = SubprocessWorkerTransport(self.spec_for(script))
        request = WorkerRequest("process-1", "math.factorial", {"value": 5}, 1_000)
        started = time.monotonic_ns()
        response_bytes = transport.exchange(
            request.to_json().encode("utf-8"), timeout_ms=1_000,
        )
        elapsed_ns = time.monotonic_ns() - started
        response = WorkerResponse.from_json(response_bytes)
        response.validate_for(
            request, expected_worker_id="worker-local-1", elapsed_ns=elapsed_ns,
        )
        self.assertEqual(transport.authenticated_worker_id, "worker-local-1")
        self.assertEqual(response.output, {"value": 120})

    def test_timeout_kills_worker_process_group_and_reaps_parent(self):
        marker = self.root / "late.marker"
        script = self.root / "worker.py"
        script.write_text(
            "import subprocess,sys,time\n"
            "subprocess.Popen([sys.executable,'-c',"
            f"\"import time; time.sleep(0.4); open({str(marker)!r},'w').write('late')\"])\n"
            "time.sleep(5)\n",
            encoding="utf-8",
        )
        transport = SubprocessWorkerTransport(
            self.spec_for(script, max_runtime_ms=1_000)
        )
        started = time.monotonic()
        with self.assertRaises(WorkerTransportTimeout):
            transport.exchange(b"{}", timeout_ms=100)
        self.assertLess(time.monotonic() - started, 2.0)
        time.sleep(0.5)
        self.assertFalse(marker.exists())

    def test_response_byte_limit_kills_worker(self):
        script = self.root / "worker.py"
        script.write_text(
            "import sys\n"
            "sys.stdin.buffer.read()\n"
            "sys.stdout.buffer.write(b'x' * 1000)\n",
            encoding="utf-8",
        )
        transport = SubprocessWorkerTransport(
            self.spec_for(script, max_response_bytes=100)
        )
        with self.assertRaises(WorkerTransportError):
            transport.exchange(b"{}", timeout_ms=1_000)

    def test_request_byte_limit_rejects_before_launch(self):
        script = self.root / "worker.py"
        script.write_text("import sys\nsys.stdin.buffer.read()\n", encoding="utf-8")
        transport = SubprocessWorkerTransport(
            self.spec_for(script, max_request_bytes=10)
        )
        with self.assertRaises(WorkerTransportError):
            transport.exchange(b"x" * 11, timeout_ms=1_000)

    def test_changed_pinned_script_is_rejected_before_launch(self):
        script = self.root / "worker.py"
        script.write_text("import sys\nsys.stdin.buffer.read()\n", encoding="utf-8")
        transport = SubprocessWorkerTransport(self.spec_for(script))
        script.write_text("raise SystemExit(0)\n", encoding="utf-8")
        with self.assertRaises(WorkerTransportError):
            transport.exchange(b"{}", timeout_ms=1_000)

    def test_file_valued_argv_must_be_pinned(self):
        script = self.root / "worker.py"
        script.write_text("import sys\nsys.stdin.buffer.read()\n", encoding="utf-8")
        executable = Path(sys.executable).resolve()
        with self.assertRaises(WorkerTransportError):
            WorkerProcessSpec(
                worker_id="worker-local-1",
                argv=(str(executable), "-I", str(script.resolve())),
                cwd=str(self.root),
                pinned_files=(self.pin(executable),),
            )


if __name__ == "__main__":
    unittest.main()
