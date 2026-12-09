"""Small filesystem-backed admission queue for local training jobs.

Jobs are claimed using an atomic mkdir lock. A lease is reclaimed when its PID
is no longer alive; status is kept per job so interrupted runs are auditable.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import time
import uuid


class AdmissionQueue:
    def __init__(self, root: str | Path, max_jobs: int = 1, threads_per_job: int = 1):
        self.root = Path(root)
        self.max_jobs = max(1, int(max_jobs))
        self.threads_per_job = max(1, int(threads_per_job))
        self.jobs = self.root / "jobs"
        self.lock = self.root / "claim.lock"
        self.jobs.mkdir(parents=True, exist_ok=True)

    def _write(self, path: Path, data: dict) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        tmp.replace(path)

    def _alive(self, pid: int, host: str) -> bool:
        if host != socket.gethostname():
            return True
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _reap(self) -> None:
        for status in self.jobs.glob("*/status.json"):
            try:
                data = json.loads(status.read_text())
                if data.get("status") == "running" and not self._alive(int(data["pid"]), data.get("host", "")):
                    data.update(status="interrupted", finished_at=time.time(), recovered=True)
                    self._write(status, data)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue

    def acquire(self, owner: str = "local", job_id: str | None = None, timeout: float | None = None) -> str:
        started = time.monotonic()
        jid = job_id or f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
        while True:
            while True:
                try:
                    self.lock.mkdir()
                    break
                except FileExistsError:
                    try:
                        if time.time() - self.lock.stat().st_mtime > 30:
                            shutil.rmtree(self.lock)
                            continue
                    except FileNotFoundError:
                        continue
                    time.sleep(.1)
            try:
                self._reap()
                running = list(self.jobs.glob("*/status.json"))
                count = 0
                for p in running:
                    try:
                        count += json.loads(p.read_text()).get("status") == "running"
                    except (OSError, json.JSONDecodeError):
                        pass
                if count < self.max_jobs:
                    d = self.jobs / jid
                    d.mkdir(exist_ok=True)
                    self._write(d / "status.json", dict(job_id=jid, pid=os.getpid(), host=socket.gethostname(),
                                owner=owner, status="running", started_at=time.time(), threads=self.threads_per_job))
                    return jid
            finally:
                shutil.rmtree(self.lock, ignore_errors=True)
            if timeout is not None and time.monotonic() - started >= timeout:
                raise TimeoutError("admission queue wait timed out")
            time.sleep(.2)

    def finish(self, job_id: str, status: str = "succeeded", detail: str | None = None) -> None:
        p = self.jobs / job_id / "status.json"
        data = json.loads(p.read_text())
        data.update(status=status, finished_at=time.time())
        if detail:
            data["detail"] = detail
        self._write(p, data)

    def log_path(self, job_id: str) -> Path:
        return self.jobs / job_id / "job.log"
