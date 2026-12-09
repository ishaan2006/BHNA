"""Provenance-aware checkpoint and run-record utilities."""
from __future__ import annotations

import hashlib
import json
import os
import errno
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch

STAGE_TO_FREEZE_SCHEDULE = {
    "phase1_general": "phase_1",
    "phase2_extraction": None,
    "phase3_specialists": "phase_3",
    "phase4_domains": ("phase_2", "phase_4"),
    "phase5_v_reserve": "phase_5",
    "phase6_h_reserve": "phase_6",
}
RUN_FIELDS = ("experiment_id", "seed", "active_params", "total_params", "active_flops",
              "atomic_r2", "familiar_r2", "heldout_r2", "depth3_r2", "mean_iia",
              "checkpoint_path", "arm", "phase", "git_sha", "config_sha256",
              "parent_checkpoint_sha256", "checkpoint_sha256", "device", "wall_time_s")
LEGACY_PHASE1_SHA256 = {
    0: "c6565ad8e4982f80536bf83375dbdd9fd67e89dfb887d2b2ebd8799af839efad",
    1: "d8996db9d02eb97071141f3e519c95e9207c8a21c579732d77348ed6d1998356",
    2: "0c9b7c9a2ec1f2478968a584dd0ba6a1ace5efb60a64cb310a52f132339da190",
    3: "5b1f6fee8e88d274aad717ca1c7dadf5df2564db993ab76ef2a622c5e03a76ef",
    4: "ca7e14e25f900287eb194a4baa0dde7970b7afdd13994edcafe35bb81f160d18",
}
PINS_PATH = Path(__file__).resolve().parent.parent / "campaign" / "phase1_pins.json"


def _load_approved_phase1_digests(pins_path: str | Path | None = None) -> dict[int, str]:
    merged = dict(LEGACY_PHASE1_SHA256)
    p = Path(pins_path) if pins_path is not None else Path(PINS_PATH)
    if p.is_file():
        raw = json.loads(p.read_text())
        for k, v in raw.items():
            s = int(k)
            if s in LEGACY_PHASE1_SHA256:
                raise ValueError(f"phase1_pins.json cannot override legacy seed {s}")
            merged[s] = str(v)
    return merged


def approved_phase1_digest(seed: int, *, pins_path: str | Path | None = None) -> str | None:
    """Return the approved Phase 1 SHA-256 digest for `seed`, or None if unpinned."""
    return _load_approved_phase1_digests(pins_path=pins_path).get(int(seed))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def config_sha256(config: Mapping[str, Any] | str | Path) -> str:
    if isinstance(config, (str, Path)):
        return sha256_file(config)
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def save_checkpoint(path: str | Path, state: Mapping[str, Any], *, config: Any,
                    parent_checkpoint: str | Path | None = None) -> Path:
    """Atomically save a checkpoint with config and parent provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = dict(state)
    envelope["provenance"] = {"config_sha256": config_sha256(config),
                              "parent_checkpoint_sha256": sha256_file(parent_checkpoint) if parent_checkpoint else None}
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    try:
        torch.save(envelope, temp)
        # link() is atomic and fails if another writer has already published the
        # destination; unlike replace(), it never clobbers an existing artifact.
        try:
            os.link(temp, path)
        except FileExistsError:
            raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return path


def load_checkpoint(path: str | Path, *, config: Any | None = None,
                    parent_checkpoint: str | Path | None = None, map_location: Any = "cpu") -> dict[str, Any]:
    data = torch.load(path, map_location=map_location, weights_only=False)
    provenance = data.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("checkpoint is missing provenance metadata")
    if config is not None and provenance.get("config_sha256") != config_sha256(config):
        raise ValueError("checkpoint config hash mismatch")
    expected = sha256_file(parent_checkpoint) if parent_checkpoint else None
    if provenance.get("parent_checkpoint_sha256") != expected:
        raise ValueError("checkpoint parent hash mismatch")
    return data


def load_legacy_phase1_checkpoint(path: str | Path, *, seed: int,
                                  expected_sha256: str | None = None,
                                  pins_path: str | Path | None = None,
                                  map_location: Any = "cpu") -> dict[str, Any]:
    """Load a provenance-free Phase 1 artifact only after pinning its digest."""
    expected = expected_sha256 or approved_phase1_digest(seed, pins_path=pins_path)
    if expected is None:
        raise ValueError(f"no approved legacy Phase 1 digest for seed {seed}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"legacy Phase 1 checkpoint digest mismatch: {actual}")
    data = torch.load(path, map_location=map_location, weights_only=False)
    if "provenance" in data:
        raise ValueError("checkpoint is not a legacy Phase 1 checkpoint")
    return data


def make_run_record(*, experiment_id: str, seed: int, active_params: int, total_params: int,
                    active_flops: int, checkpoint_path: str, phase: str, git_sha: str,
                    config: Any, parent_checkpoint: str | Path | None = None,
                    device: str = "cpu", wall_time_s: float = 0.0, arm: str | None = None,
                    metrics: Mapping[str, Any] | None = None) -> dict[str, Any]:
    record = dict.fromkeys(RUN_FIELDS)
    record.update(experiment_id=experiment_id, seed=int(seed), active_params=int(active_params),
                  total_params=int(total_params), active_flops=int(active_flops), checkpoint_path=str(checkpoint_path),
                  phase=phase, git_sha=git_sha, config_sha256=config_sha256(config),
                  parent_checkpoint_sha256=sha256_file(parent_checkpoint) if parent_checkpoint else None,
                  checkpoint_sha256=sha256_file(checkpoint_path) if Path(checkpoint_path).is_file() else None,
                  device=device, wall_time_s=float(wall_time_s), arm=arm)
    record.update(metrics or {})
    return record


def write_run_record(path: str | Path, record: Mapping[str, Any]) -> Path:
    missing = set(RUN_FIELDS) - record.keys()
    if missing:
        raise ValueError(f"run record missing fields: {sorted(missing)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(record), indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def aggregate_runs(records: list[Mapping[str, Any]], metrics: tuple[str, ...] =
                   ("active_params", "total_params", "active_flops", "atomic_r2", "familiar_r2",
                    "heldout_r2", "depth3_r2", "mean_iia", "wall_time_s")) -> dict[str, Any]:
    """Return sample mean/std while retaining each seed record verbatim."""
    import numpy as np
    summary = {}
    for key in metrics:
        values = [float(r[key]) for r in records if r.get(key) is not None]
        summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                        "n": len(values)} if values else None
    return {"summary": summary, "per_seed": [dict(r) for r in records]}
