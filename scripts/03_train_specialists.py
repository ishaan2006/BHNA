#!/usr/bin/env python3
"""Train E2 atomic specialists with resumable canonical checkpoints and run records.

Single job:  --seed S --op O
All jobs:    --all   (seeds 0..4 x ops 0..5, sequential; complete jobs are skipped)

Artifacts (contract: campaign/specs/E2-CONTRACT.md, scripts/03_train_specialists.py section):
  checkpoint-dir/seed{S}/op{O}/ep{E}.pt   E in CHECKPOINT_EPOCHS; never overwritten
  results-dir/seed{S}_op{O}_ep{E}.json    one run record per checkpoint

A job is complete when ep40 and every per-checkpoint record exist. Existing
checkpoints without a record get their record republished from the metrics
stored inside the checkpoint; training resumes from the latest checkpoint.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.admission import AdmissionQueue  # noqa: E402
from bhna.io import (  # noqa: E402
    load_checkpoint,
    load_legacy_phase1_checkpoint,
    make_run_record,
    save_checkpoint,
    sha256_file,
    write_run_record,
)
from bhna.specialists import ALLOCATION_A4, ALLOCATIONS  # noqa: E402
from bhna.substrate import BHNASubstrate  # noqa: E402

EXPERIMENT_ID = "bhna_v1_e2"
EXPERIMENT_IDS = {"e2": "bhna_v1_e2", "a4": "bhna_v1_a4"}
PHASE = "phase3_specialists"
SEEDS = (0, 1, 2, 3, 4)
OPS = (0, 1, 2, 3, 4, 5)
from bhna.specialist_training import CHECKPOINT_EPOCHS  # noqa: E402
FINAL_EPOCH = CHECKPOINT_EPOCHS[-1]
# Metrics that must be present in every run record (flattened into the JSON).
RECORD_METRICS = (
    "val_atomic_r2",
    "eval_atomic_r2",
    "val_atomic_mse",
    "anchored_norm",
    "train_loss",
    "freeze_check",
)

DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "phase3"
DEFAULT_RESULTS_DIR = ROOT / "results" / "e2"
DEFAULT_PARENT_DIR = ROOT / "checkpoints"
DEFAULT_QUEUE = ROOT / "campaign" / "queue"
DEFAULT_SELECTION = ROOT / "results" / "e1_final" / "selection.json"

_CHECKPOINT_NAME = re.compile(r"^ep(\d+)\.pt$")


# ---------------------------------------------------------------------------
# Validation and devices
# ---------------------------------------------------------------------------

def validate_job(seed: int, op: int, allowed_seeds: Iterable[int] = SEEDS) -> None:
    allowed = list(allowed_seeds)
    if seed not in allowed or op not in OPS:
        raise ValueError(f"seed must be in {allowed} and op in {list(OPS)}, got seed={seed} op={op}")


def resolve_device(name: str) -> str:
    if name == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "cpu":
        return "cpu"
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested but MPS is not available")
        return "mps"
    raise ValueError(f"unknown device {name!r}")


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ---------------------------------------------------------------------------
# E1 masks and phase-1 parent
# ---------------------------------------------------------------------------

def load_selected_mask(selection_path: Path, seed: int) -> tuple[Path, str]:
    """Return (mask_path, expected_sha256) for ``seed`` from the E1 selection file."""
    data = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    matches = [e for e in data["selected_masks_by_seed"] if int(e["seed"]) == seed]
    if len(matches) != 1:
        raise ValueError(f"selection file has {len(matches)} mask entries for seed {seed}")
    entry = matches[0]
    return Path(entry["mask_path"]), str(entry["mask_sha256"])


def verify_mask(selection_path: Path, seed: int) -> tuple[Path, str]:
    mask_path, expected = load_selected_mask(selection_path, seed)
    actual = sha256_file(mask_path)
    if actual != expected:
        raise ValueError(
            f"E1 mask SHA256 mismatch for seed {seed}: expected {expected}, got {actual} ({mask_path})"
        )
    return mask_path, actual


def load_mask(mask_path: Path) -> dict[str, torch.Tensor]:
    return torch.load(mask_path, map_location="cpu", weights_only=True)


def parent_path_for(parent_dir: Path, seed: int) -> Path:
    return Path(parent_dir) / f"phase1_general_seed{seed}.pt"


def load_parent(parent_path: Path, seed: int) -> tuple[nn.Module, dict[str, Any]]:
    """Load the pinned legacy phase-1 parent; returns (substrate, config) with strict weights."""
    payload = load_legacy_phase1_checkpoint(parent_path, seed=seed)
    config = payload["config"]
    substrate = BHNASubstrate(config)
    substrate.load_state_dict(payload["model_state_dict"], strict=True)
    return substrate, config


def _import_specialist():
    from bhna.specialists import Specialist

    return Specialist


def _import_train_one():
    from bhna.specialist_training import train_one

    return train_one


# ---------------------------------------------------------------------------
# Paths, resume planning and checkpoint loading
# ---------------------------------------------------------------------------

def job_dir(checkpoint_dir: Path, seed: int, op: int) -> Path:
    return Path(checkpoint_dir) / f"seed{seed}" / f"op{op}"


def checkpoint_path(checkpoint_dir: Path, seed: int, op: int, epoch: int) -> Path:
    return job_dir(checkpoint_dir, seed, op) / f"ep{epoch}.pt"


def result_path(results_dir: Path, seed: int, op: int, epoch: int) -> Path:
    return Path(results_dir) / f"seed{seed}_op{op}_ep{epoch}.json"


def scan_checkpoints(jdir: Path) -> dict[int, Path]:
    """Map checkpoint epoch -> path for canonical ``ep{E}.pt`` files (temp files ignored)."""
    found: dict[int, Path] = {}
    if not jdir.is_dir():
        return found
    for path in jdir.iterdir():
        match = _CHECKPOINT_NAME.match(path.name)
        if match and path.is_file() and int(match.group(1)) in CHECKPOINT_EPOCHS:
            found[int(match.group(1))] = path
    return dict(sorted(found.items()))


def plan_resume(checkpoint_dir: Path, results_dir: Path, seed: int, op: int) -> dict[str, Any]:
    """Describe existing state: checkpoints, epochs lacking a record, and the latest epoch."""
    ckpts = scan_checkpoints(job_dir(checkpoint_dir, seed, op))
    missing = [e for e in ckpts if not result_path(results_dir, seed, op, e).is_file()]
    return {
        "checkpoints": ckpts,
        "missing_records": missing,
        "latest": max(ckpts) if ckpts else None,
    }


def job_is_complete(checkpoint_dir: Path, results_dir: Path, seed: int, op: int) -> bool:
    ckpts = scan_checkpoints(job_dir(checkpoint_dir, seed, op))
    if FINAL_EPOCH not in ckpts:
        return False
    return all(result_path(results_dir, seed, op, e).is_file() for e in CHECKPOINT_EPOCHS)


def load_verified_checkpoint(
    path: Path,
    *,
    seed: int,
    op: int,
    epoch: int,
    mask_sha256: str,
    config: Any,
    parent_path: Path,
) -> dict[str, Any]:
    """Load a checkpoint and check its provenance and identity against this job."""
    data = load_checkpoint(path, config=config, parent_checkpoint=parent_path)
    expected = {"seed": seed, "op": op, "epoch": epoch, "mask_sha256": mask_sha256}
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"checkpoint {path} has {key}={data.get(key)!r}, expected {value!r}")
    if not isinstance(data.get("metrics"), dict):
        raise ValueError(f"checkpoint {path} has no stored metrics")
    return data


# ---------------------------------------------------------------------------
# Record publication
# ---------------------------------------------------------------------------

def _plain(value: Any) -> Any:
    """Convert tensors and nested containers into JSON-serialisable builtins."""
    if torch.is_tensor(value):
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def publish_record(
    results_dir: Path,
    *,
    seed: int,
    op: int,
    epoch: int,
    metrics: Mapping[str, Any],
    checkpoint_path: Path,
    parent_path: Path,
    config: Any,
    mask_sha256: str,
    device: str,
    git_sha: str,
    active_counts: tuple[int, int, int],
    wall_time_s: float,
    allocation: str = "e2",
) -> Path:
    """Write ``seed{S}_op{O}_ep{E}.json`` for one checkpoint and return its path."""
    missing = [k for k in RECORD_METRICS if k not in metrics]
    if missing:
        raise ValueError(f"metrics for ep{epoch} missing {missing}")
    active_params, total_params, active_flops = (int(x) for x in active_counts)
    flat = {
        "seed": seed,
        "op": op,
        "epoch": epoch,
        **{k: _plain(metrics[k]) for k in RECORD_METRICS},
        "mask_sha256": mask_sha256,
    }
    if allocation == "a4":
        ps, pe = ALLOCATION_A4[op]
        flat["allocation"] = allocation
        flat["private_start"] = ps
        flat["private_end"] = pe
    record = make_run_record(
        experiment_id=EXPERIMENT_IDS[allocation],
        seed=seed,
        active_params=active_params,
        total_params=total_params,
        active_flops=active_flops,
        checkpoint_path=str(Path(checkpoint_path).resolve()),
        phase=PHASE,
        git_sha=git_sha,
        config=config,
        parent_checkpoint=parent_path,
        device=device,
        wall_time_s=wall_time_s,
        arm=f"op{op}",
        metrics=flat,
    )
    return write_run_record(result_path(results_dir, seed, op, epoch), record)


def republish_missing(
    *,
    checkpoint_dir: Path,
    results_dir: Path,
    seed: int,
    op: int,
    mask_sha256: str,
    config: Any,
    parent_path: Path,
    device: str,
    git_sha: str,
    active_counts: tuple[int, int, int],
    wall_time_s: float,
    emit: Callable[[str], None],
    allocation: str = "e2",
) -> list[int]:
    """Publish records for existing checkpoints that lack one; never retrains or rewrites checkpoints."""
    plan = plan_resume(checkpoint_dir, results_dir, seed, op)
    republished: list[int] = []
    for epoch in plan["missing_records"]:
        cp = plan["checkpoints"][epoch]
        data = load_verified_checkpoint(
            cp, seed=seed, op=op, epoch=epoch, mask_sha256=mask_sha256,
            config=config, parent_path=parent_path,
        )
        out = publish_record(
            results_dir, seed=seed, op=op, epoch=epoch, metrics=data["metrics"],
            checkpoint_path=cp, parent_path=parent_path, config=config,
            mask_sha256=mask_sha256, device=device, git_sha=git_sha,
            active_counts=active_counts, wall_time_s=wall_time_s,
            allocation=allocation,
        )
        emit(f"seed{seed} op{op}: republished record for ep{epoch} -> {out}")
        republished.append(epoch)
    return republished


def make_on_checkpoint(
    *,
    checkpoint_dir: Path,
    results_dir: Path,
    seed: int,
    op: int,
    mask_sha256: str,
    config: Any,
    parent_path: Path,
    device: str,
    git_sha: str,
    model: nn.Module,
    active_counts: tuple[int, int, int],
    started: float,
    emit: Callable[[str], None],
    published: list[int],
    allocation: str = "e2",
) -> Callable[[int, Mapping[str, Any], Mapping[str, Any]], None]:
    """Build the train_one callback that saves a checkpoint then publishes its record."""

    def on_checkpoint(epoch: int, metrics: Mapping[str, Any], state: Mapping[str, Any]) -> None:
        if epoch not in CHECKPOINT_EPOCHS:
            raise ValueError(f"unexpected checkpoint epoch {epoch}; expected one of {list(CHECKPOINT_EPOCHS)}")
        metrics_plain = _plain(dict(metrics))
        cp = checkpoint_path(checkpoint_dir, seed, op, epoch)
        payload = {
            **state,
            "seed": seed,
            "op": op,
            "epoch": epoch,
            "mask_sha256": mask_sha256,
            "metrics": metrics_plain,
            "source_units": model.source_units.detach().cpu().clone(),
        }
        if allocation == "a4":
            payload["allocation"] = allocation
            payload["private_slice"] = list(ALLOCATION_A4[op])
        # save_checkpoint refuses to overwrite an existing checkpoint (FileExistsError).
        save_checkpoint(cp, payload, config=config, parent_checkpoint=parent_path)
        out = publish_record(
            results_dir, seed=seed, op=op, epoch=epoch, metrics=metrics_plain,
            checkpoint_path=cp, parent_path=parent_path, config=config,
            mask_sha256=mask_sha256, device=device, git_sha=git_sha,
            active_counts=active_counts, wall_time_s=time.monotonic() - started,
            allocation=allocation,
        )
        published.append(epoch)
        emit(f"seed{seed} op{op}: published ep{epoch} checkpoint and record -> {out}")

    return on_checkpoint


# ---------------------------------------------------------------------------
# Job execution
# ---------------------------------------------------------------------------

def _stdout(msg: str) -> None:
    print(msg, flush=True)


def _tee(log: Callable[[str], None], log_file: Path) -> Callable[[str], None]:
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        log(msg)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    return emit


def _run_admitted(
    *,
    seed: int,
    op: int,
    job_id: str,
    checkpoint_dir: Path,
    results_dir: Path,
    parent_path: Path,
    mask_path: Path,
    mask_sha: str,
    device: str,
    specialist_cls: Any,
    train_fn: Any,
    parent_loader: Callable[[Path, int], tuple[nn.Module, dict[str, Any]]],
    emit: Callable[[str], None],
    allocation: str = "e2",
) -> dict[str, Any]:
    started = time.monotonic()
    substrate, config = parent_loader(parent_path, seed)
    spec_kwargs: dict[str, Any] = {}
    if allocation == "a4":
        spec_kwargs["private"] = ALLOCATION_A4[op]
    model = specialist_cls(substrate, load_mask(mask_path), op, seed, **spec_kwargs).to(device)
    active_counts = tuple(int(x) for x in model.active_counts())
    sha = git_sha()

    jdir = job_dir(checkpoint_dir, seed, op)
    jdir.mkdir(parents=True, exist_ok=True)
    common = dict(
        checkpoint_dir=checkpoint_dir, results_dir=results_dir, seed=seed, op=op,
        mask_sha256=mask_sha, config=config, parent_path=parent_path, device=device,
        git_sha=sha, active_counts=active_counts, allocation=allocation,
    )
    republished = republish_missing(
        **common, wall_time_s=time.monotonic() - started, emit=emit,
    )

    plan = plan_resume(checkpoint_dir, results_dir, seed, op)
    latest = plan["latest"]
    if latest == FINAL_EPOCH:
        emit(f"seed{seed} op{op}: complete (ep{FINAL_EPOCH} and all records present); nothing to train")
        return {"seed": seed, "op": op, "status": "complete", "published": [],
                "republished": republished, "resumed_from": None, "job_id": job_id}

    resume = None
    if latest is None:
        emit(f"seed{seed} op{op}: starting training from scratch")
    else:
        resume = load_verified_checkpoint(
            plan["checkpoints"][latest], seed=seed, op=op, epoch=latest,
            mask_sha256=mask_sha, config=config, parent_path=parent_path,
        )
        emit(f"seed{seed} op{op}: resuming from ep{latest}")

    published: list[int] = []
    on_checkpoint = make_on_checkpoint(
        **common, started=started, emit=emit, published=published, model=model,
    )
    train_fn(model, op, seed, device, on_checkpoint, resume=resume, log=emit)

    if not job_is_complete(checkpoint_dir, results_dir, seed, op):
        raise RuntimeError(
            f"training for seed{seed} op{op} returned before ep{FINAL_EPOCH} and all records were published"
        )
    return {"seed": seed, "op": op, "status": "trained", "published": published,
            "republished": republished, "resumed_from": latest, "job_id": job_id}


def run_job(
    seed: int,
    op: int,
    *,
    checkpoint_dir: Path,
    results_dir: Path,
    parent_dir: Path,
    device: str,
    queue_root: Path,
    selection_path: Path,
    specialist_cls: Any = None,
    train_fn: Any = None,
    log: Callable[[str], None] = _stdout,
    parent_loader: Callable[[Path, int], tuple[nn.Module, dict[str, Any]]] | None = None,
    allocation: str = "e2",
) -> dict[str, Any]:
    """Run or resume one E2/A4 specialist job. Complete jobs return without admission or training."""
    allowed_seeds: Iterable[int] = SEEDS
    if Path(selection_path).is_file():
        sel_data = json.loads(Path(selection_path).read_text(encoding="utf-8"))
        allowed_seeds = [int(e["seed"]) for e in sel_data.get("selected_masks_by_seed", [])]
    validate_job(seed, op, allowed_seeds=allowed_seeds)
    if allocation not in ALLOCATIONS:
        raise ValueError(f"unknown allocation {allocation!r}; expected one of {sorted(ALLOCATIONS)}")
    dev = resolve_device(device)
    checkpoint_dir, results_dir = Path(checkpoint_dir), Path(results_dir)

    if job_is_complete(checkpoint_dir, results_dir, seed, op):
        log(f"seed{seed} op{op}: already complete (ep{FINAL_EPOCH} and all records present); exiting")
        return {"seed": seed, "op": op, "status": "complete", "published": [],
                "republished": [], "resumed_from": None, "job_id": None}

    mask_path, mask_sha = verify_mask(Path(selection_path), seed)
    parent_path = parent_path_for(parent_dir, seed)

    queue = AdmissionQueue(queue_root, max_jobs=1, threads_per_job=1)
    job_id = queue.acquire(owner="03_train_specialists", job_id=f"e2_s{seed}_o{op}_{int(time.time())}")
    emit = _tee(log, queue.log_path(job_id))
    status, detail = "failed", "not finished"
    try:
        result = _run_admitted(
            seed=seed, op=op, job_id=job_id, checkpoint_dir=checkpoint_dir,
            results_dir=results_dir, parent_path=parent_path, mask_path=mask_path,
            mask_sha=mask_sha, device=dev,
            specialist_cls=specialist_cls or _import_specialist(),
            train_fn=train_fn or _import_train_one(),
            parent_loader=parent_loader or load_parent,
            emit=emit,
            allocation=allocation,
        )
        status, detail = "succeeded", result["status"]
        return result
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        queue.finish(job_id, status, detail)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train E2 atomic specialists (resumable).")
    p.add_argument("--seed", type=int, help="single-job seed")
    p.add_argument("--op", type=int, help="single-job operation id (0..5)")
    p.add_argument("--all", action="store_true", help="run every seed x op 0..5 sequentially")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="seeds for --all (default 0..4)")
    p.add_argument("--e1-selection", type=Path, default=DEFAULT_SELECTION)
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT_DIR)
    p.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    p.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    p.add_argument("--allocation", choices=tuple(ALLOCATIONS), default="e2")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all:
        if args.seed is not None or args.op is not None:
            parser.error("--all cannot be combined with --seed/--op")
        jobs = [(s, o) for s in args.seeds for o in OPS]
    else:
        if args.seed is None or args.op is None:
            parser.error("single-job mode requires --seed and --op (or use --all)")
        jobs = [(args.seed, args.op)]
    allowed_seeds = set(SEEDS)
    if args.e1_selection.is_file():
        sel_data = json.loads(args.e1_selection.read_text(encoding="utf-8"))
        allowed_seeds = {int(e["seed"]) for e in sel_data.get("selected_masks_by_seed", [])}
    for seed, op in jobs:
        if seed not in allowed_seeds or op not in OPS:
            parser.error(f"seed must be in {sorted(allowed_seeds)} and op in {list(OPS)}")
    try:
        device = resolve_device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    torch.set_num_threads(1)
    for seed, op in jobs:
        run_job(
            seed,
            op,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
            parent_dir=args.parent_dir,
            device=device,
            queue_root=args.queue,
            selection_path=args.e1_selection,
            allocation=args.allocation,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
