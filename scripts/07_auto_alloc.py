#!/usr/bin/env python3
"""Amendment A11 automatic, validation-only width allocation.

Grid phase, per seed S (0..9), op O (0..5) and width W in {10, 20, 40, 60, 80}:
  one admission-queue job trains a Specialist with private units 160:160+W using the
  E2/A4 recipe (``train_one``) on the seed's parent and E1 mask. Only the final-epoch
  state is saved, to ``checkpoint-dir/seed{S}/op{O}_w{W}.pt``, and a cell record
  ``out/seed{S}_op{O}_w{W}.json`` is written. Cells with a record are skipped.

Selection phase, per seed, once its 30 cells exist:
  ``choose_allocation`` on validation FVU only; the six chosen checkpoints are reloaded
  (SHA-verified) and evaluated on CPU: per-op atomic eval R^2 and the A1 chain sets via
  ``specialist_step``. Writes ``out/seed{S}.json``.

Summary, ``out/summary.json``: per-depth describe for spec_auto; paired contrasts
spec_auto minus dense_joint (primary), spec_alloc and moe_top1 at every depth; primary
verdicts at depths 2 and 8; chosen allocations and width counts per op.

Artifacts are never overwritten (checkpoints via ``save_checkpoint``; records and seed
files are written only when absent). ``--tiny`` is a test-only configuration.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.admission import AdmissionQueue  # noqa: E402
from bhna.auto_alloc import BUDGET, WIDTH_GRID, choose_allocation, grid_private  # noqa: E402
from bhna.chain_eval import DEPTHS, chain_predict, make_chain_sets, specialist_step  # noqa: E402
from bhna.data import NUM_ACTIVE_OPS, compute_r2  # noqa: E402
from bhna.dense_control import a2_verdict  # noqa: E402
from bhna.io import load_checkpoint, save_checkpoint, sha256_file  # noqa: E402
from bhna.specialist_training import CHECKPOINT_EPOCHS, make_atomic_stream, train_one  # noqa: E402
from bhna.specialists import Specialist  # noqa: E402

EXPERIMENT_ID = "bhna_v1_a11_auto_alloc"
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(10))
OPS: tuple[int, ...] = tuple(range(NUM_ACTIVE_OPS))
FINAL_EPOCH: int = max(CHECKPOINT_EPOCHS)
N_EVAL_FULL: int = 4000
TINY_CONFIG: dict[str, Any] = {"epochs": 2, "n_train": 512, "n_eval": 256, "checkpoints": (2,)}
TINY_N_EVAL: int = TINY_CONFIG["n_eval"]
VERDICT_DEPTHS: tuple[int, ...] = (2, 8)
PRIMARY_CONTRAST = "spec_auto_minus_dense_joint"
DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "a11_auto"
DEFAULT_OUT = ROOT / "results" / "a11_auto"
DEFAULT_QUEUE = ROOT / "campaign" / "queue"
E1_TOL = 1e-3

# Amendment A11 verdict labels: the A2/A4 thresholds with A11 wording.
_VERDICT_RELABEL_A11: dict[str, str] = {
    "Specialization beyond capacity": "Specialists better",
    "Capacity explains the A1 gain": "Equivalent",
    "Dense better": "Dense better",
    "Inconclusive": "Inconclusive",
}


def relabel_verdict(raw_verdict: str) -> str:
    """Map an ``a2_verdict`` label to its A11 label (same thresholds)."""
    if raw_verdict not in _VERDICT_RELABEL_A11:
        raise ValueError(f"unexpected a2_verdict label {raw_verdict!r}")
    return _VERDICT_RELABEL_A11[raw_verdict]


def _load_module(name: str, rel_path: str) -> Any:
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_module("eval_chains_03b", "scripts/03b_eval_chains.py")
INCONTEXT = _load_module("incontext_05_a11", "scripts/05_incontext.py")


# ---------------------------------------------------------------------------
# Provenance and path helpers
# ---------------------------------------------------------------------------

def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def resolve_device(name: str) -> str:
    if name not in ("auto", "cpu", "mps"):
        raise ValueError(f"unknown device {name!r}")
    if name == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("device 'mps' requested but MPS is not available")
    return name


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def cell_checkpoint_path(checkpoint_dir: Path, seed: int, op: int, width: int) -> Path:
    return Path(checkpoint_dir) / f"seed{seed}" / f"op{op}_w{width}.pt"


def cell_record_path(out: Path, seed: int, op: int, width: int) -> Path:
    return Path(out) / f"seed{seed}_op{op}_w{width}.json"


def _write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_e1_mask_a11(e1_selection: Path, seed: int) -> tuple[dict[str, torch.Tensor], str]:
    """Load the seed's E1 mask, resolving repo-relative paths against the repo root, and verify its SHA."""
    data = json.loads(Path(e1_selection).read_text(encoding="utf-8"))
    matches = [e for e in data["selected_masks_by_seed"] if int(e["seed"]) == seed]
    if len(matches) != 1:
        raise ValueError(f"E1 selection has {len(matches)} mask entries for seed {seed}")
    entry = matches[0]
    raw = Path(entry["mask_path"])
    mask_path = raw if raw.is_absolute() else ROOT / raw
    actual = sha256_file(mask_path)
    expected = str(entry["mask_sha256"])
    if actual != expected:
        raise ValueError(f"E1 mask SHA256 mismatch for seed {seed}: expected {expected}, got {actual}")
    masks = torch.load(mask_path, map_location="cpu", weights_only=True)
    return masks, actual


class SeedContext:
    """Per-seed parent, E1 mask and comparator locations, loaded fresh for each use."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.src = INCONTEXT.sources_for_seed(seed)

    def parent(self) -> dict[str, Any]:
        return EVAL.load_parent(self.src.parent_dir, self.seed)

    def mask(self) -> tuple[dict[str, torch.Tensor], str]:
        return load_e1_mask_a11(self.src.e1_selection, self.seed)


# ---------------------------------------------------------------------------
# Grid phase
# ---------------------------------------------------------------------------

def _grid_record(
    *, seed: int, op: int, width: int, device: str, ckpt: Path, parent: Mapping[str, Any],
    mask_sha: str, epoch: int, metrics: Mapping[str, Any], wall_time_s: float, tiny: bool,
) -> dict[str, Any]:
    val_r2 = float(metrics["val_atomic_r2"])
    return {
        "experiment_id": EXPERIMENT_ID,
        "seed": seed,
        "op": op,
        "width": width,
        "private": list(grid_private(width)),
        "epoch": int(epoch),
        "val_atomic_r2": val_r2,
        "eval_atomic_r2": float(metrics["eval_atomic_r2"]),
        "val_fvu": 1.0 - val_r2,
        "train_loss": float(metrics["train_loss"]),
        "checkpoint_path": _display_path(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "parent_checkpoint_sha256": parent["sha256"],
        "mask_sha256": mask_sha,
        "device": device,
        "wall_time_s": float(wall_time_s),
        "tiny": tiny,
    }


def _verify_checkpoint(data: Mapping[str, Any], *, seed: int, op: int, width: int, mask_sha: str) -> None:
    expected = {"seed": seed, "op": op, "width": width, "mask_sha256": mask_sha}
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"checkpoint {key}={data.get(key)!r}, expected {value!r}")


def train_cell(
    *, seed: int, op: int, width: int, device: str, checkpoint_dir: Path, out: Path, tiny: bool,
) -> dict[str, Any]:
    """Train (or recover from an existing final-epoch checkpoint) one grid cell and write its record."""
    ctx = SeedContext(seed)
    parent = ctx.parent()
    masks, mask_sha = ctx.mask()
    ckpt = cell_checkpoint_path(checkpoint_dir, seed, op, width)
    record_path = cell_record_path(out, seed, op, width)
    started = time.monotonic()

    if ckpt.exists():
        # A checkpoint without a record means an interrupted cell; reuse the saved final state, do not retrain.
        data = load_checkpoint(ckpt, config=parent["config"], parent_checkpoint=parent["path"])
        _verify_checkpoint(data, seed=seed, op=op, width=width, mask_sha=mask_sha)
        record = _grid_record(
            seed=seed, op=op, width=width, device=device, ckpt=ckpt, parent=parent, mask_sha=mask_sha,
            epoch=data["epoch"], metrics=data["metrics"], wall_time_s=time.monotonic() - started, tiny=tiny,
        )
        _write_new_json(record_path, record)
        return {**record, "_status": "recovered"}

    model = Specialist(EVAL.build_substrate(parent), masks, op, seed, private=grid_private(width))
    model = model.to(device)
    final: dict[str, Any] = {}

    def on_checkpoint(epoch: int, metrics: dict[str, Any], state: dict[str, Any]) -> None:
        if epoch == final_epoch:
            final.update(epoch=epoch, metrics=metrics, state=state)

    final_epoch = int(TINY_CONFIG["epochs"]) if tiny else FINAL_EPOCH
    train_one(
        model, op, seed, device, on_checkpoint,
        log=lambda _msg: None,
        _test_config=TINY_CONFIG if tiny else None,
    )
    if not final:
        raise RuntimeError(f"seed{seed} op{op} w{width}: no final-epoch state at epoch {final_epoch}")
    state = final["state"]
    payload = {
        **state,
        "seed": seed,
        "op": op,
        "width": width,
        "private": list(grid_private(width)),
        "mask_sha256": mask_sha,
        "metrics": final["metrics"],
        "experiment_id": EXPERIMENT_ID,
    }
    save_checkpoint(ckpt, payload, config=parent["config"], parent_checkpoint=parent["path"])
    record = _grid_record(
        seed=seed, op=op, width=width, device=device, ckpt=ckpt, parent=parent, mask_sha=mask_sha,
        epoch=final["epoch"], metrics=final["metrics"], wall_time_s=time.monotonic() - started, tiny=tiny,
    )
    _write_new_json(record_path, record)
    return {**record, "_status": "trained"}


def run_grid_cell(
    *, seed: int, op: int, width: int, device: str, checkpoint_dir: Path, out: Path, tiny: bool,
    queue: AdmissionQueue, owner: str,
) -> str:
    """Run one grid cell as an admission-queue job unless its record already exists."""
    if cell_record_path(out, seed, op, width).exists():
        return "skipped"
    job_id = queue.acquire(owner=owner, job_id=f"a11-s{seed}-op{op}-w{width}")
    status, detail = "failed", None
    try:
        result = train_cell(
            seed=seed, op=op, width=width, device=device, checkpoint_dir=checkpoint_dir, out=out, tiny=tiny,
        )
        status = "succeeded"
        return result["_status"]
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        queue.finish(job_id, status, detail)


# ---------------------------------------------------------------------------
# Selection phase
# ---------------------------------------------------------------------------

def load_grid_records(out: Path, seed: int) -> dict[tuple[int, int], dict[str, Any]]:
    records: dict[tuple[int, int], dict[str, Any]] = {}
    for op in OPS:
        for width in WIDTH_GRID:
            path = cell_record_path(out, seed, op, width)
            if not path.is_file():
                raise FileNotFoundError(f"seed {seed}: grid cell record missing: {path}")
            records[(op, width)] = json.loads(path.read_text(encoding="utf-8"))
    return records


def load_chosen_specialist(
    *, ctx: SeedContext, op: int, width: int, record: Mapping[str, Any], checkpoint_dir: Path,
    parent: Mapping[str, Any], masks: Mapping[str, torch.Tensor], mask_sha: str,
) -> Specialist:
    """Reload one grid checkpoint on CPU, verifying its SHA-256 and provenance."""
    ckpt = cell_checkpoint_path(checkpoint_dir, ctx.seed, op, width)
    actual = sha256_file(ckpt)
    if actual != str(record["checkpoint_sha256"]):
        raise ValueError(f"seed {ctx.seed} op {op} w{width}: checkpoint SHA256 mismatch ({ckpt})")
    data = load_checkpoint(ckpt, config=parent["config"], parent_checkpoint=parent["path"])
    _verify_checkpoint(data, seed=ctx.seed, op=op, width=width, mask_sha=mask_sha)
    model = Specialist(EVAL.build_substrate(parent), masks, op, ctx.seed, private=grid_private(width))
    model.load_state_dict(data["model_state_dict"], strict=True)
    return model.float().eval()


def select_seed(
    seed: int, *, checkpoint_dir: Path, out: Path, device_tag: str, tiny: bool, sha: str,
) -> dict[str, Any]:
    """Choose widths from validation FVU, then evaluate the chosen specialists on CPU."""
    records = load_grid_records(out, seed)
    val_fvu = {op: {w: float(records[(op, w)]["val_fvu"]) for w in WIDTH_GRID} for op in OPS}
    chosen = choose_allocation(val_fvu)

    ctx = SeedContext(seed)
    parent = ctx.parent()
    masks, mask_sha = ctx.mask()
    n_eval = TINY_N_EVAL if tiny else N_EVAL_FULL
    specialists: dict[int, Specialist] = {}
    atomic: dict[str, Any] = {}
    with torch.no_grad():
        for op in OPS:
            width = int(chosen["widths"][op])
            model = load_chosen_specialist(
                ctx=ctx, op=op, width=width, record=records[(op, width)],
                checkpoint_dir=checkpoint_dir, parent=parent, masks=masks, mask_sha=mask_sha,
            )
            specialists[op] = model
            enc, target = make_atomic_stream(op, seed, "eval", n_eval)
            r2 = compute_r2(target, model(enc).detach().cpu())
            train_r2 = float(records[(op, width)]["eval_atomic_r2"])
            if abs(r2 - train_r2) > E1_TOL:
                raise ValueError(f"seed {seed} op {op}: reloaded eval R^2 {r2} != training {train_r2}")
            atomic[str(op)] = {"width": width, "eval_atomic_r2": float(r2), "train_eval_atomic_r2": train_r2}

    chain_sets = make_chain_sets(seed)
    step = specialist_step(specialists)
    evaluated = EVAL.evaluate_arm(lambda cs: chain_predict(step, cs), chain_sets)
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "seed": seed,
        "git_sha": sha,
        "tiny": tiny,
        "device": "cpu",
        "allocation": {str(op): int(w) for op, w in chosen["widths"].items()},
        "objective": float(chosen["objective"]),
        "total_width": int(chosen["total_width"]),
        "val_fvu_chosen": {str(op): val_fvu[op][int(chosen["widths"][op])] for op in OPS},
        "atomic": atomic,
        "depths": evaluated["depths"],
        "slope": evaluated["slope"],
        "n_per_depth": {str(d): chain_sets[d].n for d in DEPTHS},
        "parent": {"checkpoint": parent["path"].name, "sha256": parent["sha256"]},
        "mask_sha256": mask_sha,
        "grid_device": device_tag,
    }
    return payload


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _comparator_log10(path: Path) -> dict[int, float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {d: float(data["depths"][str(d)]["log10_fvu"]) for d in DEPTHS}


def comparator_paths(seed: int) -> dict[str, Path]:
    src = INCONTEXT.sources_for_seed(seed)
    return {
        "dense_joint": src.a2_dir / f"seed{seed}.json",
        "spec_alloc": src.a4_eval_dir / f"seed{seed}.json",
        "moe_top1": src.a6_dir / f"seed{seed}_moe_top1.json",
    }


def build_summary(seed_payloads: Mapping[int, Mapping[str, Any]], *, sha: str, tiny: bool) -> dict[str, Any]:
    seeds = sorted(seed_payloads)
    auto = {s: {d: float(seed_payloads[s]["depths"][str(d)]["log10_fvu"]) for d in DEPTHS} for s in seeds}
    auto_slope = {s: float(seed_payloads[s]["slope"]) for s in seeds}
    comps = {s: {name: _comparator_log10(p) for name, p in comparator_paths(s).items()} for s in seeds}

    per_depth = {str(d): EVAL.describe([auto[s][d] for s in seeds]) for d in DEPTHS}
    contrasts: dict[str, Any] = {}
    for name, comp in (("spec_auto_minus_dense_joint", "dense_joint"),
                       ("spec_auto_minus_spec_alloc", "spec_alloc"),
                       ("spec_auto_minus_moe_top1", "moe_top1")):
        depths_out: dict[str, Any] = {}
        for d in DEPTHS:
            diffs = [auto[s][d] - comps[s][comp][d] for s in seeds]
            depths_out[str(d)] = EVAL.paired_stats(diffs)
        entry: dict[str, Any] = {"comparator": comp, "seeds": seeds, "per_depth": depths_out}
        if name == PRIMARY_CONTRAST:
            verdicts: dict[str, Any] = {}
            for d in VERDICT_DEPTHS:
                stats = depths_out[str(d)]
                if stats.get("ci90") is None or stats.get("p_one_sided") is None:
                    verdicts[str(d)] = {"label": None, "reason": "needs n >= 2 and scipy"}
                else:
                    raw = a2_verdict(stats)
                    verdicts[str(d)] = {"label": relabel_verdict(raw), "raw": raw}
            entry["verdicts"] = verdicts
        contrasts[name] = entry

    allocations = {
        str(s): {
            "widths": {str(op): int(seed_payloads[s]["allocation"][str(op)]) for op in OPS},
            "total_width": int(seed_payloads[s]["total_width"]),
            "objective": float(seed_payloads[s]["objective"]),
        }
        for s in seeds
    }
    width_counts = {
        str(op): {str(w): sum(1 for s in seeds if int(seed_payloads[s]["allocation"][str(op)]) == w)
                  for w in WIDTH_GRID}
        for op in OPS
    }
    return {
        "experiment_id": EXPERIMENT_ID,
        "git_sha": sha,
        "tiny": tiny,
        "seeds": seeds,
        "depths": list(DEPTHS),
        "verdict_depths": list(VERDICT_DEPTHS),
        "width_grid": list(WIDTH_GRID),
        "budget": BUDGET,
        "spec_auto": {"per_depth": per_depth, "slope": EVAL.describe([auto_slope[s] for s in seeds])},
        "paired": contrasts,
        "allocations": allocations,
        "width_counts": width_counts,
        "comparator_paths": {str(s): {k: _display_path(v) for k, v in comparator_paths(s).items()} for s in seeds},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Amendment A11 automatic validation-only width allocation.")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    p.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    seeds = list(args.seeds)
    if any(s < 0 or s > 9 for s in seeds) or len(set(seeds)) != len(seeds):
        parser.error("--seeds must be unique integers in 0..9")

    torch.set_num_threads(1)
    device = resolve_device(args.device)
    sha = git_sha()
    out: Path = args.out
    ckpt_dir: Path = args.checkpoint_dir
    queue = AdmissionQueue(args.queue, max_jobs=1, threads_per_job=1)
    print(f"device={device} tiny={args.tiny} out={out} checkpoints={ckpt_dir}", flush=True)

    for seed in seeds:
        for op in OPS:
            for width in WIDTH_GRID:
                status = run_grid_cell(
                    seed=seed, op=op, width=width, device=device, checkpoint_dir=ckpt_dir, out=out,
                    tiny=args.tiny, queue=queue, owner="a11-auto",
                )
                print(f"seed{seed} op{op} w{width}: {status}", flush=True)
        seed_path = out / f"seed{seed}.json"
        if seed_path.exists():
            print(f"seed{seed}: selection already recorded, skipping", flush=True)
            continue
        payload = select_seed(seed, checkpoint_dir=ckpt_dir, out=out, device_tag=device, tiny=args.tiny, sha=sha)
        _write_new_json(seed_path, payload)
        print(f"seed{seed}: allocation {payload['allocation']} total={payload['total_width']}", flush=True)

    payloads: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        seed_path = out / f"seed{seed}.json"
        if seed_path.exists():
            payloads[seed] = json.loads(seed_path.read_text(encoding="utf-8"))
    if payloads:
        summary = build_summary(payloads, sha=sha, tiny=args.tiny)
        _write_json(out / "summary.json", summary)
        print(f"wrote {out / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
