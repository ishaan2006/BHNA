#!/usr/bin/env python3
"""Amendment A2 dense fine-tune control: train, select, evaluate on A1 chain sets.

Per seed S (0..4): start from the pinned Phase 1 parent, build ``DenseControl`` (units
160:400 initialized as the six E2 specialists were), train jointly on the union of the
six E2 atomic training streams, select an epoch on validation R^2 only, then evaluate
the selected checkpoint as a chain via ``chain_predict(phase1_step(model), cs)`` on the
identical A1 chain sets.

Artifacts:
  checkpoint-dir/seed{S}/ep{E}.pt   E in CHECKPOINT_EPOCHS; never overwritten
  out/seed{S}_ep{E}.json            per-checkpoint metrics record
  out/seed{S}.json                  selected epoch, flag, per-depth scores, slope, checkpoint sha256, updates
  out/summary.json                  dense_chain mean/SD, paired contrasts vs A1 arms, A2 verdicts, update counts

Resumes from the latest existing checkpoint; complete seeds skip training. Summary uses
the A1 per-seed JSONs for the specialist_chain and phase1_chain values, cross-checked
against the A1 summary.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.admission import AdmissionQueue  # noqa: E402
from bhna.chain_eval import (  # noqa: E402
    DEPTHS,
    chain_predict,
    generator_spec,
    make_chain_sets,
    phase1_step,
    score,
    slope,
)
from bhna.data import NUM_ACTIVE_OPS  # noqa: E402
from bhna.dense_control import (  # noqa: E402
    A5_OP_WEIGHTS,
    DenseControl,
    a2_verdict,
    select_epoch,
    steps_per_epoch,
    train_dense,
)
from bhna.io import load_checkpoint, save_checkpoint, sha256_file  # noqa: E402
from bhna.specialist_training import CHECKPOINT_EPOCHS  # noqa: E402

EXPERIMENT_ID = "bhna_v1_a2_dense"
A5_EXPERIMENT_ID = "bhna_v1_a5_dense_reweighted"
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "a2_dense"
DEFAULT_OUT = ROOT / "results" / "a2_dense"
DEFAULT_PARENT_DIR = ROOT / "checkpoints"
DEFAULT_QUEUE = ROOT / "campaign" / "queue"
DEFAULT_A1_SUMMARY = ROOT / "results" / "a1_chain" / "summary.json"
DEFAULT_A1_DIR = ROOT / "results" / "a1_chain"
DEFAULT_E1_SELECTION = ROOT / "results" / "e1_final" / "selection.json"
VERDICT_DEPTHS: tuple[int, ...] = (2, 8)
ARM_SPECIALIST = "specialist_chain"
ARM_DENSE = "dense_chain"
ARM_PHASE1 = "phase1_chain"
N_TRAIN_PER_OP = 60_000  # E2 specialist training stream length per op
EPOCHS = 40
N_TRAIN_TOTAL_DENSE = 6 * N_TRAIN_PER_OP
A1_SUMMARY_TOL = 1e-12
_CHECKPOINT_NAME = re.compile(r"^ep(\d+)\.pt$")


def _load_eval_module():
    """Import scripts/03b_eval_chains.py for paired_stats and shared loaders (no edits to 03b)."""
    path = ROOT / "scripts" / "03b_eval_chains.py"
    spec = importlib.util.spec_from_file_location("eval_chains_03b", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval_module()


# ---------------------------------------------------------------------------
# Devices and provenance
# ---------------------------------------------------------------------------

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


def expected_update_counts() -> dict[str, int]:
    """Dense updates versus six E2 specialists' summed updates (PREREG A2)."""
    dense_per_epoch = steps_per_epoch(N_TRAIN_TOTAL_DENSE)
    specialist_per_op = steps_per_epoch(N_TRAIN_PER_OP)
    return {
        "dense_per_epoch": dense_per_epoch,
        "dense_total": EPOCHS * dense_per_epoch,
        "specialist_per_op_per_epoch": specialist_per_op,
        "specialists_total_6x": NUM_ACTIVE_OPS * EPOCHS * specialist_per_op,
    }


# ---------------------------------------------------------------------------
# Paths, checkpoints and records
# ---------------------------------------------------------------------------

def seed_checkpoint_dir(checkpoint_dir: Path, seed: int) -> Path:
    return Path(checkpoint_dir) / f"seed{seed}"


def checkpoint_path(checkpoint_dir: Path, seed: int, epoch: int) -> Path:
    return seed_checkpoint_dir(checkpoint_dir, seed) / f"ep{epoch}.pt"


def epoch_record_path(out: Path, seed: int, epoch: int) -> Path:
    return Path(out) / f"seed{seed}_ep{epoch}.json"


def scan_checkpoints(seed_dir: Path, checkpoint_epochs: tuple[int, ...] = CHECKPOINT_EPOCHS) -> dict[int, Path]:
    """Map checkpoint epoch -> path for canonical ``ep{E}.pt`` files in checkpoint_epochs."""
    found: dict[int, Path] = {}
    if not seed_dir.is_dir():
        return found
    for path in seed_dir.iterdir():
        match = _CHECKPOINT_NAME.match(path.name)
        if match and path.is_file() and int(match.group(1)) in checkpoint_epochs:
            found[int(match.group(1))] = path
    return dict(sorted(found.items()))


def load_verified_checkpoint(
    path: Path,
    *,
    seed: int,
    epoch: int,
    mask_sha256: str,
    config: Any,
    parent_path: Path,
) -> dict[str, Any]:
    """Load a checkpoint and check its provenance and identity."""
    data = load_checkpoint(path, config=config, parent_checkpoint=parent_path)
    for key, value in {"seed": seed, "epoch": epoch, "mask_sha256": mask_sha256}.items():
        if data.get(key) != value:
            raise ValueError(f"checkpoint {path} has {key}={data.get(key)!r}, expected {value!r}")
    if not isinstance(data.get("metrics"), dict):
        raise ValueError(f"checkpoint {path} has no stored metrics")
    return data


def publish_epoch_record(
    out: Path,
    *,
    seed: int,
    epoch: int,
    metrics: Mapping[str, Any],
    checkpoint: Path,
    mask_sha256: str,
    parent_path: Path,
    device: str,
    git_sha: str,
    active_counts: tuple[int, int, int],
    wall_time_s: float,
    experiment_id: str = EXPERIMENT_ID,
) -> Path:
    active_params, total_params, active_flops = (int(x) for x in active_counts)
    record = {
        "experiment_id": experiment_id,
        "seed": seed,
        "epoch": epoch,
        **dict(metrics),
        "active_params": active_params,
        "total_params": total_params,
        "active_flops": active_flops,
        "checkpoint_path": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "mask_sha256": mask_sha256,
        "parent_checkpoint_sha256": sha256_file(parent_path),
        "git_sha": git_sha,
        "device": device,
        "wall_time_s": float(wall_time_s),
    }
    path = epoch_record_path(out, seed, epoch)
    EVAL._write_json(path, record)
    return path


def make_on_checkpoint(
    *,
    checkpoint_dir: Path,
    out: Path,
    seed: int,
    mask_sha256: str,
    config: Any,
    parent_path: Path,
    device: str,
    git_sha: str,
    active_counts: tuple[int, int, int],
    started: float,
    emit: Callable[[str], None],
    experiment_id: str = EXPERIMENT_ID,
    checkpoint_epochs: tuple[int, ...] = CHECKPOINT_EPOCHS,
) -> Callable[[int, Mapping[str, Any], Mapping[str, Any]], None]:
    """Build the train_dense callback: save checkpoint (never overwrite), then publish its record."""

    def on_checkpoint(epoch: int, metrics: Mapping[str, Any], state: Mapping[str, Any]) -> None:
        if epoch not in checkpoint_epochs:
            raise ValueError(f"unexpected checkpoint epoch {epoch}; expected one of {list(checkpoint_epochs)}")
        cp = checkpoint_path(checkpoint_dir, seed, epoch)
        payload = {
            **state,
            "seed": seed,
            "epoch": epoch,
            "mask_sha256": mask_sha256,
            "metrics": dict(metrics),
        }
        save_checkpoint(cp, payload, config=config, parent_checkpoint=parent_path)
        rec = publish_epoch_record(
            out, seed=seed, epoch=epoch, metrics=metrics, checkpoint=cp, mask_sha256=mask_sha256,
            parent_path=parent_path, device=device, git_sha=git_sha, active_counts=active_counts,
            wall_time_s=time.monotonic() - started, experiment_id=experiment_id,
        )
        emit(f"seed{seed}: published ep{epoch} checkpoint and record -> {rec}")

    return on_checkpoint


def _tee(log: Callable[[str], None], log_file: Path) -> Callable[[str], None]:
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        log(msg)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    return emit


# ---------------------------------------------------------------------------
# Model construction and evaluation
# ---------------------------------------------------------------------------

def build_dense(parent: Mapping[str, Any], masks: Mapping[str, torch.Tensor], seed: int) -> DenseControl:
    """Fresh parent substrate (strict weights) wrapped as a DenseControl on CPU."""
    substrate = EVAL.build_substrate(parent)
    return DenseControl(substrate, masks, seed)


def evaluate_chains(model: nn.Module, seed: int) -> dict[str, Any]:
    """Score the model as a chain on every A1 chain set for ``seed`` (CPU, no teacher forcing)."""
    chain_sets = make_chain_sets(seed)
    step = phase1_step(model.eval())
    depths: dict[str, dict[str, float]] = {}
    log_by_depth: dict[int, float] = {}
    for depth in sorted(chain_sets):
        cs = chain_sets[depth]
        result = score(cs.y, chain_predict(step, cs))
        depths[str(depth)] = result
        log_by_depth[depth] = result["log10_fvu"]
    return {
        "depths": depths,
        "slope": slope(log_by_depth),
        "n_per_depth": {str(d): chain_sets[d].n for d in sorted(chain_sets)},
    }


# ---------------------------------------------------------------------------
# Per-seed job
# ---------------------------------------------------------------------------

def run_seed(
    seed: int,
    *,
    checkpoint_dir: Path,
    out: Path,
    parent_dir: Path,
    e1_selection: Path,
    device: str,
    queue: AdmissionQueue,
    sha: str,
    op_weights: tuple[float, ...] | None = None,
    experiment_id: str = EXPERIMENT_ID,
    tiny: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    checkpoint_epochs = (1, 2) if tiny else CHECKPOINT_EPOCHS
    started = time.monotonic()
    masks, mask_sha = EVAL.load_e1_mask(e1_selection, seed)
    parent = EVAL.load_parent(parent_dir, seed)
    parent_path = parent["path"]
    config = parent["config"]

    job_id = queue.acquire(owner="03c_dense_control", job_id=f"a2_s{seed}_{int(time.time())}")
    emit = _tee(log, queue.log_path(job_id))
    status, detail = "failed", "not finished"
    try:
        model = build_dense(parent, masks, seed)
        active_counts = model.active_counts()
        seed_dir = seed_checkpoint_dir(checkpoint_dir, seed)

        # Publish any checkpoint record that is missing (interrupted run).
        for epoch, cp in scan_checkpoints(seed_dir, checkpoint_epochs).items():
            if epoch_record_path(out, seed, epoch).is_file():
                continue
            data = load_verified_checkpoint(cp, seed=seed, epoch=epoch, mask_sha256=mask_sha,
                                            config=config, parent_path=parent_path)
            rec = publish_epoch_record(
                out, seed=seed, epoch=epoch, metrics=data["metrics"], checkpoint=cp,
                mask_sha256=mask_sha, parent_path=parent_path, device=device, git_sha=sha,
                active_counts=active_counts, wall_time_s=time.monotonic() - started,
                experiment_id=experiment_id,
                checkpoint_epochs=checkpoint_epochs,
            )
            emit(f"seed{seed}: republished record for ep{epoch} -> {rec}")

        existing = scan_checkpoints(seed_dir, checkpoint_epochs)
        latest = max(existing) if existing else None
        if latest == checkpoint_epochs[-1]:
            emit(f"seed{seed}: ep{latest} present; skipping training")
        else:
            resume = None
            if latest is None:
                emit(f"seed{seed}: starting dense training from scratch")
            else:
                resume = load_verified_checkpoint(existing[latest], seed=seed, epoch=latest,
                                                  mask_sha256=mask_sha, config=config, parent_path=parent_path)
                emit(f"seed{seed}: resuming dense training from ep{latest}")
            on_checkpoint = make_on_checkpoint(
                checkpoint_dir=checkpoint_dir, out=out, seed=seed, mask_sha256=mask_sha,
                config=config, parent_path=parent_path, device=device, git_sha=sha,
                active_counts=active_counts, started=started, emit=emit,
                experiment_id=experiment_id,
                checkpoint_epochs=checkpoint_epochs,
            )
            train_kwargs: dict[str, Any] = {"resume": resume, "log": emit}
            if op_weights is not None:
                train_kwargs["op_weights"] = op_weights
            if tiny:
                train_kwargs["_test_config"] = {"epochs": 2, "n_train": 512, "n_eval": 256, "checkpoints": (1, 2)}
            train_dense(model, seed, device, on_checkpoint, **train_kwargs)

        existing = scan_checkpoints(seed_dir, checkpoint_epochs)
        if set(existing) != set(checkpoint_epochs):
            raise RuntimeError(f"seed{seed}: checkpoints {sorted(existing)} do not cover {list(checkpoint_epochs)}")
        records = []
        for epoch in checkpoint_epochs:
            data = load_verified_checkpoint(existing[epoch], seed=seed, epoch=epoch,
                                            mask_sha256=mask_sha, config=config, parent_path=parent_path)
            records.append({**data["metrics"], "epoch": epoch})
        selection = select_epoch(records)
        chosen = int(selection["epoch"])
        chosen_path = existing[chosen]

        # Evaluate a fresh model reloaded from the selected checkpoint, on CPU.
        chosen_data = load_verified_checkpoint(chosen_path, seed=seed, epoch=chosen,
                                               mask_sha256=mask_sha, config=config, parent_path=parent_path)
        eval_model = build_dense(parent, masks, seed)
        eval_model.load_state_dict(chosen_data["model_state_dict"], strict=True)
        evaluated = evaluate_chains(eval_model, seed)

        final_updates = int(records[-1]["updates"])
        result = {
            "seed": seed,
            "experiment_id": experiment_id,
            "git_sha": sha,
            "generator": generator_spec(),
            "mask_sha256": mask_sha,
            "parent": {"checkpoint": parent_path.name, "sha256": parent["sha256"]},
            **({"op_weights": [float(w) for w in op_weights]} if op_weights is not None else {}),
            "selected_epoch": chosen,
            "flag": selection["flag"],
            "selection": selection,
            "epochs": [
                {
                    "epoch": int(r["epoch"]),
                    "updates": int(r["updates"]),
                    "mean_val_atomic_r2": float(r["mean_val_atomic_r2"]),
                    "val_atomic_r2": [float(v) for v in r["val_atomic_r2"]],
                    "eval_atomic_r2": [float(v) for v in r["eval_atomic_r2"]],
                }
                for r in records
            ],
            "checkpoint": {"path": str(chosen_path.resolve()), "sha256": sha256_file(chosen_path)},
            "updates_total": final_updates,
            "updates_at_selected": int(chosen_data["metrics"]["updates"]),
            "active_params": int(active_counts[0]),
            "total_params": int(active_counts[1]),
            "active_flops": int(active_counts[2]),
            "n_per_depth": evaluated["n_per_depth"],
            "depths": evaluated["depths"],
            "slope": evaluated["slope"],
        }
        EVAL._write_json(Path(out) / f"seed{seed}.json", result)
        emit(f"seed{seed}: selected ep{chosen} flag={selection['flag']} slope={evaluated['slope']:.6f}")
        status, detail = "succeeded", f"selected ep{chosen}"
        return result
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        queue.finish(job_id, status, detail)


# ---------------------------------------------------------------------------
# A1 inputs and summary
# ---------------------------------------------------------------------------

def load_a1_per_seed(a1_dir: Path, seeds: list[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        path = Path(a1_dir) / f"seed{seed}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        arms = data.get("arms", {})
        for arm in (ARM_SPECIALIST, ARM_PHASE1):
            if arm not in arms:
                raise ValueError(f"{path} lacks arm {arm!r}")
        out[seed] = data
    return out


def check_a1_summary(a1_summary: Mapping[str, Any], a1_by_seed: Mapping[int, Mapping[str, Any]]) -> None:
    """Cross-check per-seed A1 values against the A1 summary's per_seed arrays."""
    for arm in (ARM_SPECIALIST, ARM_PHASE1):
        summary_arm = a1_summary["arms"][arm]
        summary_seeds = [int(s) for s in summary_arm["seeds"]]
        for seed, data in a1_by_seed.items():
            if seed not in summary_seeds:
                raise ValueError(f"A1 summary has no {arm} entry for seed {seed}")
            idx = summary_seeds.index(seed)
            for depth in DEPTHS:
                summary_value = float(summary_arm["depths"][str(depth)]["log10_fvu"]["per_seed"][idx])
                seed_value = float(data["arms"][arm]["depths"][str(depth)]["log10_fvu"])
                if abs(summary_value - seed_value) > A1_SUMMARY_TOL:
                    raise ValueError(f"A1 summary/seed mismatch for {arm} seed {seed} depth {depth}")


def summarize(
    seed_results: list[Mapping[str, Any]],
    a1_by_seed: Mapping[int, Mapping[str, Any]] | None,
    *,
    sha: str,
    experiment_id: str = EXPERIMENT_ID,
) -> dict[str, Any]:
    seeds = sorted(int(r["seed"]) for r in seed_results)
    by_seed = {int(r["seed"]): r for r in seed_results}
    if a1_by_seed is not None and set(a1_by_seed) != set(seeds):
        raise ValueError("A1 per-seed inputs must cover exactly the evaluated seeds")

    def dense_log(seed: int, depth: int) -> float:
        return float(by_seed[seed]["depths"][str(depth)]["log10_fvu"])

    descriptive: dict[str, Any] = {ARM_DENSE: {}}
    for depth in DEPTHS:
        descriptive[ARM_DENSE][str(depth)] = EVAL.describe([dense_log(s, depth) for s in seeds])
    dense_slopes = [float(by_seed[s]["slope"]) for s in seeds]
    descriptive[ARM_DENSE]["slope"] = EVAL.describe(dense_slopes)

    if a1_by_seed is None:
        paired: dict[str, Any] = {}
        verdicts: dict[str, Any] = {}
    else:
        def arm_log(seed: int, arm: str, depth: int) -> float:
            return float(a1_by_seed[seed]["arms"][arm]["depths"][str(depth)]["log10_fvu"])

        def arm_slope(seed: int, arm: str) -> float:
            return float(a1_by_seed[seed]["arms"][arm]["slope"])

        descriptive[ARM_PHASE1] = {}
        descriptive[ARM_SPECIALIST] = {}
        for depth in DEPTHS:
            descriptive[ARM_PHASE1][str(depth)] = EVAL.describe([arm_log(s, ARM_PHASE1, depth) for s in seeds])
            descriptive[ARM_SPECIALIST][str(depth)] = EVAL.describe([arm_log(s, ARM_SPECIALIST, depth) for s in seeds])
        descriptive[ARM_PHASE1]["slope"] = EVAL.describe([arm_slope(s, ARM_PHASE1) for s in seeds])
        descriptive[ARM_SPECIALIST]["slope"] = EVAL.describe([arm_slope(s, ARM_SPECIALIST) for s in seeds])

        specialist_minus_dense: dict[str, Any] = {}
        dense_minus_phase1: dict[str, Any] = {}
        for depth in DEPTHS:
            specialist_minus_dense[str(depth)] = EVAL.paired_stats(
                [arm_log(s, ARM_SPECIALIST, depth) - dense_log(s, depth) for s in seeds]
            )
            dense_minus_phase1[str(depth)] = EVAL.paired_stats(
                [dense_log(s, depth) - arm_log(s, ARM_PHASE1, depth) for s in seeds]
            )
        specialist_minus_dense["slope"] = EVAL.paired_stats(
            [arm_slope(s, ARM_SPECIALIST) - float(by_seed[s]["slope"]) for s in seeds]
        )
        dense_minus_phase1["slope"] = EVAL.paired_stats(
            [float(by_seed[s]["slope"]) - arm_slope(s, ARM_PHASE1) for s in seeds]
        )

        verdicts = {}
        for depth in VERDICT_DEPTHS:
            stats = specialist_minus_dense[str(depth)]
            p_lower = stats.get("p_one_sided")
            verdicts[str(depth)] = {
                "contrast": "specialist_chain - dense_chain, log10 FVU, paired across seeds",
                "mean": stats.get("mean"),
                "ci90": stats.get("ci90"),
                "p_one_sided_mean_lt_0": p_lower,
                "p_one_sided_mean_gt_0": None if p_lower is None else 1.0 - float(p_lower),
                "verdict": a2_verdict(stats),
            }
        paired = {
            "specialist_chain_minus_dense_chain": specialist_minus_dense,
            "dense_chain_minus_phase1_chain": dense_minus_phase1,
        }

    return {
        "amendment": "A2",
        "experiment_id": experiment_id,
        "git_sha": sha,
        "seeds": seeds,
        "generator": generator_spec(),
        "selected_epochs": {str(s): by_seed[s]["selected_epoch"] for s in seeds},
        "flags": {str(s): by_seed[s]["flag"] for s in seeds},
        "updates": {
            "dense_total_per_seed": {str(s): by_seed[s]["updates_total"] for s in seeds},
            "dense_expected_total": expected_update_counts()["dense_total"],
            "specialists_expected_total_6x": expected_update_counts()["specialists_total_6x"],
        },
        "descriptive": descriptive,
        "paired": paired,
        "verdict_depths": list(VERDICT_DEPTHS),
        "verdict": verdicts,
        "verdict_rule": (
            "PREREG A2: 'Specialization beyond capacity' if mean <= -0.1 and one-sided p < 0.05; "
            "'Capacity explains the A1 gain' if 90% paired t-interval within +-0.1; "
            "'Dense better' if mean >= +0.1 and one-sided p < 0.05 in that direction; otherwise 'Inconclusive'."
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Amendment A2 dense fine-tune control (resumable).")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT_DIR)
    p.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    p.add_argument("--e1-selection", type=Path, default=DEFAULT_E1_SELECTION)
    p.add_argument("--a1-summary", type=Path, default=DEFAULT_A1_SUMMARY)
    p.add_argument("--a1-dir", type=Path, default=DEFAULT_A1_DIR)
    p.add_argument("--op-weights", choices=("none", "a5"), default="none")
    p.add_argument("--no-a1", action="store_true", help="Skip A1 comparator loading and produce a dense-only summary.")
    p.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    seeds = list(args.seeds)
    if any(s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        parser.error("--seeds must be unique non-negative integers")
    try:
        device = resolve_device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    torch.set_num_threads(1)
    sha = EVAL.git_sha()
    if args.no_a1:
        a1_by_seed = None
    else:
        a1_by_seed = load_a1_per_seed(args.a1_dir, seeds)
        a1_summary = json.loads(Path(args.a1_summary).read_text(encoding="utf-8"))
        check_a1_summary(a1_summary, a1_by_seed)

    queue = AdmissionQueue(args.queue, max_jobs=1, threads_per_job=1)
    out = Path(args.out)
    op_weights = A5_OP_WEIGHTS if args.op_weights == "a5" else None
    experiment_id = A5_EXPERIMENT_ID if args.op_weights == "a5" else EXPERIMENT_ID
    results: list[dict[str, Any]] = []
    for seed in seeds:
        result = run_seed(
            seed,
            checkpoint_dir=Path(args.checkpoint_dir),
            out=out,
            parent_dir=Path(args.parent_dir),
            e1_selection=Path(args.e1_selection),
            device=device,
            queue=queue,
            sha=sha,
            op_weights=op_weights,
            experiment_id=experiment_id,
            tiny=args.tiny,
        )
        results.append(result)
        print(f"seed {seed}: selected ep{result['selected_epoch']} flag={result['flag']}", flush=True)

    summary = summarize(
        results,
        None if a1_by_seed is None else {s: a1_by_seed[s] for s in seeds},
        sha=sha,
        experiment_id=experiment_id,
    )
    EVAL._write_json(out / "summary.json", summary)
    print(f"wrote {out / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
