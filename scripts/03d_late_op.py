#!/usr/bin/env python3
"""Amendment A3 late-op addition: forgetting test with replay, EWC and gated baselines.

Per seed S (0..4), from the pinned Phase 1 parent with the E1 masks (PREREG Amendment A3):
  stage 1   dense_A: units 160:360 trained jointly on ops 0-4, active 0:360 (shuffle 86_000).
            Evaluated on the ops 0-4 atomic streams only.
  stage 2   from a fresh copy of dense_A, op 5 is added. Arms in ARM_ORDER (shuffle 87_000 +
            100 * arm_index): naive_all, naive_new, replay1, replay5, ewc, gated.
  spec      the E2-selected specialists (existing checkpoints, sha256-verified, never retrained).
  dense_joint  the A2 selected dense checkpoint (existing, sha256-verified, never retrained).

Every arm is evaluated with ``bhna.late_op.evaluate``: per-op atomic R^2 on the six E2 eval
streams and A1 chain scores (all depths). Paired contrasts are spec minus each other arm,
computed with ``paired_stats`` from scripts/03b_eval_chains.py; the primary verdict is spec minus
replay5 at depths 2 and 8 via ``a3_verdict``.

Artifacts:
  checkpoint-dir/seed{S}/{dense_A,arm}.pt   written once (never overwritten)
  out/seed{S}_{arm}.json                    per-arm record (metrics, update counts, checkpoint sha256)
  out/seed{S}.json                          all arms for seed S, EWC lambda sweep, cross-checks
  out/summary.json                          means/SD, paired contrasts, forgetting, verdicts, counts

Resumable: an arm whose checkpoint and record both exist is skipped. A checkpoint without a
record is evaluated (not retrained) and its record written.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.admission import AdmissionQueue  # noqa: E402
from bhna.chain_eval import DEPTHS, generator_spec  # noqa: E402
from bhna.data import NUM_ACTIVE_OPS  # noqa: E402
from bhna.dense_control import DenseControl  # noqa: E402
from bhna.freeze import capture_parent_state  # noqa: E402
from bhna.io import load_checkpoint, save_checkpoint, sha256_file  # noqa: E402
from bhna.late_op import (  # noqa: E402
    ARM_GATED,
    ARM_ORDER,
    ARM_TRAINABLE,
    BATCH_SIZE,
    EPOCHS,
    EWC_LAMBDAS,
    NEW_END,
    NUM_OLD_OPS,
    OLD_END,
    OLD_START,
    LateOpDense,
    a3_verdict,
    arm_shuffle_offset,
    evaluate,
    evaluate_atomic,
    evaluate_specialists,
    fisher_diag,
    fisher_rows,
    select_ewc_lambda,
    stage1_training_data,
    stage2_training_data,
    train_stage,
    val_mean_r2,
)

EXPERIMENT_ID = "bhna_v1_a3_late_op"
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "a3_late_op"
DEFAULT_OUT = ROOT / "results" / "a3_late_op"
DEFAULT_PARENT_DIR = ROOT / "checkpoints"
DEFAULT_QUEUE = ROOT / "campaign" / "queue"
DEFAULT_E1_SELECTION = ROOT / "results" / "e1_final" / "selection.json"
DEFAULT_E2_SELECTION = ROOT / "results" / "e2" / "selection.json"
DEFAULT_A2_DIR = ROOT / "results" / "a2_dense"
DEFAULT_A1_DIR = ROOT / "results" / "a1_chain"

STAGE1_ARM = "dense_A"
SPEC_ARM = "spec"
DENSE_JOINT_ARM = "dense_joint"
VERDICT_DEPTHS: tuple[int, ...] = (2, 8)
VERDICT_PRIMARY_ARM = "replay5"
CROSSCHECK_TOL = 1e-6
A1_SPEC_ARM = "specialist_chain"
N_TRAIN_PER_OP = 60_000
REPLAY_STREAM_ROWS = {"replay1": 600 * NUM_OLD_OPS, "replay5": 3000 * NUM_OLD_OPS}

PAIRED_ARMS: tuple[str, ...] = (DENSE_JOINT_ARM,) + ARM_ORDER
FORGETTING_ARMS: tuple[str, ...] = (SPEC_ARM, DENSE_JOINT_ARM) + ARM_ORDER
DISCLOSURE = (
    "A3 designed after the exploratory pilot in scripts/pilots/pilot_plugin.py "
    "(results/pilot_plugin); see campaign/PREREG.md Amendment A3."
)


# ---------------------------------------------------------------------------
# Devices, provenance and expected counts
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


def _steps(n_rows: int) -> int:
    return math.ceil(int(n_rows) / BATCH_SIZE)


def expected_update_counts() -> dict[str, int]:
    """Optimizer updates per arm implied by PREREG A3 (40 epochs, batch 256)."""
    per_epoch_op5 = _steps(N_TRAIN_PER_OP)
    return {
        "stage1_total": EPOCHS * _steps(NUM_OLD_OPS * N_TRAIN_PER_OP),
        "stage2_op5_total": EPOCHS * per_epoch_op5,
        "replay1_total": EPOCHS * _steps(N_TRAIN_PER_OP + REPLAY_STREAM_ROWS["replay1"]),
        "replay5_total": EPOCHS * _steps(N_TRAIN_PER_OP + REPLAY_STREAM_ROWS["replay5"]),
        "ewc_sweep_total": len(EWC_LAMBDAS) * EPOCHS * per_epoch_op5,
        "specialists_total_6x": NUM_ACTIVE_OPS * EPOCHS * per_epoch_op5,
    }


# ---------------------------------------------------------------------------
# Paths, checkpoints and records
# ---------------------------------------------------------------------------

def _load_eval_module():
    """Import scripts/03b_eval_chains.py for paired_stats, describe and shared loaders."""
    path = ROOT / "scripts" / "03b_eval_chains.py"
    spec = importlib.util.spec_from_file_location("eval_chains_03b", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval_module()


def seed_checkpoint_dir(checkpoint_dir: Path, seed: int) -> Path:
    return Path(checkpoint_dir) / f"seed{seed}"


def checkpoint_path(checkpoint_dir: Path, seed: int, arm: str) -> Path:
    return seed_checkpoint_dir(checkpoint_dir, seed) / f"{arm}.pt"


def record_path(out: Path, seed: int, arm: str) -> Path:
    return Path(out) / f"seed{seed}_{arm}.json"


def seed_result_path(out: Path, seed: int) -> Path:
    return Path(out) / f"seed{seed}.json"


def _normalize(obj: Any) -> Any:
    """Round-trip through JSON so integer keys become strings, as they are on disk."""
    return json.loads(json.dumps(obj, allow_nan=False))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cpu_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _file_info(path: Path) -> dict[str, str]:
    return {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}


def _tee(log: Callable[[str], None], log_file: Path) -> Callable[[str], None]:
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        log(msg)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    return emit


@dataclass
class SeedContext:
    seed: int
    masks: Mapping[str, torch.Tensor]
    mask_sha: str
    parent: Mapping[str, Any]
    checkpoint_dir: Path
    out: Path
    device: str
    sha: str
    e1_selection: Path
    e2_selection: Path
    a2_dir: Path
    a1_dir: Path
    emit: Callable[[str], None]


def _build_late(ctx: SeedContext) -> LateOpDense:
    return LateOpDense(EVAL.build_substrate(ctx.parent), ctx.masks, ctx.seed)


def _load_verified(ctx: SeedContext, path: Path, arm: str) -> dict[str, Any]:
    data = load_checkpoint(path, config=ctx.parent["config"], parent_checkpoint=ctx.parent["path"])
    expected = {"seed": ctx.seed, "arm": arm, "mask_sha256": ctx.mask_sha}
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"checkpoint {path} has {key}={data.get(key)!r}, expected {value!r}")
    if not isinstance(data.get("train"), dict):
        raise ValueError(f"checkpoint {path} has no training metadata")
    return data


def _save_arm_checkpoint(ctx: SeedContext, path: Path, arm: str, state: Mapping[str, torch.Tensor],
                         train: Mapping[str, Any]) -> None:
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "model_state_dict": dict(state),
        "seed": ctx.seed,
        "arm": arm,
        "mask_sha256": ctx.mask_sha,
        "train": _normalize(dict(train)),
    }
    save_checkpoint(path, payload, config=ctx.parent["config"], parent_checkpoint=ctx.parent["path"])


def _arm_record(ctx: SeedContext, *, arm: str, train: Mapping[str, Any], evaluation: Mapping[str, Any],
                checkpoints: list[Mapping[str, str]], arm_index: int | None) -> dict[str, Any]:
    record = {
        "experiment_id": EXPERIMENT_ID,
        "amendment": "A3",
        "seed": ctx.seed,
        "arm": arm,
        "arm_index": arm_index,
        "git_sha": ctx.sha,
        "device": ctx.device,
        "mask_sha256": ctx.mask_sha,
        "parent": {"checkpoint": ctx.parent["path"].name, "sha256": ctx.parent["sha256"]},
        "train": train,
        "atomic": evaluation["atomic"],
        "old_mean_log10_fvu": evaluation["old_mean_log10_fvu"],
        "chains": evaluation.get("chains"),
        "checkpoints": list(checkpoints),
    }
    return _normalize(record)


def _write_record(ctx: SeedContext, arm: str, record: Mapping[str, Any]) -> dict[str, Any]:
    path = record_path(ctx.out, ctx.seed, arm)
    EVAL._write_json(path, dict(record))
    ctx.emit(f"seed{ctx.seed}: wrote {arm} record -> {path}")
    return _normalize(dict(record))


# ---------------------------------------------------------------------------
# Stage 1 and stage 2 arms
# ---------------------------------------------------------------------------

def _train_stage1(ctx: SeedContext) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    model = _build_late(ctx)
    model.configure(trainable=(OLD_START, OLD_END), active_end=OLD_END, gated=False)
    x, y = stage1_training_data(ctx.seed)
    info = train_stage(model, x, y, ctx.seed, 86_000, ctx.device, log=ctx.emit)
    train = {
        "updates": info["updates"],
        "final_train_loss": info["final_train_loss"],
        "shuffle_offset": 86_000,
        "trainable": [OLD_START, OLD_END],
        "active_end": OLD_END,
        "gated": False,
        "rows": {"ops": list(range(NUM_OLD_OPS)), "n": int(x.shape[0])},
    }
    return _cpu_state(model), train


def stage1(ctx: SeedContext) -> dict[str, torch.Tensor]:
    """Train or reload dense_A, evaluate on ops 0-4, and return its state dict (CPU)."""
    ckpt = checkpoint_path(ctx.checkpoint_dir, ctx.seed, STAGE1_ARM)
    rec_file = record_path(ctx.out, ctx.seed, STAGE1_ARM)
    if ckpt.is_file():
        ctx.emit(f"seed{ctx.seed}: dense_A checkpoint present; skipping training")
    else:
        if rec_file.is_file():
            raise RuntimeError(f"seed{ctx.seed}: dense_A record exists without its checkpoint {ckpt}")
        state, train = _train_stage1(ctx)
        _save_arm_checkpoint(ctx, ckpt, STAGE1_ARM, state, train)
    data = _load_verified(ctx, ckpt, STAGE1_ARM)
    state = data["model_state_dict"]
    if rec_file.is_file():
        return state
    model = _build_late(ctx)
    model.load_state_dict(state, strict=True)
    model.configure(trainable=(OLD_START, OLD_END), active_end=OLD_END, gated=False)
    evaluation = _normalize(evaluate_atomic(model, ctx.seed, range(NUM_OLD_OPS)))
    record = _arm_record(ctx, arm=STAGE1_ARM, train=data["train"], evaluation=evaluation,
                         checkpoints=[_file_info(ckpt)], arm_index=None)
    _write_record(ctx, STAGE1_ARM, record)
    return state


def _train_fixed_arm(ctx: SeedContext, arm: str, dense_a: Mapping[str, torch.Tensor]) -> tuple[dict, dict]:
    model = _build_late(ctx)
    model.load_state_dict(dense_a, strict=True)
    lo, hi = ARM_TRAINABLE[arm]
    model.configure(trainable=(lo, hi), active_end=NEW_END, gated=ARM_GATED[arm])
    x, y, rows = stage2_training_data(arm, ctx.seed)
    info = train_stage(model, x, y, ctx.seed, arm_shuffle_offset(arm), ctx.device, log=ctx.emit)
    train = {
        "updates": info["updates"],
        "final_train_loss": info["final_train_loss"],
        "shuffle_offset": arm_shuffle_offset(arm),
        "trainable": [lo, hi],
        "active_end": NEW_END,
        "gated": ARM_GATED[arm],
        "rows": rows,
    }
    return _cpu_state(model), train


def _train_ewc(ctx: SeedContext, dense_a: Mapping[str, torch.Tensor]) -> tuple[dict, dict]:
    # Fisher at dense_A: stage-1 routing (active 0:360, trainable 160:360).
    fmodel = _build_late(ctx)
    fmodel.load_state_dict(dense_a, strict=True)
    fmodel.configure(trainable=(OLD_START, OLD_END), active_end=OLD_END, gated=False)
    fx, fy = fisher_rows(ctx.seed)
    fisher = fisher_diag(fmodel, fx, fy, batch=1)
    ctx.emit(f"seed{ctx.seed}: fisher computed on {int(fx.shape[0])} rows")

    x, y, rows = stage2_training_data("ewc", ctx.seed)
    offset = arm_shuffle_offset("ewc")
    sweep: dict[float, dict[str, Any]] = {}
    states: dict[float, dict[str, torch.Tensor]] = {}
    for lam in EWC_LAMBDAS:
        model = _build_late(ctx)
        model.load_state_dict(dense_a, strict=True)
        model.configure(trainable=(OLD_START, NEW_END), active_end=NEW_END, gated=False)
        anchor = capture_parent_state(model)
        info = train_stage(model, x, y, ctx.seed, offset, ctx.device, ewc=(lam, fisher, anchor), log=ctx.emit)
        sweep[lam] = {
            "val_mean_r2": float(val_mean_r2(model, ctx.seed)),
            "updates": info["updates"],
            "final_train_loss": info["final_train_loss"],
        }
        states[lam] = _cpu_state(model)
        ctx.emit(f"seed{ctx.seed}: ewc lambda={lam:g} val_mean_r2={sweep[lam]['val_mean_r2']:.6f}")
    selected = select_ewc_lambda({lam: sweep[lam]["val_mean_r2"] for lam in sweep})
    train = {
        "updates": sweep[selected]["updates"],
        "final_train_loss": sweep[selected]["final_train_loss"],
        "shuffle_offset": offset,
        "trainable": [OLD_START, NEW_END],
        "active_end": NEW_END,
        "gated": False,
        "rows": rows,
        "lambda": {
            "selected": selected,
            "rule": "best mean validation atomic R^2 over six ops; ties go to the smaller lambda",
            "sweep": {f"{lam:g}": sweep[lam] for lam in EWC_LAMBDAS},
            "sweep_updates_total": int(sum(sweep[lam]["updates"] for lam in EWC_LAMBDAS)),
        },
    }
    return states[selected], train


def stage2_arm(ctx: SeedContext, arm: str, dense_a: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    ckpt = checkpoint_path(ctx.checkpoint_dir, ctx.seed, arm)
    rec_file = record_path(ctx.out, ctx.seed, arm)
    if ckpt.is_file() and rec_file.is_file():
        ctx.emit(f"seed{ctx.seed}: {arm} checkpoint and record present; skipping")
        return _read_json(rec_file)
    if rec_file.is_file():
        raise RuntimeError(f"seed{ctx.seed}: {arm} record exists without its checkpoint {ckpt}")
    if not ckpt.is_file():
        state, train = _train_ewc(ctx, dense_a) if arm == "ewc" else _train_fixed_arm(ctx, arm, dense_a)
        _save_arm_checkpoint(ctx, ckpt, arm, state, train)
    data = _load_verified(ctx, ckpt, arm)
    model = _build_late(ctx)
    model.load_state_dict(data["model_state_dict"], strict=True)
    lo, hi = ARM_TRAINABLE[arm]
    model.configure(trainable=(lo, hi), active_end=NEW_END, gated=ARM_GATED[arm])
    evaluation = _normalize(evaluate(model, ctx.seed))
    record = _arm_record(ctx, arm=arm, train=data["train"], evaluation=evaluation,
                         checkpoints=[_file_info(ckpt)], arm_index=ARM_ORDER.index(arm))
    return _write_record(ctx, arm, record)


# ---------------------------------------------------------------------------
# Existing specialist and dense checkpoints (evaluated, never retrained)
# ---------------------------------------------------------------------------

def _crosscheck_chains(evaluated: Mapping[str, Any], reference: Mapping[str, Mapping[str, Any]],
                       label: str) -> dict[str, float]:
    diffs: dict[str, float] = {}
    for depth in DEPTHS:
        key = str(depth)
        got = float(evaluated["chains"][key]["log10_fvu"])
        ref = float(reference[key]["log10_fvu"])
        diffs[key] = abs(got - ref)
        if diffs[key] > CROSSCHECK_TOL:
            raise RuntimeError(f"{label} depth {depth}: log10 FVU {got} differs from reference {ref}")
    return diffs


def spec_arm(ctx: SeedContext) -> dict[str, Any]:
    rec_file = record_path(ctx.out, ctx.seed, SPEC_ARM)
    if rec_file.is_file():
        return _read_json(rec_file)
    entry, reason = EVAL.e2_seed_entry(ctx.e2_selection, ctx.seed)
    if entry is None:
        raise RuntimeError(f"seed{ctx.seed}: E2 specialists unavailable ({reason})")
    specs = EVAL.load_seed_specialists(
        seed=ctx.seed, parent=ctx.parent, e1_selection=ctx.e1_selection,
        seed_entry=entry, e2_base=Path(ctx.e2_selection).parent,
    )
    evaluation = _normalize(evaluate_specialists(specs, ctx.seed))
    a1 = _read_json(Path(ctx.a1_dir) / f"seed{ctx.seed}.json")
    crosscheck = _crosscheck_chains(evaluation, a1["arms"][A1_SPEC_ARM]["depths"], "spec vs A1 specialist_chain")
    checkpoints = []
    for sp in sorted(entry["specialists"], key=lambda s: int(s["op"])):
        cp = EVAL._resolve_relative(str(sp["checkpoint_path"]), Path(ctx.e2_selection).parent)
        checkpoints.append({"op": int(sp["op"]), "path": str(cp), "sha256": str(sp["checkpoint_sha256"])})
    train = {
        "updates": NUM_ACTIVE_OPS * int(entry["epoch"]) * _steps(N_TRAIN_PER_OP),
        "source": "E2 selected specialists (six per-op checkpoints, sha256 verified)",
        "selected_epoch": int(entry["epoch"]),
        "trainable_units": "160:400 (six private slices of 40 units)",
    }
    record = _arm_record(ctx, arm=SPEC_ARM, train=train, evaluation=evaluation,
                         checkpoints=checkpoints, arm_index=None)
    record["crosscheck_a1_specialist_chain_abs_diff"] = crosscheck
    return _write_record(ctx, SPEC_ARM, record)


def dense_joint_arm(ctx: SeedContext) -> dict[str, Any]:
    rec_file = record_path(ctx.out, ctx.seed, DENSE_JOINT_ARM)
    if rec_file.is_file():
        return _read_json(rec_file)
    a2 = _read_json(Path(ctx.a2_dir) / f"seed{ctx.seed}.json")
    cp = Path(a2["checkpoint"]["path"])
    actual = sha256_file(cp)
    if actual != str(a2["checkpoint"]["sha256"]):
        raise ValueError(f"seed{ctx.seed}: A2 dense checkpoint sha256 mismatch ({cp})")
    data = load_checkpoint(cp, config=ctx.parent["config"], parent_checkpoint=ctx.parent["path"])
    expected = {"seed": ctx.seed, "epoch": int(a2["selected_epoch"]), "mask_sha256": ctx.mask_sha}
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"A2 checkpoint {cp} has {key}={data.get(key)!r}, expected {value!r}")
    model = DenseControl(EVAL.build_substrate(ctx.parent), ctx.masks, ctx.seed)
    model.load_state_dict(data["model_state_dict"], strict=True)
    evaluation = _normalize(evaluate(model, ctx.seed))
    crosscheck = _crosscheck_chains(evaluation, a2["depths"], "dense_joint vs A2 record")
    train = {
        "updates": int(a2["updates_at_selected"]),
        "source": "A2 selected dense checkpoint (sha256 verified)",
        "selected_epoch": int(a2["selected_epoch"]),
        "trainable_units": "160:400",
    }
    record = _arm_record(ctx, arm=DENSE_JOINT_ARM, train=train, evaluation=evaluation,
                         checkpoints=[{"path": str(cp.resolve()), "sha256": actual}], arm_index=None)
    record["crosscheck_a2_chain_abs_diff"] = crosscheck
    return _write_record(ctx, DENSE_JOINT_ARM, record)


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
    e2_selection: Path,
    a2_dir: Path,
    a1_dir: Path,
    device: str,
    queue: AdmissionQueue,
    sha: str,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    masks, mask_sha = EVAL.load_e1_mask(e1_selection, seed)
    parent = EVAL.load_parent(parent_dir, seed)
    job_id = queue.acquire(owner="03d_late_op", job_id=f"a3_s{seed}_{int(time.time())}")
    emit = _tee(log, queue.log_path(job_id))
    status, detail = "failed", "not finished"
    try:
        ctx = SeedContext(
            seed=seed, masks=masks, mask_sha=mask_sha, parent=parent,
            checkpoint_dir=Path(checkpoint_dir), out=Path(out), device=device, sha=sha,
            e1_selection=Path(e1_selection), e2_selection=Path(e2_selection),
            a2_dir=Path(a2_dir), a1_dir=Path(a1_dir), emit=emit,
        )
        Path(out).mkdir(parents=True, exist_ok=True)
        dense_a = stage1(ctx)
        for arm in ARM_ORDER:
            stage2_arm(ctx, arm, dense_a)
        spec_arm(ctx)
        dense_joint_arm(ctx)

        arms: dict[str, Any] = {}
        for arm in (SPEC_ARM, DENSE_JOINT_ARM, STAGE1_ARM) + ARM_ORDER:
            rec = _read_json(record_path(ctx.out, seed, arm))
            arms[arm] = {
                "atomic": rec["atomic"],
                "old_mean_log10_fvu": rec["old_mean_log10_fvu"],
                "chains": rec["chains"],
                "updates": rec["train"]["updates"],
                "final_train_loss": rec["train"].get("final_train_loss"),
                "checkpoints": rec["checkpoints"],
                "lambda": rec["train"].get("lambda"),
            }
        result = {
            "experiment_id": EXPERIMENT_ID,
            "amendment": "A3",
            "seed": seed,
            "git_sha": sha,
            "device": device,
            "mask_sha256": mask_sha,
            "parent": {"checkpoint": parent["path"].name, "sha256": parent["sha256"]},
            "generator": generator_spec(),
            "arms": arms,
            "lambda": arms["ewc"]["lambda"],
            "crosschecks": {
                "spec_vs_a1": _read_json(record_path(ctx.out, seed, SPEC_ARM)).get("crosscheck_a1_specialist_chain_abs_diff"),
                "dense_joint_vs_a2": _read_json(record_path(ctx.out, seed, DENSE_JOINT_ARM)).get("crosscheck_a2_chain_abs_diff"),
            },
        }
        EVAL._write_json(seed_result_path(ctx.out, seed), result)
        emit(f"seed{seed}: wrote {seed_result_path(ctx.out, seed)}")
        status, detail = "succeeded", "all arms written"
        return result
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        queue.finish(job_id, status, detail)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _log10(seed_result: Mapping[str, Any], arm: str, depth: int) -> float:
    return float(seed_result["arms"][arm]["chains"][str(depth)]["log10_fvu"])


def _old(seed_result: Mapping[str, Any], arm: str) -> float:
    return float(seed_result["arms"][arm]["old_mean_log10_fvu"])


def summarize(seed_results: list[Mapping[str, Any]], *, sha: str) -> dict[str, Any]:
    seeds = sorted(int(r["seed"]) for r in seed_results)
    by_seed = {int(r["seed"]): r for r in seed_results}
    expected = expected_update_counts()
    all_arms = (SPEC_ARM, DENSE_JOINT_ARM, STAGE1_ARM) + ARM_ORDER

    descriptive: dict[str, Any] = {}
    for arm in all_arms:
        chain_ok = all(by_seed[s]["arms"][arm]["chains"] is not None for s in seeds)
        atomic_ops = sorted(by_seed[seeds[0]]["arms"][arm]["atomic"], key=int)
        descriptive[arm] = {
            "chains": {str(d): EVAL.describe([_log10(by_seed[s], arm, d) for s in seeds]) for d in DEPTHS}
            if chain_ok else None,
            "old_mean_log10_fvu": EVAL.describe([_old(by_seed[s], arm) for s in seeds]),
            "atomic_r2": {
                op: EVAL.describe([float(by_seed[s]["arms"][arm]["atomic"][op]) for s in seeds]) for op in atomic_ops
            },
            "updates": EVAL.describe([float(by_seed[s]["arms"][arm]["updates"]) for s in seeds]),
        }

    paired: dict[str, Any] = {}
    for arm in PAIRED_ARMS:
        paired[arm] = {
            "chains": {
                str(d): EVAL.paired_stats([_log10(by_seed[s], SPEC_ARM, d) - _log10(by_seed[s], arm, d) for s in seeds])
                for d in DEPTHS
            },
            "old_mean_log10_fvu": EVAL.paired_stats([_old(by_seed[s], SPEC_ARM) - _old(by_seed[s], arm) for s in seeds]),
        }
    paired[STAGE1_ARM] = {
        "old_mean_log10_fvu": EVAL.paired_stats([_old(by_seed[s], SPEC_ARM) - _old(by_seed[s], STAGE1_ARM) for s in seeds]),
    }

    forgetting = {
        arm: EVAL.describe([_old(by_seed[s], arm) - _old(by_seed[s], STAGE1_ARM) for s in seeds])
        for arm in FORGETTING_ARMS
    }

    verdict: dict[str, Any] = {}
    for depth in VERDICT_DEPTHS:
        stats = EVAL.paired_stats([
            _log10(by_seed[s], SPEC_ARM, depth) - _log10(by_seed[s], VERDICT_PRIMARY_ARM, depth) for s in seeds
        ])
        p_lower = stats.get("p_one_sided")
        verdict[str(depth)] = {
            "contrast": "spec - replay5, chain log10 FVU, paired across seeds (negative favors specialists)",
            "mean": stats.get("mean"),
            "ci90": stats.get("ci90"),
            "p_one_sided_mean_lt_0": p_lower,
            "p_one_sided_mean_gt_0": None if p_lower is None else 1.0 - float(p_lower),
            "verdict": a3_verdict(stats),
        }

    return {
        "amendment": "A3",
        "experiment_id": EXPERIMENT_ID,
        "git_sha": sha,
        "seeds": seeds,
        "generator": generator_spec(),
        "disclosure": DISCLOSURE,
        "arm_order": list(ARM_ORDER),
        "descriptive": descriptive,
        "paired": paired,
        "forgetting": forgetting,
        "forgetting_rule": "old_mean_log10_fvu(arm) - old_mean_log10_fvu(dense_A), per seed (positive = more forgetting)",
        "verdict_depths": list(VERDICT_DEPTHS),
        "verdict": verdict,
        "verdict_rule": (
            "PREREG A3 (A2 rules renamed): 'Specialists better' if mean <= -0.1 and one-sided p < 0.05; "
            "'Equivalent' if the 90% paired t-interval lies within +-0.1; 'Replay better' if mean >= +0.1 "
            "and one-sided p < 0.05 in that direction; otherwise 'Inconclusive'."
        ),
        "lambda": {str(s): by_seed[s]["lambda"] for s in seeds},
        "updates": {
            "per_seed": {arm: {str(s): by_seed[s]["arms"][arm]["updates"] for s in seeds} for arm in all_arms},
            "expected": expected,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Amendment A3 late-op addition (resumable).")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT_DIR)
    p.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    p.add_argument("--e1-selection", type=Path, default=DEFAULT_E1_SELECTION)
    p.add_argument("--e2-selection", type=Path, default=DEFAULT_E2_SELECTION)
    p.add_argument("--a2-dir", type=Path, default=DEFAULT_A2_DIR)
    p.add_argument("--a1-dir", type=Path, default=DEFAULT_A1_DIR)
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
    queue = AdmissionQueue(args.queue, max_jobs=1, threads_per_job=1)
    results: list[dict[str, Any]] = []
    for seed in seeds:
        result = run_seed(
            seed,
            checkpoint_dir=Path(args.checkpoint_dir),
            out=Path(args.out),
            parent_dir=Path(args.parent_dir),
            e1_selection=Path(args.e1_selection),
            e2_selection=Path(args.e2_selection),
            a2_dir=Path(args.a2_dir),
            a1_dir=Path(args.a1_dir),
            device=device,
            queue=queue,
            sha=sha,
        )
        results.append(result)
        print(f"seed {seed}: arms {sorted(result['arms'])}", flush=True)

    summary = summarize(results, sha=sha)
    EVAL._write_json(Path(args.out) / "summary.json", summary)
    print(f"wrote {Path(args.out) / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
