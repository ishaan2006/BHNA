#!/usr/bin/env python3
"""Amendment A10 plug-in of a new operation (L2-normalize, op id 7) into the existing parents.

Per seed S (0..9) and arm in {spec_plug, dense_naive, dense_replay5, dense_gated}:
  - rebuild the starting model from the already-verified artifacts (locators and digest checks come from
    scripts/05_incontext.py ``build_backend``): spec = A4 width-allocated specialists, dense = A2 Dense-FT
    (seeds 0-4) or A7 dense (seeds 5-9)
  - train only the new coordinates on op-7 data (replay arm: plus the fixed old-op buffer), audited bitwise
  - save the trainable state with provenance (never overwriting), evaluate on CPU
  - the untouched starting models are evaluated once per seed on old-op retention (``seed{S}_start.json``)

Artifacts (under --out and --checkpoint-dir; existing files are never overwritten):
  checkpoint-dir/seed{S}/{arm}.pt   trainable state with provenance
  out/seed{S}_{arm}.json            updates, op-7 R^2, old-op retention, old-only and mixed chains, provenance
  out/seed{S}_start.json            untouched spec and dense start models, old-op retention only
  out/summary.json                  per arm and depth describe, retention change versus start, paired mixed-chain
                                    contrasts at every depth, and primary verdicts at depths 2 and 8

Each seed/arm and each start evaluation runs as one admission-queue job (max_jobs=1, threads_per_job=1).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.admission import AdmissionQueue  # noqa: E402
from bhna.chain_eval import DEPTHS, make_chain_sets  # noqa: E402
from bhna.dense_control import a2_verdict  # noqa: E402
from bhna.io import save_checkpoint, sha256_file  # noqa: E402
from bhna.plugin import (  # noqa: E402
    ARM_SPECS,
    DEFAULT_EPOCHS,
    N_ATOMIC_EVAL,
    N_NEW_EVAL,
    MIXED_OPS,
    DensePlug,
    DenseStart,
    NewOpSpecialist,
    OldOpRouter,
    SpecPlug,
    eval_old_ops,
    eval_plug,
    relabel_verdict,
    train_plug,
)


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# Locators (seed-group artifact paths, verified back-end builders) and the 03b statistics.
AI = _load_script("incontext_05_a10", ROOT / "scripts" / "05_incontext.py")
EVAL = AI.EVAL

EXPERIMENT_ID = "bhna_v1_a10_plugin"
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(10))
ARMS: tuple[str, ...] = tuple(ARM_SPECS)
DEPTH_KEYS: tuple[str, ...] = tuple(str(d) for d in DEPTHS)
VERDICT_DEPTH_KEYS: tuple[str, ...] = ("2", "8")
CONTRASTS: dict[str, tuple[str, str]] = {
    "spec_plug_minus_dense_replay5": ("spec_plug", "dense_replay5"),
    "spec_plug_minus_dense_gated": ("spec_plug", "dense_gated"),
    "spec_plug_minus_dense_naive": ("spec_plug", "dense_naive"),
}
PRIMARY_CONTRASTS: tuple[str, ...] = ("spec_plug_minus_dense_replay5", "spec_plug_minus_dense_gated")
DEFAULT_OUT = ROOT / "results" / "a10_plugin"
DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "a10_plugin"
DEFAULT_QUEUE = ROOT / "campaign" / "queue"
TINY_CONFIG: dict[str, int] = {
    "epochs": 1,
    "n_train": 512,
    "n_replay": 64,
    "n_atomic_train": 256,
    "n_new_eval": 500,
    "n_atomic_eval": 500,
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_arm_model(arm: str, seed: int) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    """Return ``(model, provenance, parent)`` for an arm, built from the verified starting artifacts."""
    spec = ARM_SPECS[arm]
    if spec.family == "spec":
        backend, prov, parent = AI.build_backend("spec_ic", seed)
        old = {k: backend.specialists[str(k)] for k in range(6)}
        new = NewOpSpecialist(EVAL.build_substrate(parent), seed)
        return SpecPlug(old, new), prov, parent
    backend, prov, parent = AI.build_backend("dense_ic", seed)
    return DensePlug(backend.model, str(spec.mode), seed), prov, parent


def _write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


# ---------------------------------------------------------------------------
# Start models (untouched; old-op retention baseline)
# ---------------------------------------------------------------------------

def run_start(seed: int, *, out_dir: Path, queue_dir: Path, n_atomic_eval: int, tiny: bool) -> dict[str, Any]:
    out_path = out_dir / f"seed{seed}_start.json"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    queue = AdmissionQueue(queue_dir, max_jobs=1, threads_per_job=1)
    job_id = queue.acquire(owner="06_plugin", job_id=f"a10_start_s{seed}_{int(time.time())}")
    status, detail = "failed", "not finished"
    try:
        t0 = time.perf_counter()
        chains = make_chain_sets(seed)
        backend, spec_prov, _ = AI.build_backend("spec_ic", seed)
        spec_eval = eval_old_ops(
            OldOpRouter({k: backend.specialists[str(k)] for k in range(6)}), seed,
            n_atomic_eval=n_atomic_eval, chain_sets=chains,
        )
        dense_backend, dense_prov, _ = AI.build_backend("dense_ic", seed)
        dense_eval = eval_old_ops(
            DenseStart(dense_backend.model), seed, n_atomic_eval=n_atomic_eval, chain_sets=chains,
        )
        record: dict[str, Any] = {
            "experiment_id": EXPERIMENT_ID,
            "kind": "start",
            "seed": seed,
            "tiny": bool(tiny),
            "n_atomic_eval": int(n_atomic_eval),
            "spec": spec_eval,
            "dense": dense_eval,
            "provenance": {"spec": spec_prov, "dense": dense_prov},
            "git_sha": EVAL.git_sha(),
            "wall_time_s": float(time.perf_counter() - t0),
        }
        _write_new_json(out_path, record)
        status, detail = "succeeded", "start evaluated"
        print(
            f"[a10] seed={seed} start spec_old_mean_log10_fvu={spec_eval['atomic_mean_log10_fvu']:.6f} "
            f"dense_old_mean_log10_fvu={dense_eval['atomic_mean_log10_fvu']:.6f}",
            flush=True,
        )
        return record
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        queue.finish(job_id, status, detail)


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------

def run_arm(
    seed: int,
    arm: str,
    *,
    device: str,
    out_dir: Path,
    checkpoint_dir: Path,
    queue_dir: Path,
    epochs: int,
    train_config: Mapping[str, int] | None,
    n_new_eval: int,
    n_atomic_eval: int,
    tiny: bool,
) -> dict[str, Any]:
    spec = ARM_SPECS[arm]
    out_path = out_dir / f"seed{seed}_{arm}.json"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = checkpoint_dir / f"seed{seed}" / f"{arm}.pt"
    if ckpt_path.exists():
        raise FileExistsError(f"checkpoint exists without a record, refusing to overwrite: {ckpt_path}")

    queue = AdmissionQueue(queue_dir, max_jobs=1, threads_per_job=1)
    job_id = queue.acquire(owner="06_plugin", job_id=f"a10_{arm}_s{seed}_{int(time.time())}")
    status, detail = "failed", "not finished"
    try:
        t0 = time.perf_counter()
        model, prov, parent = build_arm_model(arm, seed)
        train_info = train_plug(
            model,
            seed,
            device,
            arm_index=spec.index,
            replay=spec.replay,
            epochs=epochs,
            log=lambda msg: print(f"[a10] seed={seed} arm={arm} {msg}", flush=True),
            _test_config=train_config,
        )
        model.cpu()
        masks = dict(model.trainable_masks())
        coords = sum(int(mask.sum().item()) for mask in masks.values())
        state = model.state_dict()
        payload: dict[str, Any] = {
            "trainable_state_dict": {name: state[name].detach().cpu().clone() for name in sorted(masks)},
            "trainable_names": sorted(masks),
            "trainable_coordinates": int(coords),
            "seed": seed,
            "arm": arm,
            "arm_index": spec.index,
            "replay": bool(spec.replay),
            "epochs": int(epochs),
            "updates": int(train_info["updates"]),
            "final_train_loss": float(train_info["final_train_loss"]),
            "mask_sha256": prov["mask_sha256"],
        }
        save_checkpoint(ckpt_path, payload, config=parent["config"], parent_checkpoint=parent["path"])

        ev = eval_plug(model, seed, n_new_eval=n_new_eval, n_atomic_eval=n_atomic_eval)
        record: dict[str, Any] = {
            "experiment_id": EXPERIMENT_ID,
            "kind": "arm",
            "arm": arm,
            "arm_index": spec.index,
            "family": spec.family,
            "replay": bool(spec.replay),
            "mode": spec.mode,
            "seed": seed,
            "tiny": bool(tiny),
            "device": device,
            "epochs": int(epochs),
            "updates": int(train_info["updates"]),
            "final_train_loss": float(train_info["final_train_loss"]),
            "trainable_coordinates": int(coords),
            "n_new_eval": int(n_new_eval),
            "n_atomic_eval": int(n_atomic_eval),
            "eval": ev,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": sha256_file(ckpt_path),
            "backend": prov,
            "git_sha": EVAL.git_sha(),
            "wall_time_s": float(time.perf_counter() - t0),
        }
        _write_new_json(out_path, record)
        status, detail = "succeeded", f"updates {train_info['updates']}"
        print(
            f"[a10] seed={seed} arm={arm} updates={train_info['updates']} "
            f"op7_r2={ev['op7']['r2']:.6f} old_mean_log10_fvu={ev['old']['atomic_mean_log10_fvu']:.6f} "
            f"mixed_log10_fvu@2={ev['mixed_chains']['depths']['2']['log10_fvu']:.6f} "
            f"mixed_log10_fvu@8={ev['mixed_chains']['depths']['8']['log10_fvu']:.6f}",
            flush=True,
        )
        return record
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        queue.finish(job_id, status, detail)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _mixed(rec: Mapping[str, Any], d: str) -> float:
    return float(rec["eval"]["mixed_chains"]["depths"][d]["log10_fvu"])


def build_summary(
    records: Mapping[str, Mapping[int, Mapping[str, Any]]],
    starts: Mapping[int, Mapping[str, Any]],
    *,
    git_sha: str,
    epochs: int,
    tiny: bool,
) -> dict[str, Any]:
    """Summary over the arm records (``records[arm][seed]``) and start records (``starts[seed]``)."""
    arms_summary: dict[str, Any] = {}
    for arm, by_seed in records.items():
        present = sorted(by_seed)
        if not present:
            continue
        recs = [by_seed[s] for s in present]
        arms_summary[arm] = {
            "seeds": present,
            "updates": int(recs[0]["updates"]),
            "trainable_coordinates": int(recs[0]["trainable_coordinates"]),
            "op7_r2": EVAL.describe([float(r["eval"]["op7"]["r2"]) for r in recs]),
            "op7_log10_fvu": EVAL.describe([float(r["eval"]["op7"]["log10_fvu"]) for r in recs]),
            "old_atomic_mean_log10_fvu": EVAL.describe([float(r["eval"]["old"]["atomic_mean_log10_fvu"]) for r in recs]),
            "old_atomic_log10_fvu": {
                op: EVAL.describe([float(r["eval"]["old"]["atomic"][op]["log10_fvu"]) for r in recs])
                for op in (str(k) for k in range(6))
            },
            "old_chains": {
                d: {
                    "log10_fvu": EVAL.describe([float(r["eval"]["old"]["chains"]["depths"][d]["log10_fvu"]) for r in recs]),
                    "r2": EVAL.describe([float(r["eval"]["old"]["chains"]["depths"][d]["r2"]) for r in recs]),
                }
                for d in DEPTH_KEYS
            },
            "old_chains_slope": EVAL.describe([float(r["eval"]["old"]["chains"]["slope"]) for r in recs]),
            "mixed_chains": {
                d: {
                    "log10_fvu": EVAL.describe([_mixed(r, d) for r in recs]),
                    "r2": EVAL.describe([float(r["eval"]["mixed_chains"]["depths"][d]["r2"]) for r in recs]),
                }
                for d in DEPTH_KEYS
            },
            "mixed_chains_slope": EVAL.describe([float(r["eval"]["mixed_chains"]["slope"]) for r in recs]),
        }

    start_summary: dict[str, Any] = {}
    for family in ("spec", "dense"):
        seeds = sorted(starts)
        if not seeds:
            continue
        start_summary[family] = {
            "seeds": seeds,
            "old_atomic_mean_log10_fvu": EVAL.describe([float(starts[s][family]["atomic_mean_log10_fvu"]) for s in seeds]),
            "old_chains_log10_fvu": {
                d: EVAL.describe([float(starts[s][family]["chains"]["depths"][d]["log10_fvu"]) for s in seeds])
                for d in DEPTH_KEYS
            },
        }

    retention: dict[str, Any] = {}
    for arm, by_seed in records.items():
        family = ARM_SPECS[arm].family
        seeds = [s for s in sorted(by_seed) if s in starts]
        if not seeds:
            continue
        base = [starts[s][family] for s in seeds]
        arm_recs = [by_seed[s] for s in seeds]
        retention[arm] = {
            "start_family": family,
            "seeds": seeds,
            "old_atomic_mean_log10_fvu": EVAL.describe([
                float(r["eval"]["old"]["atomic_mean_log10_fvu"]) - float(b["atomic_mean_log10_fvu"])
                for r, b in zip(arm_recs, base)
            ]),
            "old_chains_log10_fvu": {
                d: EVAL.describe([
                    float(r["eval"]["old"]["chains"]["depths"][d]["log10_fvu"])
                    - float(b["chains"]["depths"][d]["log10_fvu"])
                    for r, b in zip(arm_recs, base)
                ])
                for d in DEPTH_KEYS
            },
        }

    contrasts: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    for name, (lhs, rhs) in CONTRASTS.items():
        if lhs not in records or rhs not in records:
            continue
        both = sorted(set(records[lhs]) & set(records[rhs]))
        entry: dict[str, Any] = {"seeds": both}
        for d in DEPTH_KEYS:
            entry[d] = EVAL.paired_stats([_mixed(records[lhs][s], d) - _mixed(records[rhs][s], d) for s in both])
        contrasts[name] = entry
        if name not in PRIMARY_CONTRASTS:
            continue
        verdicts[name] = {}
        for d in VERDICT_DEPTH_KEYS:
            if len(both) < 2:
                verdicts[name][d] = {"raw_verdict": None, "verdict": None, "reason": "needs n >= 2 paired seeds"}
                continue
            raw = a2_verdict(entry[d])
            verdicts[name][d] = {"raw_verdict": raw, "verdict": relabel_verdict(raw)}

    all_seeds = sorted({s for by_seed in records.values() for s in by_seed} | set(starts))
    return {
        "experiment_id": EXPERIMENT_ID,
        "amendment": "A10",
        "git_sha": git_sha,
        "tiny": bool(tiny),
        "epochs": int(epochs),
        "seeds": all_seeds,
        "mixed_ops": list(MIXED_OPS),
        "mixed_depths": list(DEPTHS),
        "arms": arms_summary,
        "start": start_summary,
        "retention_change_vs_start": retention,
        "contrasts_mixed_log10_fvu": contrasts,
        "primary_verdict": verdicts,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Amendment A10: plug a new op (L2-normalize) into the parents")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    p.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    torch.set_num_threads(1)
    parser = build_parser()
    args = parser.parse_args(argv)
    seeds = list(args.seeds)
    if any(s < 0 or s > 9 for s in seeds) or len(set(seeds)) != len(seeds):
        parser.error("--seeds must be unique integers in 0..9")
    arms = list(dict.fromkeys(args.arms))
    try:
        device = AI.resolve_device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))

    tiny = bool(args.tiny)
    if tiny:
        epochs = TINY_CONFIG["epochs"]
        train_config: dict[str, int] | None = {k: TINY_CONFIG[k] for k in ("n_train", "n_replay", "n_atomic_train")}
        n_new_eval, n_atomic_eval = TINY_CONFIG["n_new_eval"], TINY_CONFIG["n_atomic_eval"]
    else:
        epochs, train_config = DEFAULT_EPOCHS, None
        n_new_eval, n_atomic_eval = N_NEW_EVAL, N_ATOMIC_EVAL

    out_dir = Path(args.out)
    checkpoint_dir = Path(args.checkpoint_dir)
    queue_dir = Path(args.queue)

    records: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in arms}
    starts: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        starts[seed] = run_start(seed, out_dir=out_dir, queue_dir=queue_dir, n_atomic_eval=n_atomic_eval, tiny=tiny)
        for arm in arms:
            records[arm][seed] = run_arm(
                seed,
                arm,
                device=device,
                out_dir=out_dir,
                checkpoint_dir=checkpoint_dir,
                queue_dir=queue_dir,
                epochs=epochs,
                train_config=train_config,
                n_new_eval=n_new_eval,
                n_atomic_eval=n_atomic_eval,
                tiny=tiny,
            )

    summary = build_summary(records, starts, git_sha=EVAL.git_sha(), epochs=epochs, tiny=tiny)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
