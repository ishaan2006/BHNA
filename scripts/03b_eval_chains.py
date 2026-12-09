#!/usr/bin/env python3
"""Amendment A1 chain evaluation: phase1_direct, phase1_chain and specialist_chain.

No training. For each seed the script evaluates the Phase 1 parent and, when the
E2 selection marks the seed as selected, the E2 specialists, on identical chain
sets from ``bhna.chain_eval.make_chain_sets``.

Outputs (under --out):
  seed{S}.json   per arm, per depth: r2, fvu, log10_fvu; per arm: slope; n per depth
  summary.json   per arm per depth: mean and sample SD across seeds; paired
                 differences specialist_chain - phase1_chain per depth (and slope)
                 with mean, sample SD, 90% paired t interval and one-sided p
                 for the alternative "specialist_chain < phase1_chain".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.chain_eval import (  # noqa: E402
    DEPTHS,
    ChainSet,
    chain_predict,
    generator_spec,
    make_chain_sets,
    phase1_direct_predict,
    phase1_step,
    score,
    slope,
    specialist_step,
)
from bhna.data import NUM_ACTIVE_OPS  # noqa: E402
from bhna.io import load_checkpoint, load_legacy_phase1_checkpoint, sha256_file  # noqa: E402
from bhna.specialists import Specialist  # noqa: E402
from bhna.substrate import BHNASubstrate  # noqa: E402

try:  # scipy is a declared dependency; the hardcoded fallback covers df=4 only.
    from scipy import stats as _sps
except ImportError:  # pragma: no cover - exercised only without scipy
    _sps = None

ARMS: tuple[str, ...] = ("phase1_direct", "phase1_chain", "specialist_chain")
METRICS: tuple[str, ...] = ("r2", "fvu", "log10_fvu")
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
DEFAULT_OUT = ROOT / "results" / "a1_chain"
DEFAULT_PARENT_DIR = ROOT / "checkpoints"
DEFAULT_E1_SELECTION = ROOT / "results" / "e1_final" / "selection.json"
DEFAULT_E2_SELECTION = ROOT / "results" / "e2" / "selection.json"
FALLBACK_T90_DF4 = 2.131847  # t(0.95, df=4)
PAIRED_DIFF_ARMS = ("specialist_chain", "phase1_chain")


# ---------------------------------------------------------------------------
# Provenance helpers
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


def _resolve_relative(path_str: str, base: Path) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else base / path


# ---------------------------------------------------------------------------
# Parent and specialist loading
# ---------------------------------------------------------------------------

def load_parent(parent_dir: Path, seed: int) -> dict[str, Any]:
    """Load the pinned legacy Phase 1 parent payload (digest-checked)."""
    path = Path(parent_dir) / f"phase1_general_seed{seed}.pt"
    payload = load_legacy_phase1_checkpoint(path, seed=seed)
    return {
        "path": path,
        "config": payload["config"],
        "state_dict": payload["model_state_dict"],
        "sha256": sha256_file(path),
    }


def build_substrate(parent: Mapping[str, Any]) -> BHNASubstrate:
    """Fresh parent substrate with strict weights, in eval mode."""
    substrate = BHNASubstrate(parent["config"])
    substrate.load_state_dict(parent["state_dict"], strict=True)
    return substrate.float().eval()


def load_e1_mask(e1_selection: Path, seed: int) -> tuple[dict[str, Tensor], str]:
    """Load the E1 mask for ``seed`` after verifying its SHA256 (as in the E2 CLI)."""
    data = json.loads(Path(e1_selection).read_text(encoding="utf-8"))
    matches = [e for e in data["selected_masks_by_seed"] if int(e["seed"]) == seed]
    if len(matches) != 1:
        raise ValueError(f"E1 selection has {len(matches)} mask entries for seed {seed}")
    entry = matches[0]
    mask_path = Path(entry["mask_path"])
    expected = str(entry["mask_sha256"])
    actual = sha256_file(mask_path)
    if actual != expected:
        raise ValueError(f"E1 mask SHA256 mismatch for seed {seed}: expected {expected}, got {actual}")
    masks = torch.load(mask_path, map_location="cpu", weights_only=True)
    return masks, actual


def load_seed_specialists(
    *,
    seed: int,
    parent: Mapping[str, Any],
    e1_selection: Path,
    seed_entry: Mapping[str, Any],
    e2_base: Path,
) -> dict[int, Specialist]:
    """Rebuild the six E2 specialists for ``seed`` from verified checkpoints."""
    masks, mask_sha = load_e1_mask(e1_selection, seed)
    epoch = int(seed_entry["epoch"])
    by_op = {int(s["op"]): s for s in seed_entry["specialists"]}
    if set(by_op) != set(range(NUM_ACTIVE_OPS)):
        raise ValueError(f"seed {seed}: E2 selection must list ops 0..{NUM_ACTIVE_OPS - 1}")

    specialists: dict[int, Specialist] = {}
    for op in range(NUM_ACTIVE_OPS):
        entry = by_op[op]
        cp = _resolve_relative(str(entry["checkpoint_path"]), e2_base)
        actual = sha256_file(cp)
        if actual != str(entry["checkpoint_sha256"]):
            raise ValueError(f"seed {seed} op {op}: E2 checkpoint SHA256 mismatch ({cp})")
        data = load_checkpoint(cp, config=parent["config"], parent_checkpoint=parent["path"])
        expected = {"seed": seed, "op": op, "epoch": epoch, "mask_sha256": mask_sha}
        for key, value in expected.items():
            if data.get(key) != value:
                raise ValueError(f"seed {seed} op {op}: checkpoint {key}={data.get(key)!r}, expected {value!r}")
        model = Specialist(build_substrate(parent), masks, op, seed)
        model.load_state_dict(data["model_state_dict"], strict=True)
        specialists[op] = model.float().eval()
    return specialists


def e2_seed_entry(e2_selection: Path, seed: int) -> tuple[dict[str, Any] | None, str]:
    """Return (selected seed entry, reason). The entry is None unless the seed is selected."""
    if not Path(e2_selection).is_file():
        return None, "E2 selection file not found"
    data = json.loads(Path(e2_selection).read_text(encoding="utf-8"))
    matches = [e for e in data.get("seeds", []) if int(e["seed"]) == seed]
    if len(matches) != 1:
        raise ValueError(f"E2 selection has {len(matches)} entries for seed {seed}")
    entry = matches[0]
    if not entry.get("selected"):
        return None, "seed not selected in E2 selection"
    return entry, "selected"


# ---------------------------------------------------------------------------
# Per-seed evaluation
# ---------------------------------------------------------------------------

def evaluate_arm(predict: Callable[[ChainSet], Tensor], chain_sets: Mapping[int, ChainSet]) -> dict[str, Any]:
    depths: dict[str, dict[str, float]] = {}
    log_by_depth: dict[int, float] = {}
    for depth in DEPTHS:
        cs = chain_sets[depth]
        result = score(cs.y, predict(cs))
        depths[str(depth)] = result
        log_by_depth[depth] = result["log10_fvu"]
    return {"depths": depths, "slope": slope(log_by_depth)}


def run_seed(
    seed: int,
    *,
    parent_dir: Path,
    e1_selection: Path,
    e2_selection: Path,
    sha: str,
) -> dict[str, Any]:
    parent = load_parent(parent_dir, seed)
    model = build_substrate(parent)
    chain_sets = make_chain_sets(seed)

    predictors: dict[str, Callable[[ChainSet], Tensor]] = {
        "phase1_direct": lambda cs: phase1_direct_predict(model, cs),
        "phase1_chain": lambda cs: chain_predict(phase1_step(model), cs),
    }
    entry, reason = e2_seed_entry(e2_selection, seed)
    if entry is None:
        specialist_info: dict[str, Any] = {"available": False, "reason": reason}
    else:
        specialists = load_seed_specialists(
            seed=seed, parent=parent, e1_selection=e1_selection,
            seed_entry=entry, e2_base=Path(e2_selection).parent,
        )
        step = specialist_step(specialists)
        predictors["specialist_chain"] = lambda cs: chain_predict(step, cs)
        specialist_info = {"available": True, "reason": reason, "epoch": int(entry["epoch"])}

    arms = {name: evaluate_arm(fn, chain_sets) for name, fn in predictors.items()}
    return {
        "seed": seed,
        "git_sha": sha,
        "generator": generator_spec(),
        "n_per_depth": {str(d): chain_sets[d].n for d in DEPTHS},
        "parent": {"checkpoint": parent["path"].name, "sha256": parent["sha256"]},
        "specialist": specialist_info,
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def _t_crit_90(df: int) -> float:
    if _sps is not None:
        return float(_sps.t.ppf(0.95, df))
    if df == 4:
        return FALLBACK_T90_DF4
    raise RuntimeError("scipy is required for t critical values unless df == 4")


def _t_cdf(t_value: float, df: int) -> float | None:
    if _sps is not None:
        return float(_sps.t.cdf(t_value, df))
    return None


def sample_sd(values: list[float]) -> float | None:
    return float(statistics.stdev(values)) if len(values) > 1 else None


def describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "sd": None}
    return {
        "n": len(values),
        "mean": float(statistics.fmean(values)),
        "sd": sample_sd(values),
        "per_seed": [float(v) for v in values],
    }


def paired_stats(diffs: list[float]) -> dict[str, Any]:
    """Mean, sample SD, 90% paired t interval and one-sided p for mean(diffs) < 0."""
    n = len(diffs)
    out: dict[str, Any] = {"n": n, "per_seed": [float(d) for d in diffs]}
    if n == 0:
        return {**out, "mean": None, "sd": None}
    mean = float(statistics.fmean(diffs))
    out["mean"] = mean
    if n < 2:
        return {**out, "sd": None, "ci90": None, "p_one_sided": None, "alternative": "mean < 0"}
    sd = float(statistics.stdev(diffs))
    df = n - 1
    se = sd / math.sqrt(n)
    t_crit = _t_crit_90(df)
    if se == 0.0:
        t_stat = 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    else:
        t_stat = mean / se
    p_value = _t_cdf(t_stat, df)
    return {
        **out,
        "sd": sd,
        "ci90": [mean - t_crit * se, mean + t_crit * se],
        "t_stat": float(t_stat),
        "df": df,
        "t_crit_90": float(t_crit),
        "p_one_sided": p_value,
        "alternative": "mean < 0 (specialist_chain lower log10 FVU)",
    }


def summarize(seed_results: list[dict[str, Any]], *, sha: str) -> dict[str, Any]:
    seeds = sorted(int(r["seed"]) for r in seed_results)
    by_seed = {int(r["seed"]): r for r in seed_results}

    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        present = [by_seed[s] for s in seeds if arm in by_seed[s]["arms"]]
        if not present:
            continue
        depths: dict[str, Any] = {}
        for depth in DEPTHS:
            d = str(depth)
            depths[d] = {
                metric: describe([r["arms"][arm]["depths"][d][metric] for r in present])
                for metric in METRICS
            }
        arms_out[arm] = {
            "seeds": [int(r["seed"]) for r in present],
            "depths": depths,
            "slope": describe([r["arms"][arm]["slope"] for r in present]),
        }

    paired: dict[str, Any] = {}
    both = [by_seed[s] for s in seeds
            if all(a in by_seed[s]["arms"] for a in PAIRED_DIFF_ARMS)]
    a_name, b_name = PAIRED_DIFF_ARMS
    for depth in DEPTHS:
        d = str(depth)
        paired[d] = {
            metric: paired_stats([
                r["arms"][a_name]["depths"][d][metric] - r["arms"][b_name]["depths"][d][metric]
                for r in both
            ])
            for metric in METRICS
        }
    paired["slope"] = paired_stats([
        r["arms"][a_name]["slope"] - r["arms"][b_name]["slope"] for r in both
    ])

    return {
        "amendment": "A1",
        "git_sha": sha,
        "generator": generator_spec(),
        "seeds": seeds,
        "n_per_depth": {str(d): seed_results[0]["n_per_depth"][str(d)] for d in DEPTHS} if seed_results else {},
        "specialist_chain_seeds": [int(r["seed"]) for r in seed_results
                                   if r.get("specialist", {}).get("available")],
        "arms": arms_out,
        "paired_specialist_minus_phase1_chain": {
            "seeds": [int(r["seed"]) for r in both],
            **paired,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate Amendment A1 chain comparators (no training).")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--e2-selection", type=Path, default=DEFAULT_E2_SELECTION)
    p.add_argument("--e1-selection", type=Path, default=DEFAULT_E1_SELECTION)
    p.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT_DIR)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    seeds = list(args.seeds)
    if any(s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        parser.error("--seeds must be unique non-negative integers")

    sha = git_sha()
    results: list[dict[str, Any]] = []
    for seed in seeds:
        result = run_seed(
            seed,
            parent_dir=args.parent_dir,
            e1_selection=args.e1_selection,
            e2_selection=args.e2_selection,
            sha=sha,
        )
        _write_json(Path(args.out) / f"seed{seed}.json", result)
        results.append(result)
        print(f"seed {seed}: arms {sorted(result['arms'])}", flush=True)

    _write_json(Path(args.out) / "summary.json", summarize(results, sha=sha))
    print(f"wrote {Path(args.out) / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
