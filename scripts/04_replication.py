"""Amendment A7 confirmatory replication summary on fresh seeds 5-9."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any, Mapping

from bhna.dense_control import a2_verdict

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = (2, 3, 4, 6, 8)
VERDICT_DEPTHS = (2, 8)

DEFAULT_SEEDS = (5, 6, 7, 8, 9)
DEFAULT_POOLED_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

VERDICT_RELABEL = {
    "Specialization beyond capacity": "Specialists better",
    "Capacity explains the A1 gain": "Equivalent",
    "Dense better": "Comparator better",
    "Inconclusive": "Inconclusive",
}


def _load_eval_module():
    path = Path(__file__).resolve().parent / "03b_eval_chains.py"
    spec = importlib.util.spec_from_file_location("bhna_03b_eval_chains", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval_module()


def relabel_verdict(raw: str) -> str:
    if raw not in VERDICT_RELABEL:
        raise ValueError(f"Unknown a2_verdict label: {raw!r}")
    return VERDICT_RELABEL[raw]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_depths(path: Path) -> dict[str, float]:
    data = _read_json(path)
    depths = data.get("depths")
    if not isinstance(depths, Mapping):
        raise ValueError(f"{path} missing 'depths' mapping")
    out: dict[str, float] = {}
    for d in DEPTHS:
        ds = str(d)
        if ds not in depths or "log10_fvu" not in depths[ds]:
            raise ValueError(f"{path} missing depths[{ds!r}]['log10_fvu']")
        out[ds] = float(depths[ds]["log10_fvu"])
    return out


def _contrast_block(
    a_by_seed: Mapping[int, Mapping[str, float]],
    b_by_seed: Mapping[int, Mapping[str, float]],
    seeds: list[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for d in DEPTHS:
        ds = str(d)
        diffs = [a_by_seed[s][ds] - b_by_seed[s][ds] for s in seeds]
        out[ds] = EVAL.paired_stats(diffs)
    return out


def _arm_descriptive(by_seed: Mapping[int, Mapping[str, float]], seeds: list[int]) -> dict[str, Any]:
    return {str(d): EVAL.describe([by_seed[s][str(d)] for s in seeds]) for d in DEPTHS}


def _collect_phase1_gates(phase1_dir: Path, seeds: list[int]) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for s in seeds:
        path = phase1_dir / f"phase1_general_seed{s}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        entry: dict[str, Any] = {}
        for key in (
            "atomic_r2",
            "familiar_r2",
            "heldout_r2",
            "atomic_pass",
            "familiar_pass",
            "heldout_pass",
            "gate_pass",
            "gates_passed",
            "all_gates_passed",
        ):
            if key in data:
                entry[key] = data[key]
        if "gates" in data and isinstance(data["gates"], Mapping):
            entry["gates"] = data["gates"]
        gates[str(s)] = entry
    return gates


def build_replication_summary(
    *,
    seeds: list[int],
    spec_dir: Path,
    dense_dir: Path,
    moe_dir: Path,
    phase1_dir: Path,
    pooled_seeds: list[int],
    spec_dir_0: Path,
    dense_dir_0: Path,
    moe_dir_0: Path,
) -> dict[str, Any]:
    spec_by_seed = {s: _read_depths(spec_dir / f"seed{s}.json") for s in seeds}
    dense_by_seed = {s: _read_depths(dense_dir / f"seed{s}.json") for s in seeds}
    moe_by_seed = {s: _read_depths(moe_dir / f"seed{s}_moe_top1.json") for s in seeds}

    contrasts = {
        "spec_alloc_minus_dense_joint": _contrast_block(spec_by_seed, dense_by_seed, seeds),
        "spec_alloc_minus_moe_top1": _contrast_block(spec_by_seed, moe_by_seed, seeds),
    }

    verdicts: dict[str, dict[str, str]] = {
        "spec_alloc_minus_dense_joint": {},
        "spec_alloc_minus_moe_top1": {},
    }
    all_four: list[str] = []
    for cname in ("spec_alloc_minus_dense_joint", "spec_alloc_minus_moe_top1"):
        for d in VERDICT_DEPTHS:
            ds = str(d)
            v = relabel_verdict(a2_verdict(contrasts[cname][ds]))
            verdicts[cname][ds] = v
            all_four.append(v)

    replicated = len(all_four) == 4 and all(v == "Specialists better" for v in all_four)

    # Secondary (not confirmatory): pooled 10-seed contrasts + Phase 1 gate metrics
    pooled_block: dict[str, Any] | None = None
    try:
        p_spec: dict[int, dict[str, float]] = {}
        p_dense: dict[int, dict[str, float]] = {}
        p_moe: dict[int, dict[str, float]] = {}
        for s in pooled_seeds:
            s_dir = spec_dir_0 if s < 5 else spec_dir
            d_dir = dense_dir_0 if s < 5 else dense_dir
            m_dir = moe_dir_0 if s < 5 else moe_dir
            p_spec[s] = _read_depths(s_dir / f"seed{s}.json")
            p_dense[s] = _read_depths(d_dir / f"seed{s}.json")
            p_moe[s] = _read_depths(m_dir / f"seed{s}_moe_top1.json")
        pooled_block = {
            "label": "not confirmatory",
            "seeds": pooled_seeds,
            "contrasts": {
                "spec_alloc_minus_dense_joint": _contrast_block(p_spec, p_dense, pooled_seeds),
                "spec_alloc_minus_moe_top1": _contrast_block(p_spec, p_moe, pooled_seeds),
            },
        }
    except FileNotFoundError as exc:
        pooled_block = {
            "label": "not confirmatory",
            "seeds": pooled_seeds,
            "skipped_reason": str(exc),
        }

    return {
        "amendment": "A7",
        "git_sha": EVAL.git_sha(),
        "seeds": seeds,
        "arms": {
            "spec_alloc": _arm_descriptive(spec_by_seed, seeds),
            "dense_joint": _arm_descriptive(dense_by_seed, seeds),
            "moe_top1": _arm_descriptive(moe_by_seed, seeds),
        },
        "primary": {
            "contrasts": contrasts,
            "verdicts": verdicts,
            "replicated": replicated,
        },
        "secondary": {
            "label": "not confirmatory",
            "pooled": pooled_block,
            "phase1_gates": _collect_phase1_gates(phase1_dir, seeds),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Amendment A7 confirmatory replication summary.")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--spec-dir", type=Path, default=ROOT / "results" / "rep" / "a4_eval")
    p.add_argument("--dense-dir", type=Path, default=ROOT / "results" / "rep" / "a2_dense")
    p.add_argument("--moe-dir", type=Path, default=ROOT / "results" / "rep" / "a6_routing")
    p.add_argument("--phase1-dir", type=Path, default=ROOT / "results" / "rep" / "phase1")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "rep" / "summary.json")
    p.add_argument("--pooled-seeds", nargs="+", type=int, default=list(DEFAULT_POOLED_SEEDS))
    p.add_argument("--spec-dir-0", type=Path, default=ROOT / "results" / "a4_eval")
    p.add_argument("--dense-dir-0", type=Path, default=ROOT / "results" / "a2_dense")
    p.add_argument("--moe-dir-0", type=Path, default=ROOT / "results" / "a6_routing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = build_replication_summary(
        seeds=list(args.seeds),
        spec_dir=args.spec_dir,
        dense_dir=args.dense_dir,
        moe_dir=args.moe_dir,
        phase1_dir=args.phase1_dir,
        pooled_seeds=list(args.pooled_seeds),
        spec_dir_0=args.spec_dir_0,
        dense_dir_0=args.dense_dir_0,
        moe_dir_0=args.moe_dir_0,
    )
    EVAL._write_json(args.out, summary)
    print(f"wrote {args.out} (replicated={summary['primary']['replicated']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
