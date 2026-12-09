#!/usr/bin/env python3
"""Amendment A5 evaluation: compare spec_alloc (A4) against tuning-matched dense_best."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.chain_eval import DEPTHS  # noqa: E402
from bhna.dense_control import a2_verdict, mean_val_fvu  # noqa: E402

DEFAULT_SEEDS = (0, 1, 2, 3, 4)
VERDICT_DEPTHS = (2, 8)
VERDICT_RELABEL: dict[str, str] = {
    "Specialization beyond capacity": "Specialists better",
    "Capacity explains the A1 gain": "Equivalent",
    "Dense better": "Dense better",
    "Inconclusive": "Inconclusive",
}


def _load_03b_helpers() -> tuple[Any, Any]:
    path = ROOT / "scripts" / "03b_eval_chains.py"
    spec = importlib.util.spec_from_file_location("eval_chains_03b", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.paired_stats, mod.describe


paired_stats, describe = _load_03b_helpers()


def relabel_a2_verdict(raw_verdict: str) -> str:
    if raw_verdict not in VERDICT_RELABEL:
        raise ValueError(f"unexpected a2_verdict {raw_verdict!r}")
    return VERDICT_RELABEL[raw_verdict]


def choose_dense_best(a2_fvu: float, a5_fvu: float) -> str:
    """Return 'dense_reweighted' if strictly lower mean_val_fvu, else 'dense_joint'."""
    return "dense_reweighted" if a5_fvu < a2_fvu else "dense_joint"


def evaluate_a5(
    seeds: list[int],
    *,
    a2_dir: Path,
    a5_dir: Path,
    a4_dir: Path,
) -> dict[str, Any]:
    per_seed: dict[str, Any] = {}
    a2_logs: dict[int, dict[str, float]] = {}
    a5_logs: dict[int, dict[str, float]] = {}
    a4_logs: dict[int, dict[str, float]] = {}
    best_logs: dict[int, dict[str, float]] = {}

    for s in seeds:
        a2_seed = json.loads((a2_dir / f"seed{s}.json").read_text(encoding="utf-8"))
        a5_seed = json.loads((a5_dir / f"seed{s}.json").read_text(encoding="utf-8"))
        a4_seed = json.loads((a4_dir / f"seed{s}.json").read_text(encoding="utf-8"))

        e_a2 = int(a2_seed["selected_epoch"])
        e_a5 = int(a5_seed["selected_epoch"])
        a2_ep = json.loads((a2_dir / f"seed{s}_ep{e_a2}.json").read_text(encoding="utf-8"))
        a5_ep = json.loads((a5_dir / f"seed{s}_ep{e_a5}.json").read_text(encoding="utf-8"))

        fvu_a2 = mean_val_fvu(a2_ep)
        fvu_a5 = mean_val_fvu(a5_ep)
        chosen = choose_dense_best(fvu_a2, fvu_a5)

        per_seed[str(s)] = {
            "chosen_variant": chosen,
            "dense_joint_epoch": e_a2,
            "dense_reweighted_epoch": e_a5,
            "dense_joint_mean_val_fvu": fvu_a2,
            "dense_reweighted_mean_val_fvu": fvu_a5,
        }

        a2_logs[s] = {str(d): float(a2_seed["depths"][str(d)]["log10_fvu"]) for d in DEPTHS}
        a5_logs[s] = {str(d): float(a5_seed["depths"][str(d)]["log10_fvu"]) for d in DEPTHS}
        a4_logs[s] = {str(d): float(a4_seed["depths"][str(d)]["log10_fvu"]) for d in DEPTHS}
        best_logs[s] = a5_logs[s] if chosen == "dense_reweighted" else a2_logs[s]

    spec_minus_best: dict[str, Any] = {}
    spec_minus_reweighted: dict[str, Any] = {}
    for d in DEPTHS:
        ds = str(d)
        spec_minus_best[ds] = paired_stats([a4_logs[s][ds] - best_logs[s][ds] for s in seeds])
        spec_minus_reweighted[ds] = paired_stats([a4_logs[s][ds] - a5_logs[s][ds] for s in seeds])

    verdicts: dict[str, Any] = {}
    for d in VERDICT_DEPTHS:
        ds = str(d)
        stats = spec_minus_best[ds]
        raw = a2_verdict(stats)
        verdicts[ds] = {
            "raw_verdict": raw,
            "verdict": relabel_a2_verdict(raw),
            "mean": stats.get("mean"),
            "ci90": stats.get("ci90"),
            "p_one_sided": stats.get("p_one_sided"),
        }

    return {
        "amendment": "A5",
        "seeds": list(seeds),
        "per_seed": per_seed,
        "paired": {
            "spec_alloc_minus_dense_best": spec_minus_best,
            "spec_alloc_minus_dense_reweighted": spec_minus_reweighted,
        },
        "verdict_depths": list(VERDICT_DEPTHS),
        "verdict": verdicts,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Amendment A5 evaluation.")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--a2-dir", type=Path, default=ROOT / "results" / "a2_dense")
    p.add_argument("--a5-dir", type=Path, default=ROOT / "results" / "a5_dense")
    p.add_argument("--a4-dir", type=Path, default=ROOT / "results" / "a4_eval")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "a5_eval")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = evaluate_a5(
        list(args.seeds),
        a2_dir=args.a2_dir,
        a5_dir=args.a5_dir,
        a4_dir=args.a4_dir,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
