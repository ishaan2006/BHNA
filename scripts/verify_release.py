#!/usr/bin/env python3
"""Offline consistency audit of the committed results. No training, no checkpoint loading.

For every amendment in ``REGISTRY`` the audit checks:

1. Paired contrasts. Each stored paired contrast (n, mean, sd, 90% paired t interval,
   t statistic, one-sided p) is recomputed from its stored per-seed values with
   ``paired_stats`` from scripts/03b_eval_chains.py, loaded by path so the formulas
   are identical. Tolerance 1e-9.
2. Verdicts. The A2 rule (mean <= -0.1 and p < 0.05 -> better; 90% CI inside +/-0.1
   -> equivalent; mirror image -> worse; else inconclusive) is re-applied to the
   recomputed statistics, mapped to the amendment's label names, and compared with
   the stored label exactly.
3. Per-seed records. Every per-seed record file the registry lists for the summary's
   seeds exists. For amendments with ``record_values`` (A1, A2), the per-seed paired
   differences are re-derived from those records and compared with the summary's
   ``per_seed`` arrays.
4. Checkpoint digests. Every ``<x>_path`` / ``<x>_sha256`` pair in results/ whose path
   points inside checkpoints/ is compared with campaign/CHECKPOINT_MANIFEST.json. The
   part is skipped with a warning when the manifest is absent.

Prints a table (amendment, contrast, depth, stored vs recomputed, status) and exits
nonzero on any FAIL.

Adding an amendment: add one entry to ``REGISTRY``. Example (placeholder shape, not active)::

    # "AX": Amendment(
    #     name="AX", subdir="ax_dir",
    #     records=("ax_dir/seed{seed}.json",),
    #     verdicts=(Verdict("primary_verdict/x_minus_y",
    #                       "contrasts/x_minus_y", label_map("Dense better")),),
    # ),

Amendment A11 additionally re-derives every seed's chosen width allocation from its 30 cell
records (``choose_allocation`` on ``val_fvu``) and checks the stored copies, spec_auto per-seed
values and the width counts (``checks`` hook).
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
MANIFEST = ROOT / "campaign" / "CHECKPOINT_MANIFEST.json"
TOL = 1e-9
DEPTHS: tuple[str, ...] = ("2", "3", "4", "6", "8")
VERDICT_THRESHOLD = 0.1
VERDICT_ALPHA = 0.05
RAW_SPEC = "Specialization beyond capacity"
RAW_EQUIV = "Capacity explains the A1 gain"
RAW_DENSE = "Dense better"
RAW_INCONCLUSIVE = "Inconclusive"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import checkpoint_manifest as cm  # noqa: E402
from bhna.auto_alloc import BUDGET as A11_BUDGET, WIDTH_GRID as A11_GRID, choose_allocation  # noqa: E402


def _load_eval_module():
    """Load scripts/03b_eval_chains.py by path (its name is not importable)."""
    path = HERE / "03b_eval_chains.py"
    spec = importlib.util.spec_from_file_location("eval_chains_03b", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Verdict rule and label maps
# ---------------------------------------------------------------------------

def a2_rule(mean: float, ci90: Sequence[float], p_lower: float) -> str:
    """Re-derive the A2 verdict label (raw A2 names) from paired statistics."""
    p_upper = 1.0 - p_lower
    if mean <= -VERDICT_THRESHOLD and p_lower < VERDICT_ALPHA:
        return RAW_SPEC
    if ci90[0] >= -VERDICT_THRESHOLD and ci90[1] <= VERDICT_THRESHOLD:
        return RAW_EQUIV
    if mean >= VERDICT_THRESHOLD and p_upper < VERDICT_ALPHA:
        return RAW_DENSE
    return RAW_INCONCLUSIVE


def label_map(dense_label: str) -> dict[str, str]:
    """Raw A2 labels mapped to an amendment's stored names; ``dense_label`` names the comparator win."""
    return {
        RAW_SPEC: "Specialists better",
        RAW_EQUIV: "Equivalent",
        RAW_DENSE: dense_label,
        RAW_INCONCLUSIVE: "Inconclusive",
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Verdict:
    """A verdict family. ``stored`` is the summary path keyed by depth (None: not stored, recompute only).

    ``contrast`` is the flat path prefix of the paired contrast; the depth is appended.
    ``labels`` maps raw A2 labels to stored names; None means the stored names are raw.
    """

    stored: str | None
    contrast: str
    labels: Mapping[str, str] | None
    depths: tuple[str, ...] = ("2", "8")
    label_key: str = "verdict"                    # keys of a stored per-depth verdict entry (dict form)
    raw_key: str = "raw_verdict"


@dataclass(frozen=True)
class Amendment:
    name: str
    subdir: str                                   # directory under results/
    records: tuple[str, ...] = ()                 # per-seed record templates, relative to results/
    verdicts: tuple[Verdict, ...] = ()
    record_values: Mapping[str, Callable[[Path, int, str], float]] = field(default_factory=dict)
    # record_values: flat contrast key template containing "{depth}" -> f(results, seed, depth)
    checks: tuple[Callable[..., list], ...] = ()
    # checks: f(results, summary, seeds) -> list of Row, for amendment-specific re-derivations


def _record(results: Path, rel: str) -> dict[str, Any]:
    return json.loads((results / rel).read_text(encoding="utf-8"))


def _a1_spec_minus_phase1(results: Path, seed: int, depth: str) -> float:
    arms = _record(results, f"a1_chain/seed{seed}.json")["arms"]
    return float(arms["specialist_chain"]["depths"][depth]["log10_fvu"]
                 - arms["phase1_chain"]["depths"][depth]["log10_fvu"])


def _a2_dense_minus_phase1(results: Path, seed: int, depth: str) -> float:
    dense = _record(results, f"a2_dense/seed{seed}.json")["depths"][depth]["log10_fvu"]
    phase1 = _record(results, f"a1_chain/seed{seed}.json")["arms"]["phase1_chain"]["depths"][depth]["log10_fvu"]
    return float(dense - phase1)


def _a2_spec_minus_dense(results: Path, seed: int, depth: str) -> float:
    spec = _record(results, f"a1_chain/seed{seed}.json")["arms"]["specialist_chain"]["depths"][depth]["log10_fvu"]
    dense = _record(results, f"a2_dense/seed{seed}.json")["depths"][depth]["log10_fvu"]
    return float(spec - dense)


A11_OPS: tuple[int, ...] = tuple(range(6))


def _a11_spec_auto(results: Path, seed: int, depth: str) -> float:
    return float(_record(results, f"a11_auto/seed{seed}.json")["depths"][depth]["log10_fvu"])


def _a11_comparator(results: Path, seed: int, name: str, depth: str) -> float:
    # comparator_paths in the A11 summary are repo-relative ("results/..."); results.parent is the repo root
    summary = _record(results, "a11_auto/summary.json")
    rel = summary["comparator_paths"][str(seed)][name]
    return float(_record(results.parent, rel)["depths"][depth]["log10_fvu"])


def _a11_diff(name: str) -> Callable[[Path, int, str], float]:
    def diff(results: Path, seed: int, depth: str) -> float:
        return _a11_spec_auto(results, seed, depth) - _a11_comparator(results, seed, name, depth)
    return diff


def _a11_widths(obj: Mapping[str, Any]) -> dict[int, int]:
    """Widths from a summary allocation entry ``{"widths": {op: w}, ...}``."""
    return {int(op): int(w) for op, w in obj["widths"].items()}


def _a11_seed_widths(seed_rec: Mapping[str, Any]) -> dict[int, int]:
    """Widths from a per-seed record, whose ``allocation`` is the flat ``{op: w}`` map."""
    return {int(op): int(w) for op, w in seed_rec["allocation"].items()}


def _a11_allocation_rows(results: Path, summary: Mapping[str, Any], seeds: Sequence[int]) -> list["Row"]:
    """Re-derive each seed's allocation from its 30 cell records and compare with every stored copy.

    Also checks spec_auto per-seed log10 FVU (summary vs seed records) and the summary width counts.
    """
    rows: list[Row] = []
    stored_all = summary.get("allocations", {})
    derived_widths: dict[int, dict[int, int]] = {}
    for seed in seeds:
        key = str(seed)
        problems: list[str] = []
        try:
            seed_rec = _record(results, f"a11_auto/seed{seed}.json")
            val_fvu: dict[int, dict[int, float]] = {}
            for op in A11_OPS:
                for width in A11_GRID:
                    cell = _record(results, f"a11_auto/seed{seed}_op{op}_w{width}.json")
                    if (cell.get("seed"), cell.get("op"), cell.get("width")) != (seed, op, width):
                        problems.append(f"cell op{op} w{width} has mismatched identity fields")
                    val_fvu.setdefault(op, {})[width] = float(cell["val_fvu"])
            derived = choose_allocation(val_fvu, grid=A11_GRID, budget=A11_BUDGET)
        except (OSError, KeyError, ValueError) as exc:
            rows.append(Row("A11", "allocation re-derived", "-", "-", "-", "FAIL", f"seed {seed}: {exc}"))
            continue
        widths = {int(op): int(w) for op, w in derived["widths"].items()}
        derived_widths[seed] = widths
        stored = stored_all.get(key)
        if stored is None:
            problems.append("no allocation in summary")
        else:
            if _a11_widths(stored) != widths:
                problems.append("summary widths differ")
            if int(stored["total_width"]) != derived["total_width"]:
                problems.append("summary total_width differs")
            if abs(float(stored["objective"]) - derived["objective"]) > TOL:
                problems.append("summary objective differs")
        if _a11_seed_widths(seed_rec) != widths:
            problems.append("seed record allocation differs")
        if int(seed_rec["total_width"]) != derived["total_width"]:
            problems.append("seed record total_width differs")
        if abs(float(seed_rec["objective"]) - derived["objective"]) > TOL:
            problems.append("seed record objective differs")
        rows.append(Row(
            "A11", "allocation re-derived", str(seed),
            " ".join(f"{op}:{w}" for op, w in sorted(_a11_seed_widths(seed_rec).items())),
            " ".join(f"{op}:{w}" for op, w in sorted(widths.items())),
            "FAIL" if problems else "OK", "; ".join(problems)))

    # spec_auto per-seed log10 FVU: summary per_depth arrays vs seed records
    for depth in DEPTHS:
        try:
            stored_vals = [float(v) for v in summary["spec_auto"]["per_depth"][depth]["per_seed"]]
            derived_vals = [_a11_spec_auto(results, s, depth) for s in seeds]
        except (OSError, KeyError, ValueError, TypeError) as exc:
            rows.append(Row("A11", "spec_auto per-seed", depth, "-", "-", "FAIL", f"read error: {exc}"))
            continue
        worst = max((abs(a - b) for a, b in zip(stored_vals, derived_vals)), default=0.0)
        rows.append(Row("A11", "spec_auto per-seed", depth, f"{len(stored_vals)} values", f"{len(derived_vals)} from records",
                        "OK" if len(stored_vals) == len(derived_vals) and worst <= TOL else "FAIL",
                        "" if worst <= TOL else f"max |diff|={worst:.3g}"))

    # width counts per op, from the re-derived allocations
    counts = {op: {w: 0 for w in A11_GRID} for op in A11_OPS}
    for widths in derived_widths.values():
        for op, w in widths.items():
            counts[op][w] += 1
    stored_counts = {int(op): {int(w): int(n) for w, n in per.items()}
                     for op, per in summary.get("width_counts", {}).items()}
    expected_counts = {op: dict(per) for op, per in counts.items()}
    ok = stored_counts == expected_counts and len(derived_widths) == len(seeds)
    rows.append(Row("A11", "width_counts", "-", f"{len(stored_counts)} ops", f"{len(derived_widths)} seeds re-derived",
                    "OK" if ok else "FAIL", "" if ok else "stored width counts differ from re-derived allocations"))
    return rows


A3_ARMS = ("dense_A", "dense_joint", "ewc", "gated", "naive_all", "naive_new", "replay1", "replay5", "spec")

REGISTRY: dict[str, Amendment] = {
    "A1": Amendment(
        name="A1", subdir="a1_chain",
        records=("a1_chain/seed{seed}.json",),
        record_values={"paired_specialist_minus_phase1_chain/{depth}/log10_fvu": _a1_spec_minus_phase1},
    ),
    "A2": Amendment(
        name="A2", subdir="a2_dense",
        records=("a2_dense/seed{seed}.json",),
        verdicts=(Verdict("verdict", "paired/specialist_chain_minus_dense_chain", None),),
        record_values={
            "paired/dense_chain_minus_phase1_chain/{depth}": _a2_dense_minus_phase1,
            "paired/specialist_chain_minus_dense_chain/{depth}": _a2_spec_minus_dense,
        },
    ),
    "A3": Amendment(
        name="A3", subdir="a3_late_op",
        records=("a3_late_op/seed{seed}.json",) + tuple(f"a3_late_op/seed{{seed}}_{arm}.json" for arm in A3_ARMS),
        verdicts=(Verdict("verdict", "paired/replay5/chains", label_map("Replay better")),),
    ),
    "A4": Amendment(
        name="A4", subdir="a4_eval",
        records=("a4_eval/seed{seed}.json",),
        verdicts=(Verdict("primary_verdict", "contrasts/spec_alloc_minus_dense_joint/depths", label_map("Dense better")),),
    ),
    "A5": Amendment(
        name="A5", subdir="a5_eval",
        records=("a5_dense/seed{seed}.json",),
        verdicts=(Verdict("verdict", "paired/spec_alloc_minus_dense_best", label_map("Dense better")),),
    ),
    "A6": Amendment(
        name="A6", subdir="a6_routing",
        records=("a6_routing/seed{seed}_fusion_e2.json", "a6_routing/seed{seed}_moe_top1.json",
                 "a6_routing/seed{seed}_moe_top2.json"),
        verdicts=(Verdict("primary_verdict", "contrasts/spec_alloc_minus_moe_top1", label_map("MoE better")),),
    ),
    "A7": Amendment(
        name="A7", subdir="rep",
        records=("rep/a2_dense/seed{seed}.json", "rep/a6_routing/seed{seed}_moe_top1.json"),
        verdicts=(
            Verdict(None, "primary/contrasts/spec_alloc_minus_dense_joint", label_map("Dense better")),
            Verdict(None, "primary/contrasts/spec_alloc_minus_moe_top1", label_map("MoE better")),
        ),
    ),
    "A8": Amendment(
        name="A8", subdir="a8_incontext",
        records=tuple(f"a8_incontext/seed{{seed}}_{arm}_ic.json" for arm in ("dense", "moe", "spec")),
        verdicts=(
            Verdict("primary_verdict/spec_ic_minus_dense_ic", "contrasts_log10_fvu/spec_ic_minus_dense_ic",
                    label_map("Comparator better")),
            Verdict("primary_verdict/spec_ic_minus_moe_ic", "contrasts_log10_fvu/spec_ic_minus_moe_ic",
                    label_map("Comparator better")),
        ),
    ),
    "A9": Amendment(
        name="A9", subdir="a9_finetune",
        records=tuple(f"a9_finetune/seed{{seed}}_{arm}_ft.json" for arm in ("dense", "moe", "spec")),
        verdicts=(
            Verdict("primary_verdict/spec_ft_minus_dense_ft", "contrasts_log10_fvu/spec_ft_minus_dense_ft",
                    label_map("Comparator better")),
            Verdict("primary_verdict/spec_ft_minus_moe_ft", "contrasts_log10_fvu/spec_ft_minus_moe_ft",
                    label_map("Comparator better")),
        ),
    ),
    "A10": Amendment(
        name="A10", subdir="a10_plugin",
        records=tuple(f"a10_plugin/seed{{seed}}_{arm}.json"
                      for arm in ("dense_gated", "dense_naive", "dense_replay5", "spec_plug", "start")),
        verdicts=(
            Verdict("primary_verdict/spec_plug_minus_dense_gated", "contrasts_mixed_log10_fvu/spec_plug_minus_dense_gated",
                    label_map("Comparator better")),
            Verdict("primary_verdict/spec_plug_minus_dense_replay5", "contrasts_mixed_log10_fvu/spec_plug_minus_dense_replay5",
                    label_map("Comparator better")),
        ),
    ),
    "A11": Amendment(
        name="A11", subdir="a11_auto",
        records=("a11_auto/seed{seed}.json",) + tuple(
            f"a11_auto/seed{{seed}}_op{op}_w{width}.json" for op in A11_OPS for width in A11_GRID),
        verdicts=(Verdict("paired/spec_auto_minus_dense_joint/verdicts",
                          "paired/spec_auto_minus_dense_joint/per_depth", label_map("Dense better"),
                          depths=("2", "8"), label_key="label", raw_key="raw"),),
        record_values={
            "paired/spec_auto_minus_dense_joint/per_depth/{depth}": _a11_diff("dense_joint"),
            "paired/spec_auto_minus_spec_alloc/per_depth/{depth}": _a11_diff("spec_alloc"),
            "paired/spec_auto_minus_moe_top1/per_depth/{depth}": _a11_diff("moe_top1"),
        },
        checks=(_a11_allocation_rows,),
    ),
}


# ---------------------------------------------------------------------------
# Audit machinery
# ---------------------------------------------------------------------------

@dataclass
class Row:
    amendment: str
    contrast: str
    depth: str
    stored: str
    recomputed: str
    status: str            # OK | FAIL
    detail: str = ""


@dataclass
class Report:
    rows: list[Row] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def failures(self) -> list[Row]:
        return [r for r in self.rows if r.status != "OK"]


def flatten_stats(obj: Any, prefix: tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    """Every dict holding ``per_seed`` and ``p_one_sided`` (a paired contrast), keyed by slash path."""
    out: dict[str, dict[str, Any]] = {}
    if isinstance(obj, dict):
        if "per_seed" in obj and "p_one_sided" in obj:
            out["/".join(prefix)] = obj
            return out
        for key, value in obj.items():
            out.update(flatten_stats(value, prefix + (str(key),)))
    return out


def split_depth(flat_key: str) -> tuple[str, str]:
    head, _, tail = flat_key.rpartition("/")
    if tail.isdigit() and head:
        return head, tail
    return flat_key, "-"


def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= TOL


def compare_stats(stored: Mapping[str, Any], rec: Mapping[str, Any]) -> list[str]:
    bad: list[str] = []
    if stored.get("n") != rec["n"]:
        bad.append("n")
    for key in ("mean", "sd", "p_one_sided", "t_stat"):
        if not _close(stored.get(key), rec.get(key)):
            bad.append(key)
    s_ci, r_ci = stored.get("ci90"), rec.get("ci90")
    if s_ci is None or r_ci is None:
        if not (s_ci is None and r_ci is None):
            bad.append("ci90")
    elif len(s_ci) != 2 or not _close(s_ci[0], r_ci[0]) or not _close(s_ci[1], r_ci[1]):
        bad.append("ci90")
    return bad


def _fmt_stats(mean: Any, p: Any) -> str:
    m = "None" if mean is None else f"{float(mean):.6f}"
    q = "None" if p is None else f"{float(p):.3g}"
    return f"mean={m} p={q}"


def _ckpt_relpath(value: str) -> str | None:
    """Relative path under checkpoints/ for a path string, or None if it is not inside the store."""
    p = value.replace("\\", "/")
    if p.startswith("checkpoints/"):
        rel = p[len("checkpoints/"):]
    elif "/checkpoints/" in p:
        rel = p.split("/checkpoints/", 1)[1]
    else:
        return None
    parts = rel.split("/")
    if not rel or rel.startswith("/") or ".." in parts:
        return None
    return rel


def iter_checkpoint_refs(obj: Any):
    """Yield (path_key, path_value, sha256) for each ``*_path``/``*_sha256`` pair inside a JSON value.

    Yields with sha256=None for a path that has no sibling digest (counted, not verified).
    """
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str) and key.endswith("_path") and "checkpoints/" in value:
                sibling = key[: -len("_path")] + "_sha256"
                digest = obj.get(sibling)
                yield key, value, (digest if isinstance(digest, str) else None)
            yield from iter_checkpoint_refs(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from iter_checkpoint_refs(item)


def audit_amendment(results: Path, amend: Amendment, eval_mod, report: Report) -> None:
    summary_path = results / amend.subdir / "summary.json"
    if not summary_path.is_file():
        report.rows.append(Row(amend.name, "summary.json", "-", "missing", "-", "FAIL", str(summary_path)))
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    flat = flatten_stats(summary)
    seeds = [int(s) for s in summary.get("seeds", [])]

    # 3a. per-seed records exist
    if amend.records:
        expected = [tmpl.format(seed=s) for tmpl in amend.records for s in seeds]
        missing = [rel for rel in expected if not (results / rel).is_file()]
        report.rows.append(Row(
            amend.name, "per-seed records", "-", f"{len(expected)} expected", f"{len(expected) - len(missing)} found",
            "FAIL" if missing else "OK", ("missing: " + ", ".join(missing[:10])) if missing else ""))

    # 1. recompute every paired contrast from its stored per-seed values
    recomputed: dict[str, dict[str, Any]] = {}
    for key in flat:
        stored = flat[key]
        rec = eval_mod.paired_stats([float(v) for v in stored["per_seed"]])
        recomputed[key] = rec
        contrast, depth = split_depth(key)
        mismatches = compare_stats(stored, rec)
        report.rows.append(Row(
            amend.name, contrast, depth,
            _fmt_stats(stored.get("mean"), stored.get("p_one_sided")),
            _fmt_stats(rec.get("mean"), rec.get("p_one_sided")),
            "FAIL" if mismatches else "OK",
            ("mismatch: " + ",".join(mismatches)) if mismatches else ""))

    # 2. verdicts
    for verdict in amend.verdicts:
        stored_map = None
        if verdict.stored is not None:
            node: Any = summary
            for part in verdict.stored.split("/"):
                node = node.get(part) if isinstance(node, dict) else None
            stored_map = node if isinstance(node, dict) else None
            if stored_map is None:
                report.rows.append(Row(amend.name, verdict.contrast, "-", f"no '{verdict.stored}'", "-", "FAIL",
                                       "stored verdict section missing"))
                continue
            if set(stored_map) != set(verdict.depths):
                report.rows.append(Row(amend.name, verdict.contrast, "-", f"depths {sorted(stored_map)}",
                                       f"expected {list(verdict.depths)}", "FAIL", "stored verdict depths differ"))
        for depth in verdict.depths:
            key = f"{verdict.contrast}/{depth}"
            if key not in recomputed:
                report.rows.append(Row(amend.name, verdict.contrast, depth, "-", "-", "FAIL", "contrast not found"))
                continue
            rec = recomputed[key]
            raw = a2_rule(rec["mean"], rec["ci90"], rec["p_one_sided"])
            expected_label = verdict.labels[raw] if verdict.labels is not None else raw
            stats_bad = compare_stats(flat[key], rec)
            if stored_map is None:
                report.rows.append(Row(
                    amend.name, verdict.contrast, depth, "(not stored)",
                    f"{_fmt_stats(rec['mean'], rec['p_one_sided'])} | {expected_label}",
                    "FAIL" if stats_bad else "OK", ("stats mismatch: " + ",".join(stats_bad)) if stats_bad else ""))
                continue
            entry = stored_map.get(depth)
            if entry is None:
                report.rows.append(Row(amend.name, verdict.contrast, depth, "missing", expected_label, "FAIL",
                                       "no stored verdict at this depth"))
                continue
            if isinstance(entry, str):
                stored_label, stored_raw = entry, None
            else:
                stored_label, stored_raw = entry.get(verdict.label_key), entry.get(verdict.raw_key)
            problems = list(stats_bad)
            if stored_label != expected_label:
                problems.append(f"label {stored_label!r} != {expected_label!r}")
            if stored_raw is not None and stored_raw != raw:
                problems.append(f"raw {stored_raw!r} != {raw!r}")
            report.rows.append(Row(
                amend.name, verdict.contrast, depth,
                f"{_fmt_stats(flat[key].get('mean'), flat[key].get('p_one_sided'))} | {stored_label}",
                f"{_fmt_stats(rec['mean'], rec['p_one_sided'])} | {expected_label}",
                "FAIL" if problems else "OK", "; ".join(problems)))

    # 3b. record-level re-derivation of per-seed paired differences
    for template, func in amend.record_values.items():
        for depth in DEPTHS:
            key = template.format(depth=depth)
            if key not in flat:
                report.rows.append(Row(amend.name, template.format(depth="*"), depth, "-", "-", "FAIL",
                                       "contrast not found in summary"))
                continue
            stored_vals = [float(v) for v in flat[key]["per_seed"]]
            try:
                derived = [func(results, s, depth) for s in seeds]
            except (OSError, KeyError, ValueError) as exc:
                report.rows.append(Row(amend.name, template.format(depth="*"), depth,
                                       f"{len(stored_vals)} per-seed", "-", "FAIL", f"record read error: {exc}"))
                continue
            if len(derived) != len(stored_vals):
                report.rows.append(Row(amend.name, template.format(depth="*"), depth,
                                       f"{len(stored_vals)} per-seed", f"{len(derived)} from records", "FAIL",
                                       "length differs"))
                continue
            worst = max((abs(a - b) for a, b in zip(stored_vals, derived)), default=0.0)
            ok = worst <= TOL
            report.rows.append(Row(amend.name, template.format(depth="*"), depth,
                                   f"{len(stored_vals)} per-seed", f"{len(derived)} from records",
                                   "OK" if ok else "FAIL", "" if ok else f"max |diff|={worst:.3g}"))

    # 4. amendment-specific re-derivations (e.g. A11 allocations from cell records)
    for check in amend.checks:
        report.rows.extend(check(results, summary, seeds))


def audit_checkpoints(results: Path, manifest_path: Path | None, report: Report) -> None:
    if manifest_path is None or not Path(manifest_path).is_file():
        report.warnings.append(f"checkpoint digest check skipped: no manifest at {manifest_path}")
        return
    manifest = cm.load_manifest(Path(manifest_path))
    if not cm.listing_sha256(manifest["files"]) == manifest.get("listing_sha256"):
        report.rows.append(Row("manifest", "listing_sha256", "-", "stored", "recomputed", "FAIL",
                               "manifest listing does not match its entries"))
    index = {f["path"]: f["sha256"] for f in manifest["files"]}
    refs: collections.Counter[str] = collections.Counter()
    bad: dict[str, list[str]] = collections.defaultdict(list)
    unpaired = 0
    for path in sorted(results.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        group = path.relative_to(results).parts[0] if len(path.relative_to(results).parts) > 1 else "(root)"
        for key, value, digest in iter_checkpoint_refs(data):
            rel = _ckpt_relpath(value)
            if rel is None:
                continue
            if digest is None:
                unpaired += 1
                continue
            refs[group] += 1
            if rel not in index:
                bad[group].append(f"{path.name}:{key} not in manifest ({rel})")
            elif index[rel] != digest:
                bad[group].append(f"{path.name}:{key} sha256 differs ({rel})")
    for group in sorted(refs):
        n_bad = len(bad[group])
        report.rows.append(Row(group, "checkpoint sha256 refs", "-", f"{refs[group]} refs",
                               f"{refs[group] - n_bad} match manifest", "FAIL" if n_bad else "OK",
                               "; ".join(bad[group][:5]) if n_bad else ""))
    if unpaired:
        report.warnings.append(f"{unpaired} checkpoint path reference(s) carry no sha256 and were not verified")


def audit(results: Path = RESULTS, registry: Mapping[str, Amendment] | None = None,
          manifest_path: Path | None = MANIFEST) -> Report:
    registry = REGISTRY if registry is None else registry
    eval_mod = _load_eval_module()
    report = Report()
    for amend in registry.values():
        audit_amendment(Path(results), amend, eval_mod, report)
    audit_checkpoints(Path(results), manifest_path, report)
    return report


def format_table(rows: Sequence[Row]) -> str:
    headers = ("AMENDMENT", "CONTRAST", "DEPTH", "STORED", "RECOMPUTED", "STATUS")
    data = [(r.amendment, r.contrast, r.depth, r.stored, r.recomputed, r.status) for r in rows]
    widths = [max(len(h), *(len(d[i]) for d in data)) if data else len(h) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    out = [line, "  ".join("-" * w for w in widths)]
    for d in data:
        out.append("  ".join(v.ljust(w) for v, w in zip(d, widths)))
    for r in rows:
        if r.status != "OK" and r.detail:
            out.append(f"  FAIL {r.amendment} {r.contrast} depth={r.depth}: {r.detail}")
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline consistency audit of committed results (no training).")
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--manifest", type=Path, default=MANIFEST, help="checkpoint manifest; skipped if absent")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = audit(args.results, REGISTRY, args.manifest)
    print(format_table(report.rows))
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    failures = report.failures
    print(f"\n{len(report.rows)} checks, {len(failures)} FAIL")
    if failures:
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
