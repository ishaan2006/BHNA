#!/usr/bin/env python3
"""Generate focused findings tables and a depth figure for the paper.

Reads the committed summary JSON files under the results directory, plus the
per-seed A8 and A9 JSON files (used only for op-collapse counts), and writes into
the output directory:

  findings_verdicts.tex     every preregistered primary verdict, A1-A11
  findings_chain.tex        chain log10 FVU by method (seeds 0-4) with active units
  findings_late_op.tex      A3 late-operation arms (old-op and chain depth 2/8)
  findings_replication.tex  A7 confirmatory seeds 5-9, pooled 0-9, Phase 1 gates
  findings_incontext.tex    A8 (frozen back ends) and A9 (fine-tuned back ends)
                            in-context operation inference by arm, seeds 0-9,
                            plus A9 minus A8 fine-tuning effect at depths 2 and 8
  findings_plugin.tex       A10 plug-in of new operation 7 by arm, seeds 0-9:
                            new-op R2, mixed-chain log10 FVU, and retention change
                            versus the starting model
  findings_auto.tex         A11 automatic width allocation, seeds 0-9: width-choice
                            counts per op beside the A4 hand widths, and the spec_auto
                            contrasts (dense_joint, spec_alloc, moe_top1) at depths 2 and 8
  findings_depth.pdf        mean chain log10 FVU vs depth with sd error bars

Sign convention: every Delta is (first-named arm) minus (comparator) in
log10 FVU, so a negative Delta favours the first-named arm.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import NamedTuple, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEPTHS = (2, 3, 4, 6, 8)
PRIMARY_DEPTHS = (2, 8)
MARGIN = 0.1
ALPHA = 0.05
SPECIALISTS_BETTER = "Specialists better"
MINUS = "$-$"
PM = "$\\pm$"

SOURCE_FILES = {
    "phase1_0_4": "phase1_general_summary.json",
    "phase1_5_9": "rep/phase1/phase1_general_summary.json",
    "a1": "a1_chain/summary.json",
    "a2": "a2_dense/summary.json",
    "a3": "a3_late_op/summary.json",
    "a4": "a4_eval/summary.json",
    "a5": "a5_eval/summary.json",
    "a6": "a6_routing/summary.json",
    "rep": "rep/summary.json",
    "a8": "a8_incontext/summary.json",
    "a9": "a9_finetune/summary.json",
    "a10": "a10_plugin/summary.json",
    "a11": "a11_auto/summary.json",
}

# Per-seed A8 and A9 files. Only op_accuracy_mean is read, to count collapsed seeds.
A8_ARMS = ("spec_ic", "dense_ic", "moe_ic")
A8_SEED_FILE = "a8_incontext/seed{seed}_{arm}.json"
A9_ARMS = ("spec_ft", "dense_ft", "moe_ft")
A9_SEED_FILE = "a9_finetune/seed{seed}_{arm}.json"
SEEDS = tuple(range(10))
COLLAPSE_THRESHOLD = 0.95

# A11 automatic allocation: width grid, ops, the hand-chosen A4 widths per op (PREREG A4:
# ops 0-3 at 20, ops 4-5 at 80; shown for comparison only) and the three contrasts.
A11_WIDTHS: tuple[int, ...] = (10, 20, 40, 60, 80)
A11_OPS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
A4_HAND_WIDTHS: dict[int, int] = {0: 20, 1: 20, 2: 20, 3: 20, 4: 80, 5: 80}
A11_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("spec_auto_minus_dense_joint", "dense_joint"),
    ("spec_auto_minus_spec_alloc", "spec_alloc"),
    ("spec_auto_minus_moe_top1", "moe_top1"),
)

# Active units per input where the summaries do not record them. Values are the
# assignment's documented widths; A4 values match PREREG A4 (op0-3 / op4-5).
ACTIVE_UNITS_DOCUMENTED = {
    "phase1": "160",
    "e2_spec": "152",
    "dense": "400",
    "gated": "360/400",
    "a4_spec": "132/192",
}

_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def ltx(text: object) -> str:
    """Escape LaTeX special characters in plain text."""
    return "".join(_SPECIALS.get(ch, ch) for ch in str(text))


def rr(text: str) -> str:
    """Left-align wrapped (p-column) text. The braces scope \\raggedright to one cell."""
    return "{\\raggedright " + text + "}"


def num(x: float) -> str:
    """Three-decimal number with a math minus sign."""
    return f"{x:.3f}".replace("-", MINUS)


def ci_cell(ci: Sequence[float]) -> str:
    return f"[{num(ci[0])}, {num(ci[1])}]"


def p_cell(p: float) -> str:
    """One-sided p: 1 significant figure in scientific notation below 0.001."""
    if p < 0.001:
        mantissa, exponent = f"{p:.0e}".split("e")
        return f"${mantissa}\\times10^{{{int(exponent)}}}$"
    return f"{p:.3f}"


def ms_cell(mean: float | None, sd: float | None) -> str:
    if mean is None:
        return "--"
    if sd is None:
        return num(mean)
    return f"{num(mean)} {PM} {sd:.3f}"


def r2_cell(mean: float, sd: float) -> str:
    """R^2 to four decimals, since three decimals cannot separate the arms near 1."""
    return f"{mean:.4f} {PM} {sd:.4f}"


def diff(first: str, second: str) -> str:
    return f"{ltx(first)} {MINUS} {ltx(second)}"


def p_toward_mean(mean: float, p_lower: float) -> float:
    """One-sided p in the direction of the observed mean sign."""
    return p_lower if mean < 0 else 1.0 - p_lower


def descriptive_verdict(mean: float, ci: Sequence[float], p_lower: float) -> str:
    """A2 thresholds applied to the A1 contrast (specialist minus Phase1-chain)."""
    if mean <= -MARGIN and p_lower < ALPHA:
        return SPECIALISTS_BETTER
    if -MARGIN <= ci[0] and ci[1] <= MARGIN:
        return "Equivalent"
    if mean >= MARGIN and (1.0 - p_lower) < ALPHA:
        return "Phase1-chain better"
    return "Inconclusive"


def _sample_sd(xs: Sequence[float]) -> float | None:
    return statistics.stdev(xs) if len(xs) > 1 else None


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


# ---------------------------------------------------------------------------
# Source loading
# ---------------------------------------------------------------------------

def load_sources(results_dir: Path) -> dict:
    """Load the committed summary JSON files. Nothing else is read."""
    root = Path(results_dir)
    sources = {}
    for key, rel in SOURCE_FILES.items():
        with (root / rel).open() as fh:
            sources[key] = json.load(fh)
    return sources


# ---------------------------------------------------------------------------
# Verdicts (all amendments)
# ---------------------------------------------------------------------------

class VerdictRow(NamedTuple):
    amendment: str
    contrast: str
    depth: int
    mean: float
    ci: Sequence[float]
    p: float
    verdict: str


def verdict_rows(src: dict) -> list[VerdictRow]:
    rows: list[VerdictRow] = []

    # A1 (secondary contrast, descriptive): specialist chain minus Phase1 chain.
    a1 = src["a1"]["paired_specialist_minus_phase1_chain"]
    for d in PRIMARY_DEPTHS:
        x = a1[str(d)]["log10_fvu"]
        rows.append(VerdictRow(
            f"A1 (specialist {MINUS} Phase1-chain)",
            "chain log10 FVU, seeds 0--4 (secondary)",
            d, x["mean"], x["ci90"],
            p_toward_mean(x["mean"], x["p_one_sided"]),
            descriptive_verdict(x["mean"], x["ci90"], x["p_one_sided"]) + " (descriptive)",
        ))

    # A2: specialist chain minus dense chain.
    for d in PRIMARY_DEPTHS:
        v = src["a2"]["verdict"][str(d)]
        rows.append(VerdictRow(
            "A2", diff("specialist_chain", "dense_chain"), d, v["mean"], v["ci90"],
            p_toward_mean(v["mean"], v["p_one_sided_mean_lt_0"]), v["verdict"],
        ))

    # A3: specialists minus replay-5 on chains.
    for d in PRIMARY_DEPTHS:
        v = src["a3"]["verdict"][str(d)]
        rows.append(VerdictRow(
            "A3", diff("spec", "replay5") + ", chain", d, v["mean"], v["ci90"],
            p_toward_mean(v["mean"], v["p_one_sided_mean_lt_0"]), v["verdict"],
        ))

    # A4: spec_alloc minus dense_joint (primary).
    c4 = src["a4"]["contrasts"]["spec_alloc_minus_dense_joint"]["depths"]
    for d in PRIMARY_DEPTHS:
        x = c4[str(d)]
        rows.append(VerdictRow(
            "A4", diff("spec_alloc", "dense_joint"), d, x["mean"], x["ci90"],
            p_toward_mean(x["mean"], x["p_one_sided"]),
            src["a4"]["primary_verdict"][str(d)]["verdict"],
        ))

    # A5: spec_alloc minus dense_best.
    for d in PRIMARY_DEPTHS:
        v = src["a5"]["verdict"][str(d)]
        rows.append(VerdictRow(
            "A5", diff("spec_alloc", "dense_best"), d, v["mean"], v["ci90"],
            p_toward_mean(v["mean"], v["p_one_sided"]), v["verdict"],
        ))

    # A6: spec_alloc minus moe_top1 (primary).
    c6 = src["a6"]["contrasts"]["spec_alloc_minus_moe_top1"]
    for d in PRIMARY_DEPTHS:
        x = c6[str(d)]
        rows.append(VerdictRow(
            "A6", diff("spec_alloc", "moe_top1"), d, x["mean"], x["ci90"],
            p_toward_mean(x["mean"], x["p_one_sided"]),
            src["a6"]["primary_verdict"][str(d)],
        ))

    # A7: confirmatory replication on seeds 5-9, both primary contrasts.
    primary = src["rep"]["primary"]
    for name, label in (
        ("spec_alloc_minus_dense_joint", diff("spec_alloc", "dense_joint")),
        ("spec_alloc_minus_moe_top1", diff("spec_alloc", "moe_top1")),
    ):
        for d in PRIMARY_DEPTHS:
            x = primary["contrasts"][name][str(d)]
            rows.append(VerdictRow(
                "A7 (seeds 5--9)", label + " (seeds 5--9)", d, x["mean"], x["ci90"],
                p_toward_mean(x["mean"], x["p_one_sided"]),
                primary["verdicts"][name][str(d)],
            ))

    # A8: in-context operation inference, both primary contrasts, seeds 0-9.
    a8 = src["a8"]
    for name, label in (
        ("spec_ic_minus_dense_ic", diff("spec_ic", "dense_ic")),
        ("spec_ic_minus_moe_ic", diff("spec_ic", "moe_ic")),
    ):
        for d in PRIMARY_DEPTHS:
            x = a8["contrasts_log10_fvu"][name][str(d)]
            rows.append(VerdictRow(
                "A8 (seeds 0--9)", label, d, x["mean"], x["ci90"],
                p_toward_mean(x["mean"], x["p_one_sided"]),
                a8["primary_verdict"][name][str(d)]["verdict"],
            ))

    # A9: jointly fine-tuned in-context back ends, both primary contrasts, seeds 0-9.
    a9 = src["a9"]
    for name, label in (
        ("spec_ft_minus_dense_ft", diff("spec_ft", "dense_ft")),
        ("spec_ft_minus_moe_ft", diff("spec_ft", "moe_ft")),
    ):
        for d in PRIMARY_DEPTHS:
            x = a9["contrasts_log10_fvu"][name][str(d)]
            rows.append(VerdictRow(
                "A9 (seeds 0--9)", label, d, x["mean"], x["ci90"],
                p_toward_mean(x["mean"], x["p_one_sided"]),
                a9["primary_verdict"][name][str(d)]["verdict"],
            ))

    # A10: plug-in of new operation 7, spec_plug minus each dense comparator, mixed chains.
    # The summary stores only the lower-tail p, so the upper tail is 1 - p (see p_toward_mean).
    a10 = src["a10"]
    _check_a10(a10)
    for name, label in (
        ("spec_plug_minus_dense_replay5", diff("spec_plug", "dense_replay5")),
        ("spec_plug_minus_dense_gated", diff("spec_plug", "dense_gated")),
    ):
        for d in PRIMARY_DEPTHS:
            x = a10["contrasts_mixed_log10_fvu"][name][str(d)]
            rows.append(VerdictRow(
                "A10 (seeds 0--9)", label, d, x["mean"], x["ci90"],
                p_toward_mean(x["mean"], x["p_one_sided"]),
                a10["primary_verdict"][name][str(d)]["verdict"],
            ))

    # A11: spec_auto minus dense_joint (primary), seeds 0-9, automatic validation-only widths.
    a11 = src["a11"]
    _check_a11(a11)
    c11 = a11["paired"]["spec_auto_minus_dense_joint"]
    for d in PRIMARY_DEPTHS:
        x = c11["per_depth"][str(d)]
        rows.append(VerdictRow(
            "A11 (seeds 0--9)", diff("spec_auto", "dense_joint"), d, x["mean"], x["ci90"],
            p_toward_mean(x["mean"], x["p_one_sided"]),
            c11["verdicts"][str(d)]["label"],
        ))
    return rows


def render_verdicts(rows: Sequence[VerdictRow]) -> str:
    header = ("Amendment & Contrast & Depth & Mean $\\Delta$ log10 FVU & 90\\% CI "
              "& One-sided $p$ & Verdict \\\\ \\hline")
    lines = [
        "% Generated by paper/generate_findings.py. Do not edit by hand.",
        "\\noindent Primary verdicts at depths 2 and 8, paired across seeds. "
        "$\\Delta$ is first-named arm minus comparator in log10 FVU, so negative favours "
        "the first-named arm. One-sided $p$ is in the direction of the observed mean. "
        "A1 is a secondary contrast; its verdict is descriptive and uses the A2 rule.\\par",
        "{\\footnotesize\\setlength{\\tabcolsep}{2pt}",
        "\\begin{longtable}{p{0.16\\textwidth}p{0.20\\textwidth}p{0.06\\textwidth}"
        "p{0.12\\textwidth}p{0.15\\textwidth}p{0.09\\textwidth}p{0.16\\textwidth}}",
        "\\hline",
        header,
        "\\endfirsthead",
        header,
        "\\endhead",
        "\\hline \\multicolumn{7}{r}{continued on next page} \\\\",
        "\\endfoot",
        "\\hline",
        "\\endlastfoot",
    ]
    for r in rows:
        lines.append(
            f"{rr(r.amendment)} & {rr(r.contrast)} & {r.depth} "
            f"& {num(r.mean)} & {ci_cell(r.ci)} "
            f"& {p_cell(r.p)} & {rr(ltx(r.verdict))} \\\\ \\hline"
        )
    lines += ["\\end{longtable}", "}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Chain table and depth figure
# ---------------------------------------------------------------------------

class ChainSeries(NamedTuple):
    label: str
    means: dict[int, float]
    sds: dict[int, float]
    active: str


def chain_series(src: dict) -> list[ChainSeries]:
    """Chain log10 FVU mean and sd across seeds 0-4, in table row order."""
    def from_arm(arm_depths: dict, field: str | None = None):
        means, sds = {}, {}
        for d in DEPTHS:
            x = arm_depths[str(d)]
            if field is not None:
                x = x[field]
            means[d], sds[d] = x["mean"], x["sd"]
        return means, sds

    a1_arms = src["a1"]["arms"]
    a6_arms = src["a6"]["arms"]
    a2_desc = src["a2"]["descriptive"]
    a3_desc = src["a3"]["descriptive"]
    a4_spec = src["a4"]["spec_alloc"]["depths"]

    series = []
    m, s = from_arm(a1_arms["phase1_direct"]["depths"], "log10_fvu")
    series.append(ChainSeries("Phase 1 direct", m, s, ACTIVE_UNITS_DOCUMENTED["phase1"]))
    m, s = from_arm(a1_arms["phase1_chain"]["depths"], "log10_fvu")
    series.append(ChainSeries("Phase 1 chain", m, s, ACTIVE_UNITS_DOCUMENTED["phase1"]))
    m, s = from_arm(a1_arms["specialist_chain"]["depths"], "log10_fvu")
    series.append(ChainSeries("E2 specialists", m, s, ACTIVE_UNITS_DOCUMENTED["e2_spec"]))
    m, s = from_arm(a2_desc["dense_chain"])
    series.append(ChainSeries("Dense (A2)", m, s, ACTIVE_UNITS_DOCUMENTED["dense"]))
    m, s = from_arm(a3_desc["gated"]["chains"])
    series.append(ChainSeries("Gated dense (A3)", m, s, ACTIVE_UNITS_DOCUMENTED["gated"]))
    m, s = from_arm(a6_arms["moe_top1"]["depths"])
    series.append(ChainSeries("MoE top-1", m, s, str(a6_arms["moe_top1"]["active_units"])))
    m, s = from_arm(a6_arms["moe_top2"]["depths"])
    series.append(ChainSeries("MoE top-2", m, s, str(a6_arms["moe_top2"]["active_units"])))
    m, s = from_arm(a6_arms["fusion_e2"]["depths"])
    series.append(ChainSeries(
        "Fusion E2 (6 specialists)", m, s, str(a6_arms["fusion_e2"]["active_units"])))
    m, s = from_arm(a4_spec)
    series.append(ChainSeries("Specialists (A4 widths)", m, s, ACTIVE_UNITS_DOCUMENTED["a4_spec"]))
    return series


def render_chain(series: Sequence[ChainSeries]) -> str:
    lines = [
        "% Generated by paper/generate_findings.py. Do not edit by hand.",
        "\\noindent Chain log10 FVU, mean $\\pm$ sample sd across seeds 0--4 (5 seeds). "
        "Active units are per input; two values are op 0--3 / op 4--5.\\par",
        "\\begin{center}",
        "{\\small",
        "\\begin{tabular}{lrrrrrl}",
        "\\hline",
        "Method & $d{=}2$ & $d{=}3$ & $d{=}4$ & $d{=}6$ & $d{=}8$ & Active units \\\\ \\hline",
    ]
    for row in series:
        cells = [ms_cell(row.means[d], row.sds[d]) for d in DEPTHS]
        lines.append(f"{ltx(row.label)} & " + " & ".join(cells) + f" & {ltx(row.active)} \\\\ \\hline")
    lines += ["\\end{tabular}", "}", "\\end{center}"]
    return "\n".join(lines) + "\n"


def write_depth_figure(path: Path, series: Sequence[ChainSeries]) -> None:
    keep = {"Phase 1 chain", "Dense (A2)", "MoE top-1", "E2 specialists", "Specialists (A4 widths)"}
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for row in series:
        if row.label not in keep:
            continue
        ax.errorbar(
            DEPTHS,
            [row.means[d] for d in DEPTHS],
            yerr=[row.sds[d] for d in DEPTHS],
            marker="o",
            capsize=3,
            label=row.label,
        )
    ax.set_xlabel("Chain depth $d$")
    ax.set_ylabel("Mean chain $\\log_{10}$ FVU (seeds 0--4, $\\pm$ sd)")
    ax.set_xticks(list(DEPTHS))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
# A3 late operation
# ---------------------------------------------------------------------------

LATE_OP_ARMS = (
    ("dense_A", "dense\\_A (stage 1 only)"),
    ("dense_joint", "dense\\_joint"),
    ("naive_all", "naive\\_all"),
    ("naive_new", "naive\\_new"),
    ("replay1", "replay1"),
    ("replay5", "replay5"),
    ("ewc", "EWC"),
    ("gated", "gated"),
    ("spec", "spec"),
)


def render_late_op(src: dict) -> str:
    desc = src["a3"]["descriptive"]
    lines = [
        "% Generated by paper/generate_findings.py. Do not edit by hand.",
        "\\noindent Old-op mean: mean atomic log10 FVU over ops 0--4 after the late operation, "
        "mean $\\pm$ sample sd across seeds 0--4. Chain columns are chain log10 FVU at depth "
        "2 and 8. \\texttt{dense\\_A} is not trained on chains, so its chain cells are empty.\\par",
        "\\begin{center}",
        "{\\small",
        "\\begin{tabular}{lrrr}",
        "\\hline",
        "Arm & Old-op mean log10 FVU & Chain $d{=}2$ & Chain $d{=}8$ \\\\ \\hline",
    ]
    for key, label in LATE_OP_ARMS:
        arm = desc[key]
        old = arm["old_mean_log10_fvu"]
        chains = arm.get("chains")
        c2 = ms_cell(chains["2"]["mean"], chains["2"]["sd"]) if chains else "--"
        c8 = ms_cell(chains["8"]["mean"], chains["8"]["sd"]) if chains else "--"
        lines.append(f"{label} & {ms_cell(old['mean'], old['sd'])} & {c2} & {c8} \\\\ \\hline")
    lines += ["\\end{tabular}", "}", "\\end{center}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Replication and Phase 1 gates
# ---------------------------------------------------------------------------

REP_CONTRASTS = (
    ("spec_alloc_minus_dense_joint", diff("spec_alloc", "dense_joint")),
    ("spec_alloc_minus_moe_top1", diff("spec_alloc", "moe_top1")),
)


def replication_status(rep: dict) -> tuple[bool, bool]:
    """Return (all four A7 verdicts are Specialists better, summary flag)."""
    verdicts = [
        rep["primary"]["verdicts"][name][str(d)]
        for name, _ in REP_CONTRASTS
        for d in PRIMARY_DEPTHS
    ]
    computed = all(v == SPECIALISTS_BETTER for v in verdicts)
    flag = bool(rep["primary"]["replicated"])
    if computed != flag:
        raise ValueError(
            f"A7 replicated flag ({flag}) disagrees with the stored verdicts ({computed})"
        )
    return flag, computed


def _phase1_rows(phase1: dict, seeds_label: str) -> str:
    per_seed = phase1["per_seed"]
    metrics = ("atomic_r2", "familiar_r2", "heldout_r2", "depth3_r2")
    cells = []
    for metric in metrics:
        xs = [row[metric] for row in per_seed]
        cells.append(ms_cell(_mean(xs), _sample_sd(xs)))
    passed = sum(1 for row in per_seed if row.get("gate_passed") is True)
    return (
        f"{seeds_label} & {len(per_seed)} & " + " & ".join(cells)
        + f" & {passed}/{len(per_seed)} \\\\ \\hline"
    )


def render_replication(src: dict) -> str:
    rep = src["rep"]
    replicated, _ = replication_status(rep)
    status = "replicated" if replicated else "not replicated"
    lines = [
        "% Generated by paper/generate_findings.py. Do not edit by hand.",
        f"\\noindent A7 replication status: {status} (all four primary verdicts are "
        f"{SPECIALISTS_BETTER}; summary flag {'true' if replicated else 'false'}). "
        "Primary A7 contrasts use chain log10 FVU at depths 2 and 8, paired across seeds 5--9. "
        "Pooled rows use seeds 0--9 and are not confirmatory.\\par",
        "\\begin{center}",
        "{\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{p{0.21\\textwidth}p{0.18\\textwidth}p{0.05\\textwidth}p{0.12\\textwidth}"
        "p{0.14\\textwidth}p{0.10\\textwidth}p{0.15\\textwidth}}",
        "\\hline",
        "Scope & Contrast & Depth & Mean $\\Delta$ log10 FVU & 90\\% CI & One-sided $p$ & Verdict \\\\ \\hline",
    ]
    for name, label in REP_CONTRASTS:
        block = rep["primary"]["contrasts"][name]
        for d in PRIMARY_DEPTHS:
            x = block[str(d)]
            lines.append(
                f"{rr('seeds 5--9 (confirmatory)')} & {rr(label)} & {d} & "
                f"{num(x['mean'])} & {ci_cell(x['ci90'])} & "
                f"{p_cell(p_toward_mean(x['mean'], x['p_one_sided']))} & "
                f"{rr(ltx(rep['primary']['verdicts'][name][str(d)]))} \\\\ \\hline"
            )
    for name, label in REP_CONTRASTS:
        block = rep["secondary"]["pooled"]["contrasts"][name]
        for d in PRIMARY_DEPTHS:
            x = block[str(d)]
            lines.append(
                f"{rr('seeds 0--9 (pooled, not confirmatory)')} & {rr(label)} & "
                f"{d} & {num(x['mean'])} & {ci_cell(x['ci90'])} & "
                f"{p_cell(p_toward_mean(x['mean'], x['p_one_sided']))} & "
                f"{rr('pooled, not confirmatory')} \\\\ \\hline"
            )
    lines += [
        "\\end{tabular}",
        "}",
        "\\end{center}",
        "\\noindent Phase 1 gate metrics, mean $\\pm$ sample sd across the five seeds in each group. "
        "Gates passed counts seeds whose Phase 1 calibration gate passed.\\par",
        "\\begin{center}",
        "{\\small",
        "\\begin{tabular}{lrrrrrr}",
        "\\hline",
        "Phase 1 seeds & n & Atomic $R^2$ & Familiar $R^2$ & Held-out $R^2$ & Depth-3 $R^2$ "
        "& Gates passed \\\\ \\hline",
        _phase1_rows(src["phase1_0_4"], "0--4"),
        _phase1_rows(src["phase1_5_9"], "5--9"),
        "\\end{tabular}",
        "}",
        "\\end{center}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# A8 in-context operation inference
# ---------------------------------------------------------------------------

def load_seed_files(results_dir: Path, arms: Sequence[str], seed_file: str) -> dict[str, list[dict]]:
    """Per-seed files for every arm, seeds 0-9, checked against their own labels."""
    root = Path(results_dir)
    out: dict[str, list[dict]] = {}
    for arm in arms:
        rows = []
        for seed in SEEDS:
            with (root / seed_file.format(seed=seed, arm=arm)).open() as fh:
                row = json.load(fh)
            if row.get("arm") != arm or row.get("seed") != seed:
                raise ValueError(f"file for arm {arm} seed {seed} is labelled "
                                 f"{row.get('arm')} seed {row.get('seed')}")
            rows.append(row)
        out[arm] = rows
    return out


def collapse_count(rows: Sequence[dict]) -> int:
    """Seeds whose op-inference accuracy (mean over ops) is below the collapse threshold."""
    return sum(1 for r in rows if r["op_accuracy_mean"] < COLLAPSE_THRESHOLD)


def _check_seed_files(label: str, summary: dict, arms: Sequence[str],
                      seed_files: dict[str, list[dict]]) -> None:
    """Per-seed accuracies must agree with the summary they are reported beside."""
    for arm in arms:
        summary_accs = summary["arms"][arm]["op_accuracy_mean"]["per_seed"]
        file_accs = [r["op_accuracy_mean"] for r in seed_files[arm]]
        if any(abs(x - y) > 1e-9 for x, y in zip(summary_accs, file_accs)):
            raise ValueError(f"{label} {arm}: per-seed files disagree with summary op_accuracy_mean")


def _check_ft_minus_ic(a8: dict, a9: dict) -> None:
    """A9 minus A8 per arm must equal the difference of the two arm depth means it reports."""
    for ft_arm in A9_ARMS:
        ic_arm = ft_arm.replace("_ft", "_ic")
        entry = a9["ft_minus_ic_log10_fvu"][ft_arm]
        if entry.get("a8_arm") != ic_arm:
            raise ValueError(f"A9 {ft_arm}: ft_minus_ic compares against {entry.get('a8_arm')}")
        for d in PRIMARY_DEPTHS:
            expected = a9["arms"][ft_arm]["depths"][str(d)]["mean"] - a8["arms"][ic_arm]["depths"][str(d)]["mean"]
            if abs(entry[str(d)]["mean"] - expected) > 1e-9:
                raise ValueError(f"A9 {ft_arm} depth {d}: ft_minus_ic disagrees with arm means")


def _incontext_arm_row(summary: dict, arm: str, seed_rows: Sequence[dict]) -> str:
    arm_s = summary["arms"][arm]
    chain = [ms_cell(arm_s["depths"][str(d)]["mean"], arm_s["depths"][str(d)]["sd"])
             for d in PRIMARY_DEPTHS]
    cost = summary["cost_of_inference_log10_fvu"][arm]
    cost_cells = [ms_cell(cost[str(d)]["mean"], cost[str(d)]["sd"]) for d in PRIMARY_DEPTHS]
    op_cells = [num(arm_s["op_accuracy_mean"]["mean"]),
                f"{collapse_count(seed_rows)}/{len(seed_rows)}"]
    return f"{ltx(arm)} & " + " & ".join(chain + op_cells + cost_cells) + " \\\\ \\hline"


def _ft_minus_ic_row(a9: dict, arm: str) -> str:
    ft_ic = a9["ft_minus_ic_log10_fvu"][arm]
    cells = [ms_cell(ft_ic[str(d)]["mean"], ft_ic[str(d)]["sd"]) for d in PRIMARY_DEPTHS]
    return f"{ltx(arm)} {MINUS} {ltx(arm.replace('_ft', '_ic'))} & " + " & ".join(cells) + " \\\\ \\hline"


def render_incontext(src: dict, a8_files: dict[str, list[dict]],
                     a9_files: dict[str, list[dict]]) -> str:
    a8, a9 = src["a8"], src["a9"]
    _check_seed_files("A8", a8, A8_ARMS, a8_files)
    _check_seed_files("A9", a9, A9_ARMS, a9_files)
    _check_ft_minus_ic(a8, a9)
    lines = [
        "% Generated by paper/generate_findings.py. Do not edit by hand.",
        "\\noindent In-context operation inference, seeds 0--9. Rows \\texttt{*\\_ic} are A8, "
        "whose back ends are frozen; rows \\texttt{*\\_ft} are A9, whose back ends are fine-tuned "
        "jointly with the inferrer. Chain log10 FVU is mean $\\pm$ sample sd across seeds. "
        "Op acc.\\ is op-inference accuracy averaged over seeds. Collapsed seeds is the number "
        "of seeds whose op accuracy is below 0.95. Cost of inference is the arm minus the same "
        "back end given the true op one-hot (frozen oracle), in log10 FVU, mean $\\pm$ sample "
        "sd.\\par",
        "\\begin{center}",
        "{\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lrrrrrr}",
        "\\hline",
        "Arm & Chain $d{=}2$ & Chain $d{=}8$ & Op acc. & Collapsed seeds "
        "& Cost $d{=}2$ & Cost $d{=}8$ \\\\ \\hline",
    ]
    for arm in A8_ARMS:
        lines.append(_incontext_arm_row(a8, arm, a8_files[arm]))
    for arm in A9_ARMS:
        lines.append(_incontext_arm_row(a9, arm, a9_files[arm]))
    lines += ["\\end{tabular}", "}", "\\end{center}"]
    lines += [
        "\\noindent Fine-tuning effect: chain log10 FVU of the A9 arm minus the same back end "
        "in A8 (ft $-$ ic), mean $\\pm$ sample sd across seeds 0--9 of the paired difference. "
        "Negative values favour fine-tuning. Descriptive, not a preregistered primary contrast.\\par",
        "\\begin{center}",
        "{\\small",
        "\\begin{tabular}{lrr}",
        "\\hline",
        "Contrast & Depth $d{=}2$ & Depth $d{=}8$ \\\\ \\hline",
    ]
    for arm in A9_ARMS:
        lines.append(_ft_minus_ic_row(a9, arm))
    lines += ["\\end{tabular}", "}", "\\end{center}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# A10 plug-in of a new operation
# ---------------------------------------------------------------------------

A10_CONTRASTS = (
    ("spec_plug_minus_dense_replay5", "spec_plug", "dense_replay5"),
    ("spec_plug_minus_dense_gated", "spec_plug", "dense_gated"),
)
A10_ARMS = ("spec_plug", "dense_naive", "dense_replay5", "dense_gated")


def _check_a10(a10: dict) -> None:
    """Each stored primary contrast must equal the difference of the two arm means it names."""
    for name, first, second in A10_CONTRASTS:
        for d in PRIMARY_DEPTHS:
            expected = (
                a10["arms"][first]["mixed_chains"][str(d)]["log10_fvu"]["mean"]
                - a10["arms"][second]["mixed_chains"][str(d)]["log10_fvu"]["mean"]
            )
            stored = a10["contrasts_mixed_log10_fvu"][name][str(d)]["mean"]
            if abs(stored - expected) > 1e-9:
                raise ValueError(f"A10 {name} depth {d}: contrast disagrees with arm means")


def render_plugin(src: dict) -> str:
    a10 = src["a10"]
    lines = [
        "% Generated by paper/generate_findings.py. Do not edit by hand.",
        "\\noindent Amendment A10, new operation 7 (L2-normalization), seeds 0--9. Mixed chains "
        "contain op 7 at least once and are shared across arms; they use depths 2 and 8. "
        "Entries are mean $\\pm$ sample sd across seeds (log10 FVU unless stated). "
        "Each $\\Delta$ is the arm minus its starting model (dense for the dense arms, specialists "
        "for spec\\_plug), so positive is worse retention and 0.000 is unchanged by construction.\\par",
        "\\begin{center}",
        "{\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\hline",
        "Arm & New-op $R^2$ & Mixed $d{=}2$ & Mixed $d{=}8$ & Old-op $\\Delta$ atomic "
        "& Old-only chain $\\Delta$ $d{=}8$ \\\\ \\hline",
    ]
    for arm in A10_ARMS:
        s = a10["arms"][arm]
        mixed = s["mixed_chains"]
        retention = a10["retention_change_vs_start"][arm]
        lines.append(
            f"{ltx(arm)} & {r2_cell(s['op7_r2']['mean'], s['op7_r2']['sd'])} & "
            f"{ms_cell(mixed['2']['log10_fvu']['mean'], mixed['2']['log10_fvu']['sd'])} & "
            f"{ms_cell(mixed['8']['log10_fvu']['mean'], mixed['8']['log10_fvu']['sd'])} & "
            f"{num(retention['old_atomic_mean_log10_fvu']['mean'])} & "
            f"{num(retention['old_chains_log10_fvu']['8']['mean'])} \\\\ \\hline"
        )
    lines += ["\\end{tabular}", "}", "\\end{center}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# A11 automatic width allocation
# ---------------------------------------------------------------------------

def _check_a11(a11: dict) -> None:
    """Stored A11 means equal the mean of their per-seed values; width counts match the allocations."""
    for name, _comparator in A11_CONTRASTS:
        for d in DEPTHS:
            x = a11["paired"][name]["per_depth"][str(d)]
            if abs(x["mean"] - _mean(x["per_seed"])) > 1e-9:
                raise ValueError(f"A11 {name} depth {d}: stored mean disagrees with per-seed values")
    counts = {op: {w: 0 for w in A11_WIDTHS} for op in A11_OPS}
    for alloc in a11["allocations"].values():
        for op, w in alloc["widths"].items():
            counts[int(op)][int(w)] += 1
    stored = {int(op): {int(w): int(n) for w, n in per.items()} for op, per in a11["width_counts"].items()}
    if stored != counts:
        raise ValueError("A11 width_counts disagree with the chosen allocations")


def render_auto(src: dict) -> str:
    a11 = src["a11"]
    _check_a11(a11)
    counts = a11["width_counts"]
    n_seeds = len(a11["allocations"])
    width_header = " & ".join(f"$w{{=}}{w}$" for w in A11_WIDTHS)
    lines = [
        "% Generated by paper/generate_findings.py. Do not edit by hand.",
        f"\\noindent Amendment A11, automatic validation-only width allocation, seeds 0--9. "
        f"Each cell counts how many of the {n_seeds} seeds chose that width for the op, from the grid "
        "$\\{10,20,40,60,80\\}$ under a total budget of 240. The last column is the hand-chosen A4 "
        "width for the same op, shown for comparison.\\par",
        "\\begin{center}",
        "{\\small",
        "\\begin{tabular}{lrrrrrr}",
        "\\hline",
        f"Op & {width_header} & A4 width \\\\ \\hline",
    ]
    for op in A11_OPS:
        per = counts[str(op)]
        cells = " & ".join(str(int(per[str(w)])) for w in A11_WIDTHS)
        lines.append(f"{op} & {cells} & {A4_HAND_WIDTHS[op]} \\\\ \\hline")
    lines += [
        "\\end{tabular}",
        "}",
        "\\end{center}",
        "",
        "\\noindent Contrasts of spec\\_auto against the comparators, seeds 0--9, paired. Each "
        "$\\Delta$ is spec\\_auto minus the comparator in log10 FVU, so negative favours spec\\_auto. "
        "Entries are the mean $\\Delta$ and its 90\\% CI at depths 2 and 8. The dense\\_joint "
        "contrast is the primary A11 contrast.\\par",
        "\\begin{center}",
        "{\\small",
        "\\begin{tabular}{lrrrr}",
        "\\hline",
        "Contrast & $d{=}2$ mean & $d{=}2$ 90\\% CI & $d{=}8$ mean & $d{=}8$ 90\\% CI \\\\ \\hline",
    ]
    for name, comparator in A11_CONTRASTS:
        per = a11["paired"][name]["per_depth"]
        cells = []
        for d in PRIMARY_DEPTHS:
            x = per[str(d)]
            cells.append(f"{num(x['mean'])} & {ci_cell(x['ci90'])}")
        lines.append(f"{diff('spec_auto', comparator)} & " + " & ".join(cells) + " \\\\ \\hline")
    lines += ["\\end{tabular}", "}", "\\end{center}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def write_all(results_dir: Path, output_dir: Path) -> dict[str, Path]:
    src = load_sources(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "verdicts": output_dir / "findings_verdicts.tex",
        "chain": output_dir / "findings_chain.tex",
        "late_op": output_dir / "findings_late_op.tex",
        "replication": output_dir / "findings_replication.tex",
        "incontext": output_dir / "findings_incontext.tex",
        "plugin": output_dir / "findings_plugin.tex",
        "auto": output_dir / "findings_auto.tex",
        "depth": output_dir / "findings_depth.pdf",
    }
    outputs["verdicts"].write_text(render_verdicts(verdict_rows(src)))
    series = chain_series(src)
    outputs["chain"].write_text(render_chain(series))
    outputs["late_op"].write_text(render_late_op(src))
    outputs["replication"].write_text(render_replication(src))
    a8_files = load_seed_files(results_dir, A8_ARMS, A8_SEED_FILE)
    a9_files = load_seed_files(results_dir, A9_ARMS, A9_SEED_FILE)
    outputs["incontext"].write_text(render_incontext(src, a8_files, a9_files))
    outputs["plugin"].write_text(render_plugin(src))
    outputs["auto"].write_text(render_auto(src))
    write_depth_figure(outputs["depth"], series)
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate paper findings tables and depth figure.")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--output-dir", type=Path, default=Path("paper/generated"))
    args = ap.parse_args(argv)
    outputs = write_all(args.results_dir, args.output_dir)
    for path in outputs.values():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
