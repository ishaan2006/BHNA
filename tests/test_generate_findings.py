"""Tests for paper/generate_findings.py."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "paper" / "generate_findings.py"
RESULTS = ROOT / "results"
PDFLATEX_FALLBACK = Path("/Library/TeX/texbin/pdflatex")

TABLES = (
    "findings_verdicts.tex",
    "findings_chain.tex",
    "findings_late_op.tex",
    "findings_replication.tex",
    "findings_incontext.tex",
    "findings_plugin.tex",
    "findings_auto.tex",
)
OUTPUTS = TABLES + ("findings_depth.pdf",)


def _load_mod():
    spec = importlib.util.spec_from_file_location("generate_findings_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pdflatex() -> str | None:
    found = shutil.which("pdflatex")
    if found:
        return found
    if PDFLATEX_FALLBACK.exists():
        return str(PDFLATEX_FALLBACK)
    return None


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("findings")
    _load_mod().main(["--results-dir", str(RESULTS), "--output-dir", str(out)])
    return out


def _normalize(line: str) -> str:
    """Drop the per-cell \\raggedright wrapper braces so rows read as plain text."""
    return line.replace("{\\raggedright ", "").replace("}", "")


def _lines_starting(text: str, prefix: str) -> list[str]:
    return [line for line in map(_normalize, text.splitlines()) if line.startswith(prefix)]


# ---------------------------------------------------------------------------
# End-to-end on the real results
# ---------------------------------------------------------------------------

def test_all_outputs_written(generated: Path) -> None:
    for name in OUTPUTS:
        path = generated / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name


def test_depth_figure_is_pdf(generated: Path) -> None:
    assert (generated / "findings_depth.pdf").read_bytes().startswith(b"%PDF")


def test_verdicts_have_every_amendment_and_row_count(generated: Path) -> None:
    text = (generated / "findings_verdicts.tex").read_text()
    for label in (
        "A1 (specialist $-$ Phase1-chain)", "A2", "A3", "A4", "A5", "A6",
        "A7 (seeds 5--9)", "A8 (seeds 0--9)", "A9 (seeds 0--9)", "A10 (seeds 0--9)",
        "A11 (seeds 0--9)",
    ):
        assert label in text, label
    rows = [
        line
        for line in map(_normalize, text.splitlines())
        if re.match(r"^A\d", line) and "\\\\ \\hline" in line
    ]
    # A1, A2, A3, A4, A5, A6: 2 depths each; A7, A8, A9 and A10: 2 contrasts x 2 depths; A11: 2 depths.
    assert len(rows) == 6 * 2 + 4 + 4 + 4 + 4 + 2


def test_a1_is_descriptive_and_specialists_better(generated: Path) -> None:
    text = (generated / "findings_verdicts.tex").read_text()
    rows = _lines_starting(text, "A1 (specialist")
    assert len(rows) == 2
    for row in rows:
        assert "Specialists better (descriptive)" in row


def test_a2_and_a3_verdicts_match_summary(generated: Path) -> None:
    text = (generated / "findings_verdicts.tex").read_text()
    a2 = _lines_starting(text, "A2 ")
    assert "Dense better" in a2[0]
    assert "Inconclusive" in a2[1]
    a3 = _lines_starting(text, "A3 ")
    assert "Equivalent" in a3[0]
    assert "Specialists better" in a3[1]


def test_a7_rows_say_specialists_better(generated: Path) -> None:
    rows = _lines_starting(
        (generated / "findings_verdicts.tex").read_text(), "A7 (seeds 5--9)"
    )
    assert len(rows) == 4
    for row in rows:
        assert "Specialists better" in row


def _fmt3(x: float) -> str:
    """Independent re-implementation of the generator's three-decimal math-minus format."""
    return f"{x:.3f}".replace("-", "$-$")


def test_a8_rows_say_specialists_better_and_match_summary(generated: Path) -> None:
    summary = json.loads((RESULTS / "a8_incontext" / "summary.json").read_text())
    rows = _lines_starting(
        (generated / "findings_verdicts.tex").read_text(), "A8 (seeds 0--9)"
    )
    assert len(rows) == 4
    for row in rows:
        assert "Specialists better" in row
    expected = [
        (name, label, d)
        for name, label in (
            ("spec_ic_minus_dense_ic", "spec\\_ic $-$ dense\\_ic"),
            ("spec_ic_minus_moe_ic", "spec\\_ic $-$ moe\\_ic"),
        )
        for d in (2, 8)
    ]
    for (name, label, d), row in zip(expected, rows):
        x = summary["contrasts_log10_fvu"][name][str(d)]
        assert row.startswith(f"A8 (seeds 0--9) & {label} & {d} & {_fmt3(x['mean'])} & "), row
        assert summary["primary_verdict"][name][str(d)]["verdict"] == "Specialists better"


def _p_expected(p: float) -> str:
    """Independent one-sided p cell: 1 significant figure in scientific notation below 0.001."""
    if p < 0.001:
        mantissa, exponent = f"{p:.0e}".split("e")
        return f"${mantissa}\\times10^{{{int(exponent)}}}$"
    return f"{p:.3f}"


def test_a9_verdict_rows_match_summary_and_stored_verdicts(generated: Path) -> None:
    summary = json.loads((RESULTS / "a9_finetune" / "summary.json").read_text())
    text = (generated / "findings_verdicts.tex").read_text()
    rows = [line for line in text.splitlines() if line.startswith("{\\raggedright A9 (seeds 0--9)}")]
    assert len(rows) == 4
    expected = [
        (name, label, d)
        for name, label in (
            ("spec_ft_minus_dense_ft", "spec\\_ft $-$ dense\\_ft"),
            ("spec_ft_minus_moe_ft", "spec\\_ft $-$ moe\\_ft"),
        )
        for d in (2, 8)
    ]
    for (name, label, d), row in zip(expected, rows):
        x = summary["contrasts_log10_fvu"][name][str(d)]
        stored = summary["primary_verdict"][name][str(d)]["verdict"]
        assert stored == "Specialists better", (name, d)
        # Every A9 contrast is negative, so the one-sided p is the lower-tail p as stored.
        assert x["mean"] < 0, (name, d)
        lo, hi = x["ci90"]
        want = (
            f"{{\\raggedright A9 (seeds 0--9)}} & {{\\raggedright {label}}} & {d} & "
            f"{_fmt3(x['mean'])} & [{_fmt3(lo)}, {_fmt3(hi)}] & {_p_expected(x['p_one_sided'])} & "
            f"{{\\raggedright {stored}}} \\\\ \\hline"
        )
        assert row == want, (name, d)


def test_a10_verdict_rows_match_summary_and_stored_verdicts(generated: Path) -> None:
    summary = json.loads((RESULTS / "a10_plugin" / "summary.json").read_text())
    text = (generated / "findings_verdicts.tex").read_text()
    rows = [line for line in text.splitlines() if line.startswith("{\\raggedright A10 (seeds 0--9)}")]
    assert len(rows) == 4
    expected = [
        (name, label, d)
        for name, label in (
            ("spec_plug_minus_dense_replay5", "spec\\_plug $-$ dense\\_replay5"),
            ("spec_plug_minus_dense_gated", "spec\\_plug $-$ dense\\_gated"),
        )
        for d in (2, 8)
    ]
    stored_expected = {
        ("spec_plug_minus_dense_replay5", 2): "Equivalent",
        ("spec_plug_minus_dense_replay5", 8): "Specialists better",
        ("spec_plug_minus_dense_gated", 2): "Equivalent",
        ("spec_plug_minus_dense_gated", 8): "Equivalent",
    }
    for (name, label, d), row in zip(expected, rows):
        x = summary["contrasts_mixed_log10_fvu"][name][str(d)]
        stored = summary["primary_verdict"][name][str(d)]["verdict"]
        assert stored == stored_expected[(name, d)], (name, d)
        # The summary stores only the lower-tail p. The table reports the tail in the
        # direction of the observed mean, so a positive mean uses 1 - p.
        tail = x["p_one_sided"] if x["mean"] < 0 else 1.0 - x["p_one_sided"]
        lo, hi = x["ci90"]
        want = (
            f"{{\\raggedright A10 (seeds 0--9)}} & {{\\raggedright {label}}} & {d} & "
            f"{_fmt3(x['mean'])} & [{_fmt3(lo)}, {_fmt3(hi)}] & {_p_expected(tail)} & "
            f"{{\\raggedright {stored}}} \\\\ \\hline"
        )
        assert row == want, (name, d)
    # Pin the direction convention on the one positive-mean contrast: 1 - 0.99977 is about 2e-4.
    gated_2 = [r for r in rows if "dense\\_gated} & 2 &" in r]
    assert len(gated_2) == 1 and "$2\\times10^{-4}$" in gated_2[0]


def test_a10_contrasts_match_arm_means_and_broken_raises() -> None:
    mod = _load_mod()
    with (RESULTS / "a10_plugin" / "summary.json").open() as fh:
        a10 = json.load(fh)
    mod._check_a10(a10)
    broken = copy.deepcopy(a10)
    broken["contrasts_mixed_log10_fvu"]["spec_plug_minus_dense_gated"]["8"]["mean"] += 0.01
    with pytest.raises(ValueError):
        mod._check_a10(broken)


A9_EXPECTED_COLLAPSE = {"spec_ft": 0, "dense_ft": 1, "moe_ft": 3}


A11_COMPARATORS = ("dense_joint", "spec_alloc", "moe_top1")
A11_HAND_WIDTHS = {0: 20, 1: 20, 2: 20, 3: 20, 4: 80, 5: 80}


def _a11_summary() -> dict:
    return json.loads((RESULTS / "a11_auto" / "summary.json").read_text())


def test_a11_verdict_rows_match_summary_and_stored_labels(generated: Path) -> None:
    summary = _a11_summary()
    text = (generated / "findings_verdicts.tex").read_text()
    rows = [line for line in text.splitlines() if line.startswith("{\\raggedright A11 (seeds 0--9)}")]
    assert len(rows) == 2
    contrast = summary["paired"]["spec_auto_minus_dense_joint"]
    for row, d in zip(rows, (2, 8)):
        x = contrast["per_depth"][str(d)]
        stored = contrast["verdicts"][str(d)]["label"]
        assert stored == "Specialists better", d
        assert x["mean"] < 0, d
        lo, hi = x["ci90"]
        want = (
            f"{{\\raggedright A11 (seeds 0--9)}} & {{\\raggedright spec\\_auto $-$ dense\\_joint}} & {d} & "
            f"{_fmt3(x['mean'])} & [{_fmt3(lo)}, {_fmt3(hi)}] & {_p_expected(x['p_one_sided'])} & "
            f"{{\\raggedright {stored}}} \\\\ \\hline"
        )
        assert row == want, d


def test_a11_width_table_matches_width_counts_and_sums_to_seeds(generated: Path) -> None:
    summary = _a11_summary()
    n_seeds = len(summary["allocations"])
    assert n_seeds == 10
    rows = re.findall(
        r"^(\d) & (\d+) & (\d+) & (\d+) & (\d+) & (\d+) & (\d+) \\\\ \\hline$",
        (generated / "findings_auto.tex").read_text(),
        re.M,
    )
    assert [int(r[0]) for r in rows] == [0, 1, 2, 3, 4, 5]
    for row in rows:
        op = int(row[0])
        counts = [int(c) for c in row[1:6]]
        assert counts == [summary["width_counts"][str(op)][str(w)] for w in (10, 20, 40, 60, 80)], op
        assert sum(counts) == n_seeds, op
        assert int(row[6]) == A11_HAND_WIDTHS[op], op


def test_a11_contrast_table_matches_summary_at_depths_2_and_8(generated: Path) -> None:
    summary = _a11_summary()
    lines = (generated / "findings_auto.tex").read_text().splitlines()
    for comparator in A11_COMPARATORS:
        name = f"spec_auto_minus_{comparator}"
        cells = []
        for d in (2, 8):
            x = summary["paired"][name]["per_depth"][str(d)]
            lo, hi = x["ci90"]
            cells.append(f"{_fmt3(x['mean'])} & [{_fmt3(lo)}, {_fmt3(hi)}]")
        escaped = comparator.replace("_", "\\_")
        want = f"spec\\_auto $-$ {escaped} & " + " & ".join(cells) + " \\\\ \\hline"
        assert want in lines, name


def test_a11_checks_reject_tampered_summary() -> None:
    mod = _load_mod()
    base = _a11_summary()
    mod.render_auto({"a11": copy.deepcopy(base)})  # committed summary is consistent
    counts = copy.deepcopy(base)
    counts["width_counts"]["0"]["10"] += 1
    with pytest.raises(ValueError, match="width_counts"):
        mod.render_auto({"a11": counts})
    means = copy.deepcopy(base)
    means["paired"]["spec_auto_minus_dense_joint"]["per_depth"]["2"]["mean"] += 0.01
    with pytest.raises(ValueError, match="per-seed"):
        mod.render_auto({"a11": means})


def _seed_rows(subdir: str, arm: str) -> list[dict]:
    """Raw per-seed files for one arm, read directly from results (not via the generator)."""
    return [
        json.loads((RESULTS / subdir / f"seed{s}_{arm}.json").read_text()) for s in range(10)
    ]


def test_incontext_table_has_six_arms_and_collapse_counts_from_seed_files(
    generated: Path,
) -> None:
    text = (generated / "findings_incontext.tex").read_text()
    arm_rows = [
        line for line in map(_normalize, text.splitlines())
        if re.match(r"^(spec|dense|moe)\\_(ic|ft) & ", line)
    ]
    assert [row.split(" & ")[0] for row in arm_rows] == [
        "spec\\_ic", "dense\\_ic", "moe\\_ic", "spec\\_ft", "dense\\_ft", "moe\\_ft",
    ]
    sources = [
        ("a8_incontext", "spec_ic"),
        ("a8_incontext", "dense_ic"),
        ("a8_incontext", "moe_ic"),
        ("a9_finetune", "spec_ft"),
        ("a9_finetune", "dense_ft"),
        ("a9_finetune", "moe_ft"),
    ]
    summaries = {
        sub: json.loads((RESULTS / sub / "summary.json").read_text())
        for sub in ("a8_incontext", "a9_finetune")
    }
    for (sub, arm), row in zip(sources, arm_rows):
        # Collapse counts are recomputed from the raw per-seed files, not from the generator.
        collapsed = sum(1 for r in _seed_rows(sub, arm) if r["op_accuracy_mean"] < 0.95)
        if arm.endswith("_ft"):
            assert collapsed == A9_EXPECTED_COLLAPSE[arm], arm
        arm_s = summaries[sub]["arms"][arm]
        cost = summaries[sub]["cost_of_inference_log10_fvu"][arm]
        cells = row.rstrip().removesuffix("\\\\ \\hline").rstrip().split(" & ")
        assert len(cells) == 7, row
        assert cells[1] == f"{_fmt3(arm_s['depths']['2']['mean'])} $\\pm$ {arm_s['depths']['2']['sd']:.3f}", arm
        assert cells[2] == f"{_fmt3(arm_s['depths']['8']['mean'])} $\\pm$ {arm_s['depths']['8']['sd']:.3f}", arm
        assert cells[3] == _fmt3(arm_s["op_accuracy_mean"]["mean"]), arm
        assert cells[4] == f"{collapsed}/10", (arm, cells[4])
        assert cells[5] == f"{_fmt3(cost['2']['mean'])} $\\pm$ {cost['2']['sd']:.3f}", arm
        assert cells[6] == f"{_fmt3(cost['8']['mean'])} $\\pm$ {cost['8']['sd']:.3f}", arm


def test_incontext_a9_collapse_counts_match_summary_and_expected() -> None:
    summary = json.loads((RESULTS / "a9_finetune" / "summary.json").read_text())
    for arm, expected in A9_EXPECTED_COLLAPSE.items():
        recomputed = sum(1 for r in _seed_rows("a9_finetune", arm) if r["op_accuracy_mean"] < 0.95)
        assert recomputed == expected == summary["arms"][arm]["op_collapse"]["count"], arm


def test_incontext_ft_minus_ic_table_matches_summary(generated: Path) -> None:
    text = (generated / "findings_incontext.tex").read_text()
    rows = [
        line for line in map(_normalize, text.splitlines())
        if re.match(r"^(spec|dense|moe)\\_ft \$-\$ (spec|dense|moe)\\_ic & ", line)
    ]
    assert [row.split(" & ")[0] for row in rows] == [
        "spec\\_ft $-$ spec\\_ic", "dense\\_ft $-$ dense\\_ic", "moe\\_ft $-$ moe\\_ic",
    ]
    a8 = json.loads((RESULTS / "a8_incontext" / "summary.json").read_text())
    a9 = json.loads((RESULTS / "a9_finetune" / "summary.json").read_text())
    for arm, row in zip(("spec", "dense", "moe"), rows):
        ft, ic = f"{arm}_ft", f"{arm}_ic"
        ft_ic = a9["ft_minus_ic_log10_fvu"][ft]
        cells = row.rstrip().removesuffix("\\\\ \\hline").rstrip().split(" & ")
        assert len(cells) == 3, row
        for col, d in ((1, "2"), (2, "8")):
            # The stored difference must equal the arm means reported in the two summaries.
            diff_of_means = (
                a9["arms"][ft]["depths"][d]["mean"] - a8["arms"][ic]["depths"][d]["mean"]
            )
            assert ft_ic[d]["mean"] == pytest.approx(diff_of_means, abs=1e-9), (ft, d)
            assert cells[col] == f"{_fmt3(ft_ic[d]['mean'])} $\\pm$ {ft_ic[d]['sd']:.3f}", (ft, d)


def test_replication_marks_confirmatory_and_pooled(generated: Path) -> None:
    text = (generated / "findings_replication.tex").read_text()
    assert "replicated" in text
    assert "not replicated" not in text
    assert text.count("seeds 5--9 (confirmatory)") == 4
    assert text.count("pooled, not confirmatory") == 8
    confirmatory_rows = _lines_starting(text, "seeds 5--9 (confirmatory)")
    assert len(confirmatory_rows) == 4
    for row in confirmatory_rows:
        assert row.rstrip().endswith("Specialists better \\\\ \\hline")


def test_replication_has_phase1_gate_rows_for_both_seed_groups(generated: Path) -> None:
    text = (generated / "findings_replication.tex").read_text()
    assert "0--4 & 5 &" in text
    assert "5--9 & 5 &" in text
    assert "5/5" in text


def test_chain_table_has_all_rows(generated: Path) -> None:
    text = (generated / "findings_chain.tex").read_text()
    for label in (
        "Phase 1 direct",
        "Phase 1 chain",
        "E2 specialists",
        "Dense (A2)",
        "Gated dense (A3)",
        "MoE top-1",
        "MoE top-2",
        "Fusion E2 (6 specialists)",
        "Specialists (A4 widths)",
    ):
        assert label in text, label
    assert "132/192" in text
    assert "360/400" in text


def test_late_op_table_has_all_arms_and_empty_dense_chain(generated: Path) -> None:
    text = (generated / "findings_late_op.tex").read_text()
    for arm in ("dense\\_joint", "naive\\_all", "naive\\_new", "replay1", "replay5", "EWC", "gated", "spec"):
        assert arm in text, arm
    dense_row = _lines_starting(text, "dense\\_A")[0]
    assert dense_row.count("--") == 2


PLUGIN_ARMS = ("spec_plug", "dense_naive", "dense_replay5", "dense_gated")


def _plugin_cells(text: str) -> dict[str, list[str]]:
    """Cells of each arm row in findings_plugin.tex, keyed by the raw arm name."""
    out: dict[str, list[str]] = {}
    for arm in PLUGIN_ARMS:
        prefix = arm.replace("_", "\\_") + " & "
        matches = [line for line in text.splitlines() if line.startswith(prefix)]
        assert len(matches) == 1, (arm, matches)
        out[arm] = matches[0].rstrip().removesuffix("\\\\ \\hline").rstrip().split(" & ")
    return out


def test_plugin_table_has_four_arm_rows_matching_summary(generated: Path) -> None:
    summary = json.loads((RESULTS / "a10_plugin" / "summary.json").read_text())
    text = (generated / "findings_plugin.tex").read_text()
    assert set(summary["arms"]) == set(PLUGIN_ARMS)
    cells = _plugin_cells(text)
    for arm in PLUGIN_ARMS:
        s = summary["arms"][arm]
        ret = summary["retention_change_vs_start"][arm]
        r2 = s["op7_r2"]
        m2 = s["mixed_chains"]["2"]["log10_fvu"]
        m8 = s["mixed_chains"]["8"]["log10_fvu"]
        want = [
            arm.replace("_", "\\_"),
            f"{r2['mean']:.4f} $\\pm$ {r2['sd']:.4f}",
            f"{_fmt3(m2['mean'])} $\\pm$ {m2['sd']:.3f}",
            f"{_fmt3(m8['mean'])} $\\pm$ {m8['sd']:.3f}",
            _fmt3(ret["old_atomic_mean_log10_fvu"]["mean"]),
            _fmt3(ret["old_chains_log10_fvu"]["8"]["mean"]),
        ]
        assert cells[arm] == want, arm


def test_plugin_unchanged_arms_print_zero_retention(generated: Path) -> None:
    cells = _plugin_cells((generated / "findings_plugin.tex").read_text())
    for arm in ("spec_plug", "dense_gated"):
        assert cells[arm][4] == "0.000", arm
        assert cells[arm][5] == "0.000", arm


def test_plugin_note_states_op7_and_shared_chains(generated: Path) -> None:
    text = (generated / "findings_plugin.tex").read_text()
    assert "contain op 7 at least once and are shared across arms" in text
    assert text.count("\\noindent") == 1


def test_only_summary_jsons_are_read() -> None:
    mod = _load_mod()
    assert all(rel.endswith("summary.json") for rel in mod.SOURCE_FILES.values())
    assert mod.SOURCE_FILES["a10"] == "a10_plugin/summary.json"
    assert mod.A8_SEED_FILE.endswith(".json")
    assert mod.A8_SEED_FILE.startswith("a8_incontext/")
    assert mod.A9_SEED_FILE.endswith(".json")
    assert mod.A9_SEED_FILE.startswith("a9_finetune/")
    assert mod.SOURCE_FILES["a9"] == "a9_finetune/summary.json"


def test_generation_is_deterministic(tmp_path: Path) -> None:
    mod = _load_mod()
    first = tmp_path / "a"
    second = tmp_path / "b"
    mod.main(["--results-dir", str(RESULTS), "--output-dir", str(first)])
    mod.main(["--results-dir", str(RESULTS), "--output-dir", str(second)])
    for name in TABLES:
        assert (first / name).read_text() == (second / name).read_text(), name


# ---------------------------------------------------------------------------
# Formatting and rule helpers
# ---------------------------------------------------------------------------

def test_p_cell_formatting() -> None:
    mod = _load_mod()
    assert mod.p_cell(3.993e-06) == "$4\\times10^{-6}$"
    assert mod.p_cell(0.0009) == "$9\\times10^{-4}$"
    assert mod.p_cell(0.0069) == "0.007"
    assert mod.p_cell(0.146) == "0.146"


def test_number_and_escape_formatting() -> None:
    mod = _load_mod()
    assert mod.num(-0.10780) == "$-$0.108"
    assert mod.num(0.14399) == "0.144"
    assert mod.ci_cell((-0.1, 0.2)) == "[$-$0.100, 0.200]"
    assert mod.ltx("spec_alloc") == "spec\\_alloc"
    assert mod.ltx("100%") == "100\\%"


def test_p_toward_mean_uses_observed_direction() -> None:
    mod = _load_mod()
    assert mod.p_toward_mean(-0.5, 0.01) == pytest.approx(0.01)
    assert mod.p_toward_mean(0.5, 0.01) == pytest.approx(0.99)


def test_descriptive_verdict_thresholds() -> None:
    mod = _load_mod()
    assert mod.descriptive_verdict(-0.73, (-0.79, -0.66), 1e-5) == "Specialists better"
    assert mod.descriptive_verdict(-0.05, (-0.09, 0.02), 0.4) == "Equivalent"
    assert mod.descriptive_verdict(0.3, (0.2, 0.4), 0.99) == "Phase1-chain better"
    assert mod.descriptive_verdict(0.0, (-0.5, 0.5), 0.5) == "Inconclusive"


def test_replication_flag_mismatch_raises() -> None:
    mod = _load_mod()
    with (RESULTS / "rep" / "summary.json").open() as fh:
        rep = json.load(fh)
    assert mod.replication_status(rep) == (True, True)
    broken = copy.deepcopy(rep)
    broken["primary"]["verdicts"]["spec_alloc_minus_moe_top1"]["8"] = "Inconclusive"
    with pytest.raises(ValueError):
        mod.replication_status(broken)


# ---------------------------------------------------------------------------
# LaTeX compilation
# ---------------------------------------------------------------------------

@pytest.mark.skipif(_pdflatex() is None, reason="pdflatex not installed")
def test_tables_compile_with_pdflatex(generated: Path, tmp_path: Path) -> None:
    for name in TABLES:
        shutil.copy(generated / name, tmp_path / name)
    body = "\n".join(f"\\input{{{name}}}" for name in TABLES)
    (tmp_path / "standalone.tex").write_text(
        "\\documentclass{article}\n"
        "\\usepackage[margin=1in]{geometry}\n"
        "\\usepackage{longtable}\n"
        "\\begin{document}\n"
        f"{body}\n"
        "\\end{document}\n"
    )
    proc = subprocess.run(
        [_pdflatex(), "-interaction=nonstopmode", "-halt-on-error", "standalone.tex"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-3000:]
    assert (tmp_path / "standalone.pdf").is_file()
    standalone = (tmp_path / "standalone.tex").read_text()
    assert "\\input{findings_incontext.tex}" in standalone
    assert "\\input{findings_plugin.tex}" in standalone
    assert "\\input{findings_auto.tex}" in standalone
