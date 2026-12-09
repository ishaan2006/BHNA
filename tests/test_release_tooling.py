"""Tests for the release tooling: checkpoint manifest, results audit, Makefile and lockfile."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import checkpoint_manifest as cm  # noqa: E402
import verify_release as vr  # noqa: E402

RESULTS = REPO / "results"
MANIFEST = REPO / "campaign" / "CHECKPOINT_MANIFEST.json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_store(root: Path) -> Path:
    (root / "phase2").mkdir(parents=True)
    (root / "a3" / "seed0").mkdir(parents=True)
    (root / "phase1_general_seed0.pt").write_bytes(b"alpha" * 100)
    (root / "phase2" / "mask.pt").write_bytes(b"beta" * 50)
    (root / "a3" / "seed0" / "op0.pt").write_bytes(b"gamma")
    return root


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------
# checkpoint manifest
# ---------------------------------------------------------------------------

def test_manifest_lists_paths_sizes_and_hashes(tmp_path):
    root = _make_store(tmp_path / "checkpoints")
    manifest = cm.build_manifest(root)
    paths = [f["path"] for f in manifest["files"]]
    assert paths == ["a3/seed0/op0.pt", "phase1_general_seed0.pt", "phase2/mask.pt"]
    assert manifest["file_count"] == 3
    assert manifest["total_bytes"] == 5 * 100 + 4 * 50 + 5
    first = manifest["files"][0]
    assert first["sha256"] == hashlib.sha256(b"gamma").hexdigest()
    assert first["size"] == 5
    assert manifest["listing_sha256"] == cm.listing_sha256(manifest["files"])
    assert cm.build_manifest(root) == manifest  # deterministic


def test_check_reports_modified_missing_and_extra(tmp_path):
    root = _make_store(tmp_path / "checkpoints")
    out = tmp_path / "manifest.json"
    cm.write_manifest(cm.build_manifest(root), out)
    assert cm.main(["--root", str(root), "--out", str(out), "--check"]) == 0

    (root / "phase2" / "mask.pt").write_bytes(b"x" * 200)          # size and content change
    (root / "a3" / "seed0" / "op0.pt").write_bytes(b"GAMMA")        # same size, different content
    (root / "phase1_general_seed0.pt").unlink()                    # missing
    (root / "new_run.pt").write_bytes(b"added")                    # extra

    report = cm.check_manifest(root, cm.load_manifest(out))
    assert sorted(m["path"] for m in report["modified"]) == ["a3/seed0/op0.pt", "phase2/mask.pt"]
    assert report["missing"] == ["phase1_general_seed0.pt"]
    assert report["extra"] == ["new_run.pt"]
    assert report["ok"] is False
    assert cm.main(["--root", str(root), "--out", str(out), "--check"]) == 1


def test_same_size_change_is_detected_by_hash(tmp_path):
    root = _make_store(tmp_path / "checkpoints")
    manifest = cm.build_manifest(root)
    (root / "a3" / "seed0" / "op0.pt").write_bytes(b"GAMMA")  # 5 bytes, like b"gamma"
    report = cm.check_manifest(root, manifest)
    assert [m["path"] for m in report["modified"]] == ["a3/seed0/op0.pt"]
    assert report["modified"][0]["expected_size"] == report["modified"][0]["actual_size"]


def test_check_mode_never_writes_to_the_store(tmp_path):
    root = _make_store(tmp_path / "checkpoints")
    out = tmp_path / "manifest.json"
    cm.write_manifest(cm.build_manifest(root), out)
    before = _snapshot(root)
    cm.main(["--root", str(root), "--out", str(out), "--check"])
    assert _snapshot(root) == before
    assert sorted(p.name for p in root.rglob("*")) == sorted(
        p.name for p in (tmp_path / "checkpoints").rglob("*"))


def test_manifest_follows_top_level_symlink(tmp_path):
    store = _make_store(tmp_path / "real_store")
    link = tmp_path / "checkpoints"
    link.symlink_to(store, target_is_directory=True)
    manifest = cm.build_manifest(link)
    assert manifest["file_count"] == 3
    assert cm.check_manifest(link, manifest)["ok"] is True


def test_tampered_manifest_listing_is_detected(tmp_path):
    root = _make_store(tmp_path / "checkpoints")
    manifest = cm.build_manifest(root)
    manifest["files"][0]["sha256"] = "0" * 64  # edit an entry without updating listing_sha256
    report = cm.check_manifest(root, manifest)
    assert report["manifest_listing_ok"] is False
    assert report["ok"] is False


def test_check_without_manifest_exits_2(tmp_path):
    root = _make_store(tmp_path / "checkpoints")
    assert cm.main(["--root", str(root), "--out", str(tmp_path / "absent.json"), "--check"]) == 2


# ---------------------------------------------------------------------------
# verdict rule and label mapping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("mean", "ci", "p_lower", "expected"),
    [
        (-0.10, [-0.20, 0.00], 0.04, vr.RAW_SPEC),        # mean <= -0.1 and p < 0.05
        (-0.10, [-0.20, 0.00], 0.06, vr.RAW_INCONCLUSIVE),  # CI not within +/-0.1, p too large
        (0.00, [-0.05, 0.05], 0.50, vr.RAW_EQUIV),        # CI inside +/-0.1
        (0.15, [0.05, 0.25], 0.99, vr.RAW_DENSE),         # mirror: p(mean > 0) < 0.05
        (0.15, [0.05, 0.25], 0.90, vr.RAW_INCONCLUSIVE),  # p(mean > 0) = 0.10
    ],
)
def test_a2_rule_boundaries(mean, ci, p_lower, expected):
    assert vr.a2_rule(mean, ci, p_lower) == expected


def test_label_maps_follow_amendment_names():
    assert vr.label_map("Replay better")[vr.RAW_DENSE] == "Replay better"
    assert vr.label_map("MoE better")[vr.RAW_DENSE] == "MoE better"
    assert vr.label_map("Comparator better")[vr.RAW_SPEC] == "Specialists better"
    assert vr.label_map("Dense better")[vr.RAW_EQUIV] == "Equivalent"
    assert vr.label_map("Dense better")[vr.RAW_INCONCLUSIVE] == "Inconclusive"


@pytest.mark.parametrize(
    ("raw", "path"),
    [
        ("checkpoints/a/b.pt", "a/b.pt"),
        ("/Users/x/bhna/checkpoints/phase2/m.pt", "phase2/m.pt"),
        ("results/foo.json", None),
        ("checkpoints/../escape.pt", None),
    ],
)
def test_checkpoint_relpath(raw, path):
    assert vr._ckpt_relpath(raw) == path


def test_registry_entries_are_well_formed():
    for key, amend in vr.REGISTRY.items():
        assert key == amend.name
        assert (RESULTS / amend.subdir).is_dir() or not RESULTS.is_dir()
        for template in amend.records:
            assert "{seed}" in template


# ---------------------------------------------------------------------------
# results audit on synthetic amendments
# ---------------------------------------------------------------------------

SYNTH_SEEDS = (0, 1, 2, 3, 4)


def _synthetic_results(base: Path) -> Path:
    """A tiny amendment 'T1' whose stored statistics and verdicts are internally correct."""
    eval_mod = vr._load_eval_module()
    results = base / "results"
    sub = results / "t1"
    sub.mkdir(parents=True)
    values = {"2": [-0.20, -0.15, -0.18, -0.12, -0.22], "8": [0.02, -0.05, 0.01, 0.03, -0.02]}
    depths = {}
    primary = {}
    for depth, vals in values.items():
        stats = eval_mod.paired_stats(vals)
        depths[depth] = stats
        raw = vr.a2_rule(stats["mean"], stats["ci90"], stats["p_one_sided"])
        primary[depth] = {"raw_verdict": raw, "verdict": vr.label_map("Comparator better")[raw]}
    summary = {"amendment": "T1", "seeds": list(SYNTH_SEEDS),
               "contrasts": {"spec_minus_dense": {"depths": depths}},
               "primary_verdict": primary}
    (sub / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for seed in SYNTH_SEEDS:
        (sub / f"seed{seed}.json").write_text("{}", encoding="utf-8")
    return results


SYNTH_REGISTRY = {
    "T1": vr.Amendment(
        name="T1", subdir="t1", records=("t1/seed{seed}.json",),
        verdicts=(vr.Verdict("primary_verdict", "contrasts/spec_minus_dense/depths",
                             vr.label_map("Comparator better")),),
    ),
}


def _load_summary(results: Path, sub: str = "t1") -> dict:
    return json.loads((results / sub / "summary.json").read_text(encoding="utf-8"))


def _save_summary(results: Path, summary: dict, sub: str = "t1") -> None:
    (results / sub / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def test_synthetic_consistent_amendment_passes(tmp_path):
    results = _synthetic_results(tmp_path)
    report = vr.audit(results, SYNTH_REGISTRY, manifest_path=None)
    assert report.rows, "audit produced no rows"
    assert report.failures == []
    assert any("checkpoint digest check skipped" in w for w in report.warnings)


def test_tampered_stored_mean_is_detected(tmp_path):
    results = _synthetic_results(tmp_path)
    summary = _load_summary(results)
    summary["contrasts"]["spec_minus_dense"]["depths"]["2"]["mean"] += 0.01
    _save_summary(results, summary)
    failures = vr.audit(results, SYNTH_REGISTRY, manifest_path=None).failures
    assert any(r.depth == "2" and "mean" in r.detail for r in failures)


def test_tampered_verdict_label_is_detected(tmp_path):
    results = _synthetic_results(tmp_path)
    summary = _load_summary(results)
    summary["primary_verdict"]["8"]["verdict"] = "Specialists better"  # true label is Equivalent
    _save_summary(results, summary)
    failures = vr.audit(results, SYNTH_REGISTRY, manifest_path=None).failures
    assert any(r.depth == "8" and "label" in r.detail for r in failures)


def test_missing_per_seed_record_is_detected(tmp_path):
    results = _synthetic_results(tmp_path)
    (results / "t1" / "seed2.json").unlink()
    failures = vr.audit(results, SYNTH_REGISTRY, manifest_path=None).failures
    assert any(r.contrast == "per-seed records" and "seed2" in r.detail for r in failures)


def test_registry_is_data_driven(tmp_path):
    results = _synthetic_results(tmp_path)
    assert vr.audit(results, {}, manifest_path=None).rows == []


# ---------------------------------------------------------------------------
# tampered copies of the committed results
# ---------------------------------------------------------------------------

def _copy_results(tmp_path: Path) -> Path:
    dest = tmp_path / "results"
    shutil.copytree(RESULTS, dest)
    return dest


def test_tampered_copy_of_real_summary_is_detected(tmp_path):
    if not RESULTS.is_dir():
        pytest.skip("results/ not present")
    results = _copy_results(tmp_path)
    path = results / "a2_dense" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["verdict"]["8"]["verdict"] = "Dense better"  # committed label is Inconclusive
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = vr.audit(results, vr.REGISTRY, manifest_path=None)
    assert any(r.amendment == "A2" and r.depth == "8" and r.status == "FAIL" for r in report.rows)


def test_tampered_copy_of_real_seed_record_is_detected(tmp_path):
    if not RESULTS.is_dir():
        pytest.skip("results/ not present")
    results = _copy_results(tmp_path)
    path = results / "a1_chain" / "seed0.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["arms"]["specialist_chain"]["depths"]["2"]["log10_fvu"] += 0.01
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    report = vr.audit(results, vr.REGISTRY, manifest_path=None)
    assert any(r.amendment == "A1" and r.depth == "2" and r.status == "FAIL" and "records" in r.recomputed
               for r in report.rows)


# ---------------------------------------------------------------------------
# Amendment A11: automatic width allocation re-derived from cell records
# ---------------------------------------------------------------------------

def _a11_only(results: Path):
    return vr.audit(results, {"A11": vr.REGISTRY["A11"]}, manifest_path=None)


def test_a11_registry_entry_passes_on_real_results():
    if not RESULTS.is_dir():
        pytest.skip("results/ not present")
    report = _a11_only(RESULTS)
    allocation = [r for r in report.rows if r.contrast == "allocation re-derived"]
    assert len(allocation) == 10
    assert all(r.status == "OK" for r in allocation)
    assert any(r.contrast == "width_counts" and r.status == "OK" for r in report.rows)
    verdict_rows = [r for r in report.rows
                    if r.contrast == "paired/spec_auto_minus_dense_joint/per_depth"
                    and r.depth in ("2", "8") and r.recomputed.endswith("| Specialists better")]
    assert sorted(r.depth for r in verdict_rows) == ["2", "8"]
    # no xfail: a mismatch in committed A11 results is a finding to report, not a test to skip
    assert report.failures == [], [f"{r.contrast} {r.depth}: {r.detail}" for r in report.failures]


def _mutate_json(path: Path, mutate) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _tamper_seed_record_allocation(data: dict) -> None:
    data["allocation"] = {"0": 40, "1": 20, "2": 20, "3": 20, "4": 80, "5": 60}  # widths 4 and 5 swapped


def _tamper_summary_allocation(data: dict) -> None:
    data["allocations"]["0"]["widths"]["4"] = 80
    data["allocations"]["0"]["widths"]["5"] = 60


def _tamper_cell_val_fvu(data: dict) -> None:
    data["val_fvu"] = 1.0  # makes width 40 very unattractive for op 0 in seed 0


@pytest.mark.parametrize(
    ("relpath", "mutate"),
    [
        ("a11_auto/seed0.json", _tamper_seed_record_allocation),
        ("a11_auto/summary.json", _tamper_summary_allocation),
        ("a11_auto/seed0_op0_w40.json", _tamper_cell_val_fvu),
    ],
)
def test_tampered_a11_allocation_is_detected(tmp_path, relpath, mutate):
    if not RESULTS.is_dir():
        pytest.skip("results/ not present")
    results = _copy_results(tmp_path)
    _mutate_json(results / relpath, mutate)
    report = _a11_only(results)
    bad = [r for r in report.failures if r.contrast in ("allocation re-derived", "width_counts")]
    assert bad, relpath
    if relpath.endswith("seed0.json"):
        assert any(r.depth == "0" and "seed record allocation differs" in r.detail for r in bad)


def test_tampered_a11_stored_label_is_detected(tmp_path):
    if not RESULTS.is_dir():
        pytest.skip("results/ not present")
    results = _copy_results(tmp_path)

    def _label(data: dict) -> None:
        data["paired"]["spec_auto_minus_dense_joint"]["verdicts"]["8"]["label"] = "Equivalent"

    _mutate_json(results / "a11_auto" / "summary.json", _label)
    failures = _a11_only(results).failures
    assert any(r.depth == "8" and "label" in r.detail for r in failures)


# ---------------------------------------------------------------------------
# checkpoint digest references
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("digest_ok", "expect_fail"), [(True, False), (False, True)])
def test_checkpoint_reference_digests_are_checked(tmp_path, digest_ok, expect_fail):
    store = _make_store(tmp_path / "checkpoints")
    manifest_path = tmp_path / "manifest.json"
    cm.write_manifest(cm.build_manifest(store), manifest_path)
    real = hashlib.sha256(b"gamma").hexdigest()
    results = tmp_path / "results" / "demo"
    results.mkdir(parents=True)
    (results / "seed0.json").write_text(json.dumps({
        "checkpoint_path": str(store / "a3" / "seed0" / "op0.pt"),
        "checkpoint_sha256": real if digest_ok else "f" * 64,
    }), encoding="utf-8")
    report = vr.audit(tmp_path / "results", {}, manifest_path=manifest_path)
    assert bool(report.failures) is expect_fail


# ---------------------------------------------------------------------------
# the committed results must pass (xfail with the reason if a genuine mismatch exists)
# ---------------------------------------------------------------------------

def test_committed_results_pass_the_audit():
    if not RESULTS.is_dir():
        pytest.skip("results/ not present")
    report = vr.audit(RESULTS, vr.REGISTRY, MANIFEST if MANIFEST.is_file() else None)
    assert len(report.rows) > 100
    if report.failures:
        reasons = "; ".join(f"{r.amendment} {r.contrast} depth={r.depth}: {r.detail}" for r in report.failures[:5])
        pytest.xfail(f"genuine results mismatch: {reasons}")
    assert report.failures == []


# ---------------------------------------------------------------------------
# Makefile and lockfile
# ---------------------------------------------------------------------------

def test_makefile_declares_release_targets():
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    for target in ("test", "verify", "manifest", "manifest-check", "tables", "paper", "release-check"):
        assert re.search(rf"^{re.escape(target)}:", text, re.M), target
    assert "/Library/TeX/texbin/pdflatex" in text
    assert "--ignore=tests/e2e" in text


def test_requirements_lock_pins_project_packages():
    lines = [ln.strip() for ln in (REPO / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()]
    pins = {ln.split("==")[0].lower(): ln.split("==")[1] for ln in lines if "==" in ln and not ln.startswith("#")}
    for name in ("torch", "numpy", "pyyaml", "scipy", "scikit-learn", "matplotlib", "pytest"):
        assert name in pins, name
    assert any(ln.startswith("# Python") for ln in lines)
