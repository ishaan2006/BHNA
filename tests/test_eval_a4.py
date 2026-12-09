from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml

import bhna.io as bio
from bhna.io import save_checkpoint, sha256_file
from bhna.specialists import ALLOCATION_A4, Specialist
from bhna.substrate import BHNASubstrate

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
SCRIPT = REPO_ROOT / "scripts" / "03e_eval_a4.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_a4_03e", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_script()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Specialization beyond capacity", "Specialists better"),
        ("Capacity explains the A1 gain", "Equivalent"),
        ("Dense better", "Dense better"),
        ("Inconclusive", "Inconclusive"),
    ],
)
def test_verdict_relabeling_covers_all_four_cases(raw, expected):
    assert mod.relabel_a2_verdict(raw) == expected


def test_verdict_relabeling_rejects_unknown():
    with pytest.raises(ValueError):
        mod.relabel_a2_verdict("Unknown")


def test_build_summary_reads_three_comparator_formats(tmp_path):
    a2_dir = tmp_path / "a2_dense"
    a3_dir = tmp_path / "a3_late_op"
    a1_dir = tmp_path / "a1_chain"
    for d in (a2_dir, a3_dir, a1_dir):
        d.mkdir(parents=True)

    depths = ["2", "3", "4", "6", "8"]
    seed_results = {}
    for seed in (0, 1):
        # spec_alloc is much lower log10_fvu than dense_joint
        spec_depths = {d: {"log10_fvu": -3.0 + 0.1 * int(d)} for d in depths}
        seed_results[seed] = {
            "seed": seed,
            "epoch": 30,
            "flagged": False,
            "flag_reason": None,
            "depths": spec_depths,
            "slope": 0.1,
        }
        (a2_dir / f"seed{seed}.json").write_text(
            json.dumps({"depths": {d: {"log10_fvu": -2.0 + 0.1 * int(d)} for d in depths}}),
            encoding="utf-8",
        )
        (a3_dir / f"seed{seed}.json").write_text(
            json.dumps({"arms": {"gated": {"chains": {d: {"log10_fvu": -2.5 + 0.1 * int(d)} for d in depths}}}}),
            encoding="utf-8",
        )
        (a1_dir / f"seed{seed}.json").write_text(
            json.dumps({"arms": {"specialist_chain": {"depths": {d: {"log10_fvu": -2.2 + 0.1 * int(d)} for d in depths}}}}),
            encoding="utf-8",
        )

    summary = mod.build_summary(
        seed_results=seed_results,
        a2_dir=a2_dir,
        a3_dir=a3_dir,
        a1_dir=a1_dir,
    )
    assert summary["amendment"] == "A4"
    assert summary["selected_epochs"] == {"0": 30, "1": 30}
    assert summary["primary_verdict"]["2"]["verdict"] == "Specialists better"
    assert summary["primary_verdict"]["8"]["verdict"] == "Specialists better"
    assert summary["contrasts"]["spec_alloc_minus_dense_joint"]["depths"]["2"]["mean"] == pytest.approx(-1.0)
    assert summary["contrasts"]["spec_alloc_minus_gated"]["depths"]["2"]["mean"] == pytest.approx(-0.5)
    assert summary["contrasts"]["spec_alloc_minus_spec_e2"]["depths"]["2"]["mean"] == pytest.approx(-0.8)


def test_load_a4_seed_specialists_uses_a4_slice(tmp_path, monkeypatch):
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    parent_dir = tmp_path / "parents"
    parent_dir.mkdir()
    parent_file = parent_dir / "phase1_general_seed0.pt"
    parent_sub = BHNASubstrate(cfg)
    torch.save({"config": cfg, "model_state_dict": parent_sub.state_dict()}, parent_file)
    monkeypatch.setitem(bio.LEGACY_PHASE1_SHA256, 0, sha256_file(parent_file))

    u = torch.zeros(160, dtype=torch.bool)
    g1 = torch.zeros(160, dtype=torch.bool)
    g2 = torch.zeros(160, dtype=torch.bool)
    u[0:64] = True
    g1[64:112] = True
    g2[112:160] = True
    masks = {"U": u, "G1": g1, "G2": g2}
    mask_path = tmp_path / "mask_seed0.pt"
    torch.save(masks, mask_path)
    mask_sha = sha256_file(mask_path)

    e1_sel = tmp_path / "e1_selection.json"
    e1_sel.write_text(
        json.dumps({"selected_masks_by_seed": [{"seed": 0, "mask_path": str(mask_path), "mask_sha256": mask_sha}]}),
        encoding="utf-8",
    )

    spec_entries = []
    for op in range(6):
        sub = BHNASubstrate(cfg)
        sub.load_state_dict(parent_sub.state_dict(), strict=True)
        model = Specialist(sub, masks, op, 0, private=ALLOCATION_A4[op])
        cp = tmp_path / f"ep40_op{op}.pt"
        save_checkpoint(
            cp,
            {
                "model_state_dict": model.state_dict(),
                "seed": 0,
                "op": op,
                "epoch": 40,
                "mask_sha256": mask_sha,
            },
            config=cfg,
            parent_checkpoint=parent_file,
        )
        spec_entries.append({"op": op, "checkpoint_path": str(cp), "checkpoint_sha256": sha256_file(cp)})

    specs = mod.load_a4_seed_specialists(
        seed=0,
        parent_dir=parent_dir,
        e1_selection=e1_sel,
        seed_entry={"epoch": 40, "specialists": spec_entries},
        a4_base=tmp_path,
    )
    for op in range(6):
        assert (specs[op].private_start, specs[op].private_end) == ALLOCATION_A4[op]
