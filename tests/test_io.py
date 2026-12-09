import json
import os
from pathlib import Path

import pytest
import torch

from bhna.io import (STAGE_TO_FREEZE_SCHEDULE, aggregate_runs, load_checkpoint,
                     load_legacy_phase1_checkpoint, make_run_record, save_checkpoint,
                     write_run_record)


def test_checkpoint_provenance_roundtrip_and_validation(tmp_path):
    parent = tmp_path / "parent.pt"
    torch.save({"v": 1}, parent)
    config = {"a": 1}
    path = save_checkpoint(tmp_path / "child.pt", {"weights": torch.tensor([2])}, config=config,
                           parent_checkpoint=parent)
    assert load_checkpoint(path, config=config, parent_checkpoint=parent)["weights"].item() == 2
    with pytest.raises(ValueError, match="config hash"):
        load_checkpoint(path, config={"a": 2}, parent_checkpoint=parent)


def test_schema_write_aggregate_and_mapping(tmp_path):
    rec = make_run_record(experiment_id="e", seed=0, active_params=1, total_params=2, active_flops=3,
                          checkpoint_path="c.pt", phase="phase4_domains", git_sha="abc", config={},
                          metrics={"heldout_r2": .5})
    out = write_run_record(tmp_path / "run.json", rec)
    assert json.loads(out.read_text())["heldout_r2"] == .5
    agg = aggregate_runs([rec, {**rec, "seed": 1, "heldout_r2": .7}])
    assert agg["summary"]["heldout_r2"] == {"mean": .6, "std": pytest.approx(.141421356), "n": 2}
    assert len(agg["per_seed"]) == 2
    assert STAGE_TO_FREEZE_SCHEDULE["phase4_domains"] == ("phase_2", "phase_4")
    assert STAGE_TO_FREEZE_SCHEDULE["phase5_v_reserve"] == "phase_5"


def test_save_checkpoint_never_clobbers_existing_path(tmp_path):
    path = save_checkpoint(tmp_path / "same.pt", {"v": 1}, config={})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, {"v": 2}, config={})
    assert path.read_bytes() == original


def test_legacy_phase1_hash_inventory_registration():
    from bhna.io import LEGACY_PHASE1_SHA256
    assert set(LEGACY_PHASE1_SHA256) == set(range(5))
    assert all(len(digest) == 64 for digest in LEGACY_PHASE1_SHA256.values())


def test_real_legacy_phase1_checkpoints_match_registered_digests():
    from bhna.io import LEGACY_PHASE1_SHA256
    checkpoint_root = Path(os.environ.get("BHNA_PHASE1_CHECKPOINT_DIR", "checkpoints"))
    paths = [checkpoint_root / f"phase1_general_seed{seed}.pt" for seed in range(5)]
    if not all(path.is_file() for path in paths):
        pytest.skip("real Phase 1 checkpoint store is unavailable; set BHNA_PHASE1_CHECKPOINT_DIR")
    for seed, path in enumerate(paths):
        assert isinstance(load_legacy_phase1_checkpoint(path, seed=seed), dict)
        with pytest.raises(ValueError, match="digest mismatch"):
            load_legacy_phase1_checkpoint(path, seed=seed, expected_sha256="0" * 64)


def test_run_record_captures_checkpoint_digest(tmp_path):
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"checkpoint")
    from bhna.io import sha256_file
    rec = make_run_record(experiment_id="e", seed=0, active_params=1, total_params=2,
                          active_flops=3, checkpoint_path=str(ckpt), phase="phase3_specialists",
                          git_sha="abc", config={})
    assert rec["checkpoint_sha256"] == sha256_file(ckpt)


def test_approved_phase1_digest_and_pins(tmp_path):
    import json
    from bhna.io import LEGACY_PHASE1_SHA256, approved_phase1_digest, load_legacy_phase1_checkpoint, sha256_file

    missing_pins = tmp_path / "missing_pins.json"
    assert approved_phase1_digest(0, pins_path=missing_pins) == LEGACY_PHASE1_SHA256[0]
    assert approved_phase1_digest(5, pins_path=missing_pins) is None

    ckpt = tmp_path / "phase1_seed5.pt"
    torch.save({"model": {"w": torch.ones(2)}, "config": {"seed": 5}}, ckpt)
    digest = sha256_file(ckpt)

    pins = tmp_path / "phase1_pins.json"
    pins.write_text(json.dumps({"5": digest}))
    assert approved_phase1_digest(5, pins_path=pins) == digest
    assert approved_phase1_digest(0, pins_path=pins) == LEGACY_PHASE1_SHA256[0]

    loaded = load_legacy_phase1_checkpoint(ckpt, seed=5, pins_path=pins)
    assert loaded["config"]["seed"] == 5

    bad_pins = tmp_path / "bad_pins.json"
    bad_pins.write_text(json.dumps({"0": "deadbeef"}))
    with pytest.raises(ValueError, match="cannot override legacy seed 0"):
        approved_phase1_digest(0, pins_path=bad_pins)
