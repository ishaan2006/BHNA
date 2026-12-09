from pathlib import Path
import importlib
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"


def _load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_package_import_and_layout() -> None:
    bhna = importlib.import_module("bhna")
    assert getattr(bhna, "__version__", None) == "0.1.0"
    for dirname in ("bhna", "configs", "scripts", "tests", "checkpoints", "results"):
        assert (REPO_ROOT / dirname).is_dir(), f"Missing directory: {dirname}"
    assert CONFIG_PATH.is_file()


def test_root_keys_and_experiment_metadata() -> None:
    cfg = _load_config()
    required_keys = {
        "experiment_id",
        "seeds",
        "model",
        "slices",
        "data",
        "training",
        "gates",
        "freeze_schedule",
    }
    assert required_keys.issubset(cfg.keys())
    assert cfg["experiment_id"] == "bhna_v1_phase1_general"
    assert cfg["seeds"] == [0, 1, 2, 3, 4]


def test_model_dimensions_and_640_budget() -> None:
    cfg = _load_config()
    m = cfg["model"]
    assert m["in_dim"] == 26
    assert m["d_model"] >= 64
    assert m["num_layers"] >= 2
    assert m["activation"] == "gelu"
    assert m["d_substrate"] >= 512
    assert m["reserve_units"] == 128
    assert m["V_FFN"] == 96
    assert m["H_FFN"] == 32
    assert m["V_FFN"] + m["H_FFN"] == m["reserve_units"]
    assert m["d_substrate"] + m["reserve_units"] == m["total_neuron_budget"]
    assert m["alpha_V"] == 0.0
    assert m["alpha_H"] == 0.0


def test_slices_disjoint_contiguous_and_proportional_expansion() -> None:
    cfg = _load_config()
    m = cfg["model"]
    s = cfg["slices"]

    ordered_leaf_keys = [
        "U",
        "G1",
        "G2",
        "S1_priv",
        "S2_priv",
        "S3_priv",
        "S4_priv",
        "S5_priv",
        "S6_priv",
        "D_lin_priv",
        "D_vec_priv",
    ]
    cursor = 0
    for key in ordered_leaf_keys:
        start, end = s[key]
        assert start == cursor, f"Slice {key} starts at {start}, expected {cursor}"
        assert end > start, f"Slice {key} has non-positive width"
        cursor = end
    assert cursor == m["d_substrate"]

    gen_start, gen_end = s["general_active"]
    assert gen_start == s["U"][0] == 0
    assert gen_end == s["G2"][1]
    general_width = gen_end - gen_start
    assert general_width >= 160

    specialist_widths = [s[f"S{k}_priv"][1] - s[f"S{k}_priv"][0] for k in range(1, 7)]
    assert all(w == 40 for w in specialist_widths)
    assert sum(specialist_widths) == 240

    d_lin_w = s["D_lin_priv"][1] - s["D_lin_priv"][0]
    d_vec_w = s["D_vec_priv"][1] - s["D_vec_priv"][0]
    assert d_lin_w == 56
    assert d_vec_w == 56

    sb = s["specialist_breakdown"]
    assert sb["private"] == 24
    assert sb["sub"] == 16
    assert sb["private"] + sb["sub"] == sb["total_per_specialist"] == 40
    assert sb["specialists_per_domain"] == 3
    assert sb["domain_breakdown"]["private"] == 72
    assert sb["domain_breakdown"]["sub"] == 48
    assert sb["domain_breakdown"]["total"] == 120
    assert sb["domain_breakdown"]["private"] + sb["domain_breakdown"]["sub"] == 120

    assert s["proportional_expansion_fixed_tail"] == 240 + 112 == 352
    assert m["d_substrate"] == general_width + 240 + 112


def test_data_training_and_gates_guardrails() -> None:
    cfg = _load_config()
    d = cfg["data"]
    t = cfg["training"]
    g = cfg["gates"]

    assert d["ops"] == ["rotate", "scale", "shear", "translate", "project", "reflect"]
    assert len(d["ops"]) == 6
    assert all("l2" not in op.lower() for op in d["ops"])
    assert d["num_active_ops"] == 6
    assert d["none_op_id"] == 6
    assert d["x_dim"] == 4 and d["param_dim"] == 4
    assert 4 + 7 + 4 + 7 + 4 == cfg["model"]["in_dim"]

    fam = set(d["familiar_offsets"])
    held = set(d["heldout_offsets"])
    assert fam.isdisjoint(held)
    assert fam | held == {1, 2, 3, 4, 5}
    assert fam in ({1, 2, 3}, {1, 2}, {1})

    assert t["epochs"] >= 40
    assert t["batch_size"] == 256
    assert t["weight_decay"] == 0.0
    assert t["optimizer"].lower() == "adamw"
    assert t["scheduler"].lower() == "cosine"
    assert t["device"] in ("cpu", "mps")

    assert g["atomic_r2_min"] == 0.98
    assert g["atomic_mse_max"] == 0.02
    assert g["familiar_r2_min"] == 0.95
    assert g["familiar_mse_max"] == 0.05
    assert g["heldout_r2_max"] == 0.65
    assert g["max_calibration_rounds"] == 3
    assert g["allow_l2_normalize"] is False
    assert g["allow_seventh_op"] is False


def test_freeze_schedule_phases_1_to_6() -> None:
    cfg = _load_config()
    fs = cfg["freeze_schedule"]
    for phase_idx in range(1, 7):
        key = f"phase_{phase_idx}"
        assert key in fs, f"Missing {key} in freeze_schedule"
        phase = fs[key]
        assert len(phase["trainable"]) > 0
        assert len(phase["frozen"]) > 0
        assert set(phase["trainable"]).isdisjoint(set(phase["frozen"]))

    assert {"U", "G1", "G2", "input_stem", "norms", "readout"}.issubset(
        set(fs["phase_1"]["trainable"])
    )
    assert "S_k_priv" in fs["phase_3"]["trainable"]
    assert {"U", "G1", "G2", "general_active", "input_stem", "norms"}.issubset(
        set(fs["phase_3"]["frozen"])
    )
