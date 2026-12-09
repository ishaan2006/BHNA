"""Tests for scripts/03_train_specialists.py using injected fake Specialist and train_fn (no real training)."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

import bhna.io as bio
from bhna.io import RUN_FIELDS, load_checkpoint, sha256_file
from bhna.substrate import BHNASubstrate

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
SCRIPT = REPO_ROOT / "scripts" / "03_train_specialists.py"
SELECTION_PATH = REPO_ROOT / "results" / "e1_final" / "selection.json"


def _load_script():
    spec = importlib.util.spec_from_file_location("train_specialists_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_script()
EPOCHS = tuple(mod.CHECKPOINT_EPOCHS)
FLAT_FIELDS = {
    "seed", "op", "epoch", "val_atomic_r2", "eval_atomic_r2", "val_atomic_mse",
    "anchored_norm", "train_loss", "freeze_check", "mask_sha256", "checkpoint_path",
    "checkpoint_sha256",
}
ACTIVE_COUNTS = (7, 11, 13)


class FakeSpecialist(nn.Module):
    """Stands in for bhna.specialists.Specialist: a tiny module with source_units and active_counts."""

    def __init__(self, substrate, masks, op, seed):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3))
        self.register_buffer("source_units", torch.arange(20, dtype=torch.long))
        self.masks = dict(masks)
        self.op = op
        self.seed = seed

    def active_counts(self):
        return ACTIVE_COUNTS


def _metrics(epoch: int) -> dict:
    return {
        "val_atomic_r2": 0.80 + 0.005 * epoch,
        "eval_atomic_r2": 0.79 + 0.005 * epoch,
        "val_atomic_mse": 0.2 - 0.001 * epoch,
        "anchored_norm": 1.5 + 0.01 * epoch,
        "train_loss": 0.1 / epoch,
        "lr": 0.003,
        "freeze_check": {"first_update": True, "checkpoint": True},
    }


@dataclass
class FakeTrain:
    """Stands in for bhna.specialist_training.train_one. Honours resume like the real loop."""

    stop_after: int | None = None
    calls: list = field(default_factory=list)

    def __call__(self, model, op, seed, device, on_checkpoint, resume=None, *, log=print, _test_config=None):
        start = 0 if resume is None else int(resume["epoch"])
        call = {"op": op, "seed": seed, "device": device,
                "resume_epoch": None if resume is None else int(resume["epoch"]), "emitted": []}
        self.calls.append(call)
        for epoch in range(start + 1, EPOCHS[-1] + 1):
            log(f"epoch {epoch}")
            if epoch not in EPOCHS:
                continue
            state = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": {"step": epoch},
                "scheduler_state_dict": {"last_epoch": epoch},
                "epoch": epoch,
            }
            on_checkpoint(epoch, _metrics(epoch), state)
            call["emitted"].append(epoch)
            if self.stop_after == epoch:
                raise RuntimeError(f"simulated crash after ep{epoch}")
        return call


class Env:
    def __init__(self, root: Path, cfg: dict):
        self.root = root
        self.cfg = cfg
        self.ckpt = root / "checkpoints" / "phase3"
        self.results = root / "results" / "e2"
        self.queue = root / "queue"
        self.parent = root / "parent"
        self.selection = root / "selection.json"
        self.messages: list[str] = []

    def run(self, seed=0, op=0, train=None, selection=None, parent_loader=None):
        return mod.run_job(
            seed,
            op,
            checkpoint_dir=self.ckpt,
            results_dir=self.results,
            parent_dir=self.parent,
            device="cpu",
            queue_root=self.queue,
            selection_path=selection or self.selection,
            specialist_cls=FakeSpecialist,
            train_fn=train if train is not None else FakeTrain(),
            log=self.messages.append,
            parent_loader=parent_loader,
        )

    def record(self, seed=0, op=0, epoch=5) -> Path:
        return mod.result_path(self.results, seed, op, epoch)

    def checkpoint(self, seed=0, op=0, epoch=5) -> Path:
        return mod.checkpoint_path(self.ckpt, seed, op, epoch)

    def job_statuses(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted((self.queue / "jobs").glob("*/status.json"))]


def _write_mask(path: Path) -> str:
    u = torch.zeros(160, dtype=torch.bool)
    g1 = torch.zeros(160, dtype=torch.bool)
    g2 = torch.zeros(160, dtype=torch.bool)
    u[0:64] = True
    g1[64:112] = True
    g2[112:160] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"U": u, "G1": g1, "G2": g2}, path)
    return sha256_file(path)


@pytest.fixture
def cfg() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


@pytest.fixture
def env(tmp_path, monkeypatch, cfg) -> Env:
    e = Env(tmp_path, cfg)
    e.parent.mkdir(parents=True)
    # Legacy parent artifact for seed 0, pinned via the digest table so the real loader runs.
    parent_file = e.parent / "phase1_general_seed0.pt"
    torch.save({"config": cfg, "model_state_dict": BHNASubstrate(cfg).state_dict()}, parent_file)
    monkeypatch.setitem(bio.LEGACY_PHASE1_SHA256, 0, sha256_file(parent_file))

    entries = []
    for seed in (0, 1):
        mask_path = tmp_path / "masks" / f"mask_seed{seed}.pt"
        sha = _write_mask(mask_path)
        entries.append({"seed": seed, "mask_path": str(mask_path), "mask_sha256": sha})
    e.selection.write_text(json.dumps({"selected_arm": "activation", "selected_masks_by_seed": entries}))
    return e


# ---------------------------------------------------------------------------
# Full run, records and checkpoints
# ---------------------------------------------------------------------------

def test_full_run_creates_five_checkpoints_and_records(env):
    train = FakeTrain()
    result = env.run(train=train)

    assert result["status"] == "trained"
    assert result["published"] == list(EPOCHS)
    assert result["resumed_from"] is None
    assert len(train.calls) == 1 and train.calls[0]["resume_epoch"] is None
    parent = env.parent / "phase1_general_seed0.pt"
    mask_sha = json.loads(env.selection.read_text())["selected_masks_by_seed"][0]["mask_sha256"]

    for epoch in EPOCHS:
        cp = env.checkpoint(epoch=epoch)
        rec_path = env.record(epoch=epoch)
        assert cp.is_file(), f"missing checkpoint ep{epoch}"
        assert rec_path.is_file(), f"missing record ep{epoch}"

        rec = json.loads(rec_path.read_text())
        assert set(RUN_FIELDS) <= rec.keys()
        assert FLAT_FIELDS <= rec.keys()
        assert rec["experiment_id"] == "bhna_v1_e2"
        assert rec["phase"] == "phase3_specialists"
        assert rec["arm"] == "op0"
        assert rec["seed"] == 0 and rec["op"] == 0 and rec["epoch"] == epoch
        assert rec["val_atomic_r2"] == pytest.approx(_metrics(epoch)["val_atomic_r2"])
        assert rec["freeze_check"] == {"first_update": True, "checkpoint": True}
        assert rec["mask_sha256"] == mask_sha
        assert rec["checkpoint_path"] == str(cp)
        assert rec["checkpoint_sha256"] == sha256_file(cp)
        assert rec["parent_checkpoint_sha256"] == sha256_file(parent)
        assert (rec["active_params"], rec["total_params"], rec["active_flops"]) == ACTIVE_COUNTS
        assert rec["atomic_r2"] is None

        ckpt = load_checkpoint(cp, config=env.cfg, parent_checkpoint=parent)
        assert ckpt["epoch"] == epoch and ckpt["mask_sha256"] == mask_sha
        assert ckpt["metrics"]["val_atomic_r2"] == pytest.approx(_metrics(epoch)["val_atomic_r2"])
        assert "source_units" in ckpt and "model_state_dict" in ckpt
        assert "optimizer_state_dict" in ckpt and "scheduler_state_dict" in ckpt

    assert any("published ep40" in m for m in env.messages)


def test_second_run_reports_complete_without_training_or_new_queue_job(env):
    train = FakeTrain()
    env.run(train=train)
    env.messages.clear()

    result = env.run(train=train)

    assert result["status"] == "complete"
    assert len(train.calls) == 1
    assert any("already complete" in m for m in env.messages)
    assert len(env.job_statuses()) == 1


def test_deleted_record_is_republished_without_retraining(env):
    train = FakeTrain()
    env.run(train=train)
    cp25_sha = sha256_file(env.checkpoint(epoch=25))
    original = json.loads(env.record(epoch=25).read_text())
    env.record(epoch=25).unlink()

    result = env.run(train=train)

    assert result["status"] == "complete"
    assert result["republished"] == [25]
    assert len(train.calls) == 1, "republish must not call train_fn"
    rec = json.loads(env.record(epoch=25).read_text())
    assert rec["checkpoint_sha256"] == cp25_sha == sha256_file(env.checkpoint(epoch=25))
    assert rec["val_atomic_r2"] == original["val_atomic_r2"]
    assert rec["mask_sha256"] == original["mask_sha256"]
    assert rec["freeze_check"] == original["freeze_check"]


def test_partial_run_resumes_from_latest_checkpoint(env):
    crashing = FakeTrain(stop_after=10)
    with pytest.raises(RuntimeError, match="simulated crash after ep10"):
        env.run(train=crashing)

    assert env.checkpoint(epoch=5).is_file() and env.checkpoint(epoch=10).is_file()
    assert not env.checkpoint(epoch=15).exists()
    assert not env.record(epoch=15).exists()
    before = {e: sha256_file(env.checkpoint(epoch=e)) for e in (5, 10)}

    resumed = FakeTrain()
    result = env.run(train=resumed)

    assert result["status"] == "trained"
    assert result["resumed_from"] == 10
    assert len(resumed.calls) == 1
    assert resumed.calls[0]["resume_epoch"] == 10
    assert resumed.calls[0]["emitted"] == [15, 25, 40]
    assert any("resuming from ep10" in m for m in env.messages)
    # Earlier checkpoints are never rewritten.
    assert {e: sha256_file(env.checkpoint(epoch=e)) for e in (5, 10)} == before
    assert all(env.record(epoch=e).is_file() for e in EPOCHS)


def test_mask_sha_mismatch_raises_before_admission(env):
    data = json.loads(env.selection.read_text())
    data["selected_masks_by_seed"][0]["mask_sha256"] = "0" * 64
    env.selection.write_text(json.dumps(data))
    train = FakeTrain()

    with pytest.raises(ValueError, match="mask SHA256 mismatch"):
        env.run(train=train)

    assert train.calls == []
    assert env.job_statuses() == []


def test_queue_status_succeeded_and_logs_written(env):
    env.run()

    statuses = env.job_statuses()
    assert len(statuses) == 1
    assert statuses[0]["status"] == "succeeded"
    assert statuses[0]["detail"] == "trained"
    assert statuses[0]["owner"] == "03_train_specialists"
    assert statuses[0]["threads"] == 1
    job_log = next((env.queue / "jobs").glob("*/job.log"))
    text = job_log.read_text()
    assert "published ep40" in text and "epoch 40" in text


def test_exception_marks_queue_failed(env):
    with pytest.raises(RuntimeError):
        env.run(train=FakeTrain(stop_after=5))

    statuses = env.job_statuses()
    assert [s["status"] for s in statuses] == ["failed"]
    assert statuses[0]["detail"].startswith("RuntimeError: simulated crash after ep5")


def test_existing_checkpoint_is_never_overwritten(env):
    class DoubleEmit(FakeTrain):
        def __call__(self, model, op, seed, device, on_checkpoint, resume=None, *, log=print, _test_config=None):
            state = {"model_state_dict": model.state_dict(), "optimizer_state_dict": {},
                     "scheduler_state_dict": {}, "epoch": 5}
            on_checkpoint(5, _metrics(5), state)
            on_checkpoint(5, _metrics(5), state)

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        env.run(train=DoubleEmit())
    assert [s["status"] for s in env.job_statuses()] == ["failed"]


def test_unexpected_checkpoint_epoch_rejected(env):
    class BadEpoch(FakeTrain):
        def __call__(self, model, op, seed, device, on_checkpoint, resume=None, *, log=print, _test_config=None):
            on_checkpoint(7, _metrics(7), {"model_state_dict": {}, "epoch": 7})

    with pytest.raises(ValueError, match="unexpected checkpoint epoch 7"):
        env.run(train=BadEpoch())


def test_train_returning_early_is_an_error(env):
    class EarlyReturn(FakeTrain):
        def __call__(self, model, op, seed, device, on_checkpoint, resume=None, *, log=print, _test_config=None):
            state = {"model_state_dict": model.state_dict(), "optimizer_state_dict": {},
                     "scheduler_state_dict": {}, "epoch": 5}
            on_checkpoint(5, _metrics(5), state)
            return {}

    with pytest.raises(RuntimeError, match="returned before ep40"):
        env.run(train=EarlyReturn())
    assert [s["status"] for s in env.job_statuses()] == ["failed"]


# ---------------------------------------------------------------------------
# Parent loading, helpers and CLI
# ---------------------------------------------------------------------------

def test_load_parent_uses_pinned_digest_and_strict_load(env, cfg):
    parent = env.parent / "phase1_general_seed0.pt"
    substrate, config = mod.load_parent(parent, seed=0)
    assert config == cfg
    assert isinstance(substrate, BHNASubstrate)


def test_load_parent_rejects_unpinned_digest(tmp_path, cfg):
    parent = tmp_path / "phase1_general_seed0.pt"
    torch.save({"config": cfg, "model_state_dict": BHNASubstrate(cfg).state_dict()}, parent)
    with pytest.raises(ValueError, match="digest mismatch"):
        mod.load_parent(parent, seed=0)


def test_load_parent_is_strict(tmp_path, monkeypatch, cfg):
    parent = tmp_path / "phase1_general_seed0.pt"
    state = BHNASubstrate(cfg).state_dict()
    state.pop(next(iter(state)))
    torch.save({"config": cfg, "model_state_dict": state}, parent)
    monkeypatch.setitem(bio.LEGACY_PHASE1_SHA256, 0, sha256_file(parent))
    with pytest.raises(RuntimeError):
        mod.load_parent(parent, seed=0)


def test_scan_ignores_temp_files_and_unknown_epochs(tmp_path):
    jdir = mod.job_dir(tmp_path, 0, 0)
    jdir.mkdir(parents=True)
    for name in ("ep5.pt", "ep10.pt", ".ep15.pt.abc", "ep7.pt", "notes.txt"):
        (jdir / name).write_bytes(b"x")
    found = mod.scan_checkpoints(jdir)
    assert sorted(found) == [5, 10]


def test_plan_resume_reports_missing_records_and_latest(tmp_path):
    ckpt, res = tmp_path / "c", tmp_path / "r"
    jdir = mod.job_dir(ckpt, 1, 2)
    jdir.mkdir(parents=True)
    (jdir / "ep5.pt").write_bytes(b"x")
    (jdir / "ep10.pt").write_bytes(b"x")
    res.mkdir()
    (res / "seed1_op2_ep5.json").write_text("{}")
    plan = mod.plan_resume(ckpt, res, 1, 2)
    assert plan["latest"] == 10
    assert plan["missing_records"] == [10]
    assert mod.job_is_complete(ckpt, res, 1, 2) is False


def test_publish_record_requires_stored_metrics(tmp_path, cfg):
    with pytest.raises(ValueError, match="missing"):
        mod.publish_record(
            tmp_path, seed=0, op=0, epoch=5, metrics={"val_atomic_r2": 0.5},
            checkpoint_path=tmp_path / "ep5.pt", parent_path=tmp_path / "p.pt", config=cfg,
            mask_sha256="ab", device="cpu", git_sha="abc", active_counts=ACTIVE_COUNTS,
            wall_time_s=0.0,
        )


def test_resolve_device_rules(monkeypatch):
    assert mod.resolve_device("cpu") == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert mod.resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="MPS is not available"):
        mod.resolve_device("mps")
    with pytest.raises(ValueError):
        mod.resolve_device("cuda")


def test_validate_job_rejects_out_of_range():
    with pytest.raises(ValueError):
        mod.validate_job(5, 0)
    with pytest.raises(ValueError):
        mod.validate_job(0, 6)


def test_selection_file_lists_every_e1_seed():
    seeds = sorted(int(e["seed"]) for e in json.loads(SELECTION_PATH.read_text())["selected_masks_by_seed"])
    assert seeds == [0, 1, 2, 3, 4]


def test_main_all_runs_thirty_jobs_in_order(monkeypatch, tmp_path):
    calls = []

    def fake_run_job(seed, op, **kwargs):
        calls.append((seed, op, kwargs["device"], kwargs["queue_root"]))
        return {"status": "complete"}

    monkeypatch.setattr(mod, "run_job", fake_run_job)
    assert mod.main(["--all", "--device", "cpu", "--queue", str(tmp_path / "q")]) == 0
    assert calls == [(s, o, "cpu", tmp_path / "q") for s in range(5) for o in range(6)]
    assert torch.get_num_threads() == 1


def test_main_single_job_forwards_paths(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(mod, "run_job", lambda seed, op, **kw: calls.append((seed, op, kw)) or {})
    rc = mod.main(["--seed", "2", "--op", "4", "--device", "cpu", "--checkpoint-dir", str(tmp_path / "c"),
                   "--results-dir", str(tmp_path / "r"), "--parent-dir", str(tmp_path / "p"),
                   "--queue", str(tmp_path / "q")])
    assert rc == 0
    seed, op, kw = calls[0]
    assert (seed, op) == (2, 4)
    assert kw["checkpoint_dir"] == tmp_path / "c"
    assert kw["results_dir"] == tmp_path / "r"
    assert kw["parent_dir"] == tmp_path / "p"
    assert kw["queue_root"] == tmp_path / "q"
    assert kw["selection_path"] == mod.DEFAULT_SELECTION


@pytest.mark.parametrize(
    "argv",
    [
        ["--seed", "0"],
        ["--op", "0"],
        ["--all", "--seed", "0", "--op", "0"],
        ["--seed", "5", "--op", "0"],
        ["--seed", "0", "--op", "6"],
        ["--seed", "0", "--op", "0", "--device", "cuda"],
    ],
)
def test_main_rejects_invalid_arguments(argv, monkeypatch):
    monkeypatch.setattr(mod, "run_job", lambda *a, **k: pytest.fail("run_job must not be called"))
    with pytest.raises(SystemExit) as excinfo:
        mod.main(argv)
    assert excinfo.value.code == 2


def test_a4_allocation_passes_private_slice_and_records_fields(env):
    from bhna.specialists import ALLOCATION_A4

    seen: list[tuple[int, object]] = []

    class TrackingFakeSpecialist(FakeSpecialist):
        def __init__(self, substrate, masks, op, seed, *, private=None):
            super().__init__(substrate, masks, op, seed)
            seen.append((op, private))

    result = mod.run_job(
        0,
        4,
        checkpoint_dir=env.ckpt,
        results_dir=env.results,
        parent_dir=env.parent,
        device="cpu",
        queue_root=env.queue,
        selection_path=env.selection,
        specialist_cls=TrackingFakeSpecialist,
        train_fn=FakeTrain(),
        log=env.messages.append,
        allocation="a4",
    )
    assert result["status"] == "trained"
    assert seen == [(4, ALLOCATION_A4[4])]

    cp = load_checkpoint(
        env.checkpoint(seed=0, op=4, epoch=EPOCHS[-1]),
        parent_checkpoint=env.parent / "phase1_general_seed0.pt",
    )
    assert cp["allocation"] == "a4"
    assert cp["private_slice"] == list(ALLOCATION_A4[4])

    rec = json.loads(env.record(seed=0, op=4, epoch=EPOCHS[-1]).read_text())
    assert rec["experiment_id"] == "bhna_v1_a4"
    assert rec["allocation"] == "a4"
    assert rec["private_start"] == ALLOCATION_A4[4][0]
    assert rec["private_end"] == ALLOCATION_A4[4][1]
