#!/usr/bin/env python3
"""Amendment A8 / A9 in-context operation inference: train an op inferrer per back end, evaluate chains.

Per seed S (0..9) and arm in {spec_ic, dense_ic, moe_ic} (A8, frozen back ends), or
{spec_ft, dense_ft, moe_ft} with ``--finetune`` (A9, back ends jointly fine-tuned):
  - rebuild the back end from the already-selected checkpoints
      spec    A4 width-allocated specialists (SpecIC), selection from results/a4_spec
              (seeds 0-4) or results/rep/a4_spec (seeds 5-9)
      dense   A2 dense control (InputIC over DenseControl), results/a2_dense or results/rep/a2_dense
      moe     A6 moe_top1 (InputIC over SubstrateMoE, top_k=1), results/a6_routing or results/rep/a6_routing
  - A8: train only the DemoInferrer on the task loss (ICModel; backend bitwise frozen)
  - A9: train the DemoInferrer and the back end's allowed coordinates jointly (ICModel finetune=True;
        AdamW groups at lr 0.003 / 0.001; everything else in the back end bitwise frozen)
  - save the inferrer (and, for A9, the back end's trainable state), evaluate on CPU, write one record per seed and arm

Artifacts (under --out and --checkpoint-dir; existing files are never overwritten):
  checkpoint-dir/seed{S}/{arm}.pt   inferrer state with provenance (A9: plus backend trainable state)
  out/seed{S}_{arm}.json            updates, op accuracy, per-op R^2, depth scores, slope, backend shas
  out/summary.json                  per arm per depth describe, paired contrasts with primary verdicts at depths 2 and 8,
                                    cost of inference (arm - oracle), op accuracy mean/SD
                                    A8: spec_ic - dense_ic and spec_ic - moe_ic
                                    A9: spec_ft - dense_ft and spec_ft - moe_ft, plus arm_ft - arm_ic (A8 records
                                        results/a8_incontext/seed{S}_{arm}_ic.json per arm and depth) and the
                                        number of seeds with an op collapse (mean op accuracy < 0.95)

Defaults: A8 out results/a8_incontext, checkpoints checkpoints/a8_incontext;
A9 (--finetune) out results/a9_finetune, checkpoints checkpoints/a9_finetune.

Each seed and arm runs as one admission-queue job (max_jobs=1, threads_per_job=1).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.admission import AdmissionQueue  # noqa: E402
from bhna.chain_eval import DEPTHS  # noqa: E402
from bhna.data import NUM_ACTIVE_OPS  # noqa: E402
from bhna.dense_control import DenseControl, a2_verdict  # noqa: E402
from bhna.incontext import BACKEND_LR, DemoInferrer, ICModel, InputIC, SpecIC, eval_ic, train_ic  # noqa: E402
from bhna.io import load_checkpoint, save_checkpoint, sha256_file  # noqa: E402
from bhna.routing_baselines import SubstrateMoE  # noqa: E402
from bhna.specialists import ALLOCATION_A4, Specialist  # noqa: E402

EXPERIMENT_ID = "bhna_v1_a8_incontext"
A9_EXPERIMENT_ID = "bhna_v1_a9_incontext_finetune"
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(10))
ARMS_IC: tuple[str, ...] = ("spec_ic", "dense_ic", "moe_ic")
ARMS_FT: tuple[str, ...] = ("spec_ft", "dense_ft", "moe_ft")
ARMS: tuple[str, ...] = ARMS_IC  # A8 arm set (unchanged name)
IC_TO_FT: dict[str, str] = dict(zip(ARMS_IC, ARMS_FT))
FT_TO_IC: dict[str, str] = {ft: ic for ic, ft in IC_TO_FT.items()}
CONTRASTS: dict[str, tuple[str, str]] = {
    "spec_ic_minus_dense_ic": ("spec_ic", "dense_ic"),
    "spec_ic_minus_moe_ic": ("spec_ic", "moe_ic"),
}
CONTRASTS_FT: dict[str, tuple[str, str]] = {
    "spec_ft_minus_dense_ft": ("spec_ft", "dense_ft"),
    "spec_ft_minus_moe_ft": ("spec_ft", "moe_ft"),
}
VERDICT_DEPTHS: tuple[int, ...] = (2, 8)
DEPTH_KEYS: tuple[str, ...] = tuple(str(d) for d in DEPTHS)
K_DEFAULT = 4
EPOCHS_DEFAULT = 10
N_TRAIN_DEFAULT = 60_000
N_EVAL_DEFAULT = 4000
TINY_EPOCHS = 1
TINY_N_TRAIN = 512
OP_COLLAPSE_THRESHOLD = 0.95

DEFAULT_OUT = ROOT / "results" / "a8_incontext"
DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "a8_incontext"
DEFAULT_OUT_A9 = ROOT / "results" / "a9_finetune"
DEFAULT_CHECKPOINT_DIR_A9 = ROOT / "checkpoints" / "a9_finetune"
A8_RESULTS_DIR = ROOT / "results" / "a8_incontext"
DEFAULT_QUEUE = ROOT / "campaign" / "queue"

_VERDICT_RELABEL: dict[str, str] = {
    "Specialization beyond capacity": "Specialists better",
    "Capacity explains the A1 gain": "Equivalent",
    "Dense better": "Comparator better",
    "Inconclusive": "Inconclusive",
}


def relabel_a8_verdict(raw_verdict: str) -> str:
    """Map ``a2_verdict`` labels to Amendment A8 (and A9, same thresholds and labels) labels."""
    if raw_verdict not in _VERDICT_RELABEL:
        raise ValueError(f"unexpected a2_verdict label {raw_verdict!r}")
    return _VERDICT_RELABEL[raw_verdict]


def ic_arm(arm: str) -> str:
    """Frozen (A8) arm name behind an arm name: ``spec_ft`` -> ``spec_ic``; IC names map to themselves."""
    return FT_TO_IC.get(arm, arm)


def resolve_arms(requested: Sequence[str] | None, *, finetune: bool) -> list[str]:
    """Return the arm names to run.

    Without ``finetune`` only IC arm names are valid. With ``finetune`` IC names are mapped to their
    fine-tuned names (``spec_ic`` -> ``spec_ft``) and FT names are accepted as given.
    """
    if requested is None:
        return list(ARMS_FT if finetune else ARMS_IC)
    out: list[str] = []
    for arm in requested:
        if finetune:
            if arm in IC_TO_FT:
                arm = IC_TO_FT[arm]
            elif arm not in ARMS_FT:
                raise ValueError(f"unknown arm {arm!r} for --finetune; choose from {list(ARMS_FT)}")
        else:
            if arm in ARMS_FT:
                raise ValueError(f"arm {arm!r} requires --finetune")
            if arm not in ARMS_IC:
                raise ValueError(f"unknown arm {arm!r}; choose from {list(ARMS_IC)}")
        out.append(arm)
    return out


def default_paths(finetune: bool) -> tuple[Path, Path]:
    """Return ``(out, checkpoint_dir)`` defaults for the A8 or A9 run."""
    if finetune:
        return DEFAULT_OUT_A9, DEFAULT_CHECKPOINT_DIR_A9
    return DEFAULT_OUT, DEFAULT_CHECKPOINT_DIR


def _load_eval_module():
    path = ROOT / "scripts" / "03b_eval_chains.py"
    spec = importlib.util.spec_from_file_location("eval_chains_03b", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval_module()


# ---------------------------------------------------------------------------
# Artifact sources per seed group
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeedSources:
    parent_dir: Path
    e1_selection: Path
    a4_selection: Path
    a2_dir: Path
    a6_dir: Path
    a6_ckpt_root: Path
    a4_eval_dir: Path


def sources_for_seed(seed: int) -> SeedSources:
    """Seeds 0-4 use the original campaign artifacts; seeds 5-9 the replication artifacts."""
    if 0 <= seed <= 4:
        return SeedSources(
            parent_dir=ROOT / "checkpoints",
            e1_selection=ROOT / "results" / "e1_final" / "selection.json",
            a4_selection=ROOT / "results" / "a4_spec" / "selection.json",
            a2_dir=ROOT / "results" / "a2_dense",
            a6_dir=ROOT / "results" / "a6_routing",
            a6_ckpt_root=ROOT / "checkpoints" / "a6_routing",
            a4_eval_dir=ROOT / "results" / "a4_eval",
        )
    if 5 <= seed <= 9:
        return SeedSources(
            parent_dir=ROOT / "checkpoints" / "rep_phase1",
            e1_selection=ROOT / "results" / "rep" / "e1" / "selection.json",
            a4_selection=ROOT / "results" / "rep" / "a4_spec" / "selection.json",
            a2_dir=ROOT / "results" / "rep" / "a2_dense",
            a6_dir=ROOT / "results" / "rep" / "a6_routing",
            a6_ckpt_root=ROOT / "checkpoints" / "rep_a6",
            a4_eval_dir=ROOT / "results" / "rep" / "a4_eval",
        )
    raise ValueError(f"seed must be in 0..9, got {seed}")


def _resolve(raw: str, base: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else base / path


# ---------------------------------------------------------------------------
# Back-end construction (verified against recorded digests)
# ---------------------------------------------------------------------------

def _build_spec_backend(seed: int, src: SeedSources, parent: Mapping[str, Any], masks: Mapping[str, torch.Tensor],
                        mask_sha: str) -> tuple[nn.Module, dict[str, Any]]:
    selection = json.loads(src.a4_selection.read_text(encoding="utf-8"))
    matches = [e for e in selection.get("seeds", []) if int(e["seed"]) == seed]
    if len(matches) != 1:
        raise ValueError(f"A4 selection has {len(matches)} entries for seed {seed}")
    entry = matches[0]
    epoch = int(entry["epoch"])
    by_op = {int(s["op"]): s for s in entry["specialists"]}
    if set(by_op) != set(range(NUM_ACTIVE_OPS)):
        raise ValueError(f"seed {seed}: A4 selection must list ops 0..{NUM_ACTIVE_OPS - 1}")

    specialists: dict[int, nn.Module] = {}
    shas: dict[str, str] = {}
    for op in range(NUM_ACTIVE_OPS):
        item = by_op[op]
        cp = _resolve(str(item["checkpoint_path"]), src.a4_selection.parent)
        actual = sha256_file(cp)
        if actual != str(item["checkpoint_sha256"]):
            raise ValueError(f"seed {seed} op {op}: A4 checkpoint SHA256 mismatch ({cp})")
        data = load_checkpoint(cp, config=parent["config"], parent_checkpoint=parent["path"])
        for key, expected in (("seed", seed), ("op", op), ("epoch", epoch), ("mask_sha256", mask_sha)):
            if data.get(key) != expected:
                raise ValueError(f"seed {seed} op {op}: checkpoint {key}={data.get(key)!r}, expected {expected!r}")
        spec = Specialist(EVAL.build_substrate(parent), masks, op, seed, private=ALLOCATION_A4[op])
        spec.load_state_dict(data["model_state_dict"], strict=True)
        specialists[op] = spec.float().eval()
        shas[str(op)] = actual
    return SpecIC(specialists), {"epoch": epoch, "checkpoint_sha256": shas}


def _build_dense_backend(seed: int, src: SeedSources, parent: Mapping[str, Any], masks: Mapping[str, torch.Tensor],
                         mask_sha: str) -> tuple[nn.Module, dict[str, Any]]:
    rec = json.loads((src.a2_dir / f"seed{seed}.json").read_text(encoding="utf-8"))
    ck = rec["checkpoint"]
    path = _resolve(str(ck["path"]), src.a2_dir)
    actual = sha256_file(path)
    if actual != str(ck["sha256"]):
        raise ValueError(f"seed {seed}: dense checkpoint SHA256 mismatch ({path})")
    data = load_checkpoint(path, config=parent["config"], parent_checkpoint=parent["path"])
    if data.get("mask_sha256") != mask_sha:
        raise ValueError(f"seed {seed}: dense checkpoint mask_sha256 mismatch")
    model = DenseControl(EVAL.build_substrate(parent), masks, seed)
    model.load_state_dict(data["model_state_dict"], strict=True)
    return InputIC(model.float().eval()), {"checkpoint_sha256": actual}


def _build_moe_backend(seed: int, src: SeedSources, parent: Mapping[str, Any], masks: Mapping[str, torch.Tensor],
                       mask_sha: str) -> tuple[nn.Module, dict[str, Any]]:
    rec = json.loads((src.a6_dir / f"seed{seed}_moe_top1.json").read_text(encoding="utf-8"))
    epoch = int(rec["epoch"])
    path = src.a6_ckpt_root / f"seed{seed}" / "moe_top1" / f"ep{epoch}.pt"
    actual = sha256_file(path)
    if actual != str(rec["checkpoint_sha256"]):
        raise ValueError(f"seed {seed}: moe_top1 checkpoint SHA256 mismatch ({path})")
    data = load_checkpoint(path, config=parent["config"], parent_checkpoint=parent["path"])
    if data.get("mask_sha256") != mask_sha:
        raise ValueError(f"seed {seed}: moe_top1 checkpoint mask_sha256 mismatch")
    model = SubstrateMoE(EVAL.build_substrate(parent), masks, seed, top_k=1)
    model.load_state_dict(data["model_state_dict"], strict=True)
    return InputIC(model.float().eval()), {"epoch": epoch, "checkpoint_sha256": actual}


_BACKEND_BUILDERS: dict[str, Callable[..., tuple[nn.Module, dict[str, Any]]]] = {
    "spec_ic": _build_spec_backend,
    "dense_ic": _build_dense_backend,
    "moe_ic": _build_moe_backend,
}


def build_backend(arm: str, seed: int) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    """Return ``(back end, provenance, parent)``; provenance holds parent and mask digests and checkpoint shas.

    The back end is the selected checkpoint in eval mode; ``ICModel`` decides what trains (A8 frozen, A9 allowed).
    """
    base = ic_arm(arm)
    if base not in _BACKEND_BUILDERS:
        raise ValueError(f"unknown arm {arm!r}")
    src = sources_for_seed(seed)
    parent = EVAL.load_parent(src.parent_dir, seed)
    masks, mask_sha = EVAL.load_e1_mask(src.e1_selection, seed)
    backend, info = _BACKEND_BUILDERS[base](seed, src, parent, masks, mask_sha)
    provenance = {
        "parent_checkpoint": parent["path"].name,
        "parent_checkpoint_sha256": parent["sha256"],
        "mask_sha256": mask_sha,
        **info,
    }
    return backend, provenance, parent


def oracle_depths(arm: str, seed: int) -> dict[str, float]:
    """Chain log10 FVU of the same back end with the true op one-hot (cost-of-inference reference).

    For A9 arms this is the frozen A4/A2/A6/A7 oracle of the matching IC back end.
    """
    src = sources_for_seed(seed)
    base = ic_arm(arm)
    if base == "spec_ic":
        path = src.a4_eval_dir / f"seed{seed}.json"
    elif base == "dense_ic":
        path = src.a2_dir / f"seed{seed}.json"
    elif base == "moe_ic":
        path = src.a6_dir / f"seed{seed}_moe_top1.json"
    else:
        raise ValueError(f"unknown arm {arm!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {d: float(data["depths"][d]["log10_fvu"]) for d in DEPTH_KEYS}


def load_a8_records(arms: Sequence[str], seeds: Sequence[int]) -> dict[str, dict[int, dict[str, Any]]]:
    """A8 frozen-back-end records for the IC counterparts of ``arms``: ``results/a8_incontext/seed{S}_{ic}.json``."""
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for arm in arms:
        ic = ic_arm(arm)
        out[ic] = {}
        for seed in seeds:
            path = A8_RESULTS_DIR / f"seed{seed}_{ic}.json"
            out[ic][seed] = json.loads(path.read_text(encoding="utf-8"))
    return out


# ---------------------------------------------------------------------------
# Per seed-arm run
# ---------------------------------------------------------------------------

def _write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def resolve_device(name: str) -> str:
    if name == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "cpu":
        return "cpu"
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested but MPS is not available")
        return "mps"
    raise ValueError(f"unknown device {name!r}")


def _trainable_masks(model: ICModel) -> dict[str, torch.Tensor]:
    """A9: back-end allowed masks keyed by the back end's own parameter names."""
    return {name.removeprefix("backend."): mask for name, mask in model.backend_allowed_masks().items()}


def run_seed_arm(
    seed: int,
    arm: str,
    *,
    device: str,
    out_dir: Path,
    checkpoint_dir: Path,
    queue_dir: Path,
    k: int,
    epochs: int,
    n_train: int,
    n_eval: int,
    tiny: bool,
) -> dict[str, Any]:
    """Train and evaluate one seed and arm. ``*_ft`` arms are A9 (back end fine-tuned), others A8 (frozen)."""
    finetune = arm in FT_TO_IC
    if not finetune and arm not in ARMS_IC:
        raise ValueError(f"unknown arm {arm!r}")
    label = "a9" if finetune else "a8"
    experiment_id = A9_EXPERIMENT_ID if finetune else EXPERIMENT_ID
    out_path = out_dir / f"seed{seed}_{arm}.json"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = checkpoint_dir / f"seed{seed}" / f"{arm}.pt"
    if ckpt_path.exists():
        raise FileExistsError(f"checkpoint exists without a record, refusing to overwrite: {ckpt_path}")

    queue = AdmissionQueue(queue_dir, max_jobs=1, threads_per_job=1)
    job_id = queue.acquire(owner="05_incontext", job_id=f"{label}_{arm}_s{seed}_{int(time.time())}")
    status, detail = "failed", "not finished"
    try:
        t0 = time.perf_counter()
        backend, prov, parent = build_backend(arm, seed)

        model = ICModel(DemoInferrer(seed), backend, finetune=finetune)
        train_info = train_ic(
            model, seed, device, epochs=epochs, n_train=n_train, k=k,
            finetune=finetune, backend_lr=BACKEND_LR,
        )

        model.cpu()
        inferrer_state = {key: val.detach().cpu() for key, val in model.inferrer.state_dict().items()}
        payload: dict[str, Any] = {
            "model_state_dict": inferrer_state,
            "seed": seed,
            "arm": arm,
            "k": k,
            "epochs": epochs,
            "n_train": n_train,
            "updates": train_info["updates"],
            "final_train_loss": train_info["final_train_loss"],
            "backend_checkpoint_sha256": prov.get("checkpoint_sha256"),
            "mask_sha256": prov["mask_sha256"],
        }
        trainable_coords = 0
        if finetune:
            trainable = _trainable_masks(model)
            backend_state = model.backend.state_dict()
            trainable_coords = sum(int(mask.sum()) for mask in trainable.values())
            payload.update({
                "finetune": True,
                "backend_lr": BACKEND_LR,
                "backend_trainable_names": sorted(trainable),
                "backend_trainable_coordinates": int(trainable_coords),
                "backend_trainable_state_dict": {
                    name: backend_state[name].detach().cpu().clone() for name in sorted(trainable)
                },
            })
        save_checkpoint(ckpt_path, payload, config=parent["config"], parent_checkpoint=parent["path"])

        ev = eval_ic(model, seed, k, n_eval=n_eval)
        record: dict[str, Any] = {
            "experiment_id": experiment_id,
            "arm": arm,
            "seed": seed,
            "k": k,
            "epochs": epochs,
            "n_train": n_train,
            "n_eval": n_eval,
            "tiny": bool(tiny),
            "device": device,
            "updates": train_info["updates"],
            "final_train_loss": train_info["final_train_loss"],
            "op_accuracy": ev["op_accuracy"],
            "op_accuracy_mean": ev["op_accuracy_mean"],
            "per_op_r2": ev["per_op_r2"],
            "depths": ev["depths"],
            "slope": ev["slope"],
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": sha256_file(ckpt_path),
            "backend": prov,
            "wall_time_s": float(time.perf_counter() - t0),
        }
        if finetune:
            record.update({
                "finetune": True,
                "backend_lr": BACKEND_LR,
                "backend_trainable_coordinates": int(trainable_coords),
            })
        _write_new_json(out_path, record)
        status, detail = "succeeded", f"updates {train_info['updates']}"
        print(
            f"[{label}] seed={seed} arm={arm} updates={train_info['updates']} "
            f"op_acc={ev['op_accuracy_mean']:.4f} log10_fvu@2={ev['depths']['2']['log10_fvu']:.4f} "
            f"log10_fvu@8={ev['depths']['8']['log10_fvu']:.4f}",
            flush=True,
        )
        return record
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        queue.finish(job_id, status, detail)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def build_summary(
    records: Mapping[str, Mapping[int, Mapping[str, Any]]],
    oracles: Mapping[str, Mapping[int, Mapping[str, float]]],
    *,
    git_sha: str,
    k: int,
    epochs: int,
    n_train: int,
    tiny: bool,
    finetune: bool = False,
    a8_records: Mapping[str, Mapping[int, Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Summary for A8 (``finetune=False``) or A9 (``finetune=True``, arms named ``*_ft``).

    A9 additionally reports ``arm_ft - arm_ic`` against ``a8_records`` (keyed by IC arm name) and
    the per-arm op-collapse count (mean op accuracy below ``OP_COLLAPSE_THRESHOLD``).
    """
    contrast_map = CONTRASTS_FT if finetune else CONTRASTS
    arms_summary: dict[str, Any] = {}
    for arm, by_seed in records.items():
        present = sorted(by_seed)
        if not present:
            continue
        arms_summary[arm] = {
            "seeds": present,
            "depths": {
                d: EVAL.describe([float(by_seed[s]["depths"][d]["log10_fvu"]) for s in present])
                for d in DEPTH_KEYS
            },
            "slope": EVAL.describe([float(by_seed[s]["slope"]) for s in present]),
            "op_accuracy_mean": EVAL.describe([float(by_seed[s]["op_accuracy_mean"]) for s in present]),
            "op_accuracy": {
                str(op): EVAL.describe([float(by_seed[s]["op_accuracy"][str(op)]) for s in present])
                for op in range(NUM_ACTIVE_OPS)
            },
            "per_op_r2": {
                str(op): EVAL.describe([float(by_seed[s]["per_op_r2"][str(op)]) for s in present])
                for op in range(NUM_ACTIVE_OPS)
            },
            "updates": int(by_seed[present[0]]["updates"]),
        }
        if finetune:
            collapsed = [s for s in present if float(by_seed[s]["op_accuracy_mean"]) < OP_COLLAPSE_THRESHOLD]
            arms_summary[arm]["op_collapse"] = {
                "threshold": OP_COLLAPSE_THRESHOLD,
                "count": len(collapsed),
                "seeds": collapsed,
            }

    contrasts: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    for name, (lhs_arm, rhs_arm) in contrast_map.items():
        if lhs_arm not in records or rhs_arm not in records:
            continue
        lhs, rhs = records[lhs_arm], records[rhs_arm]
        both = sorted(set(lhs) & set(rhs))
        stats_by_depth: dict[str, Any] = {"seeds": both}
        for d in DEPTH_KEYS:
            stats_by_depth[d] = EVAL.paired_stats(
                [float(lhs[s]["depths"][d]["log10_fvu"]) - float(rhs[s]["depths"][d]["log10_fvu"]) for s in both]
            )
        contrasts[name] = stats_by_depth
        verdicts[name] = {}
        for d in VERDICT_DEPTHS:
            ds = str(d)
            if len(both) < 2:
                verdicts[name][ds] = {"raw_verdict": None, "verdict": None, "reason": "needs n >= 2 paired seeds"}
                continue
            raw = a2_verdict(stats_by_depth[ds])
            verdicts[name][ds] = {"raw_verdict": raw, "verdict": relabel_a8_verdict(raw)}

    cost: dict[str, Any] = {}
    for arm, by_seed in records.items():
        if not by_seed:
            continue
        seeds = sorted(by_seed)
        cost[arm] = {
            d: EVAL.describe([
                float(by_seed[s]["depths"][d]["log10_fvu"]) - float(oracles[arm][s][d]) for s in seeds
            ])
            for d in DEPTH_KEYS
        }
        cost[arm]["seeds"] = seeds

    summary: dict[str, Any] = {
        "experiment_id": A9_EXPERIMENT_ID if finetune else EXPERIMENT_ID,
        "git_sha": git_sha,
        "tiny": bool(tiny),
        "k": int(k),
        "epochs": int(epochs),
        "n_train": int(n_train),
        "seeds": sorted({s for by_seed in records.values() for s in by_seed}),
        "arms": arms_summary,
        "contrasts_log10_fvu": contrasts,
        "primary_verdict": verdicts,
        "cost_of_inference_log10_fvu": cost,
    }
    if finetune:
        ft_minus_ic: dict[str, Any] = {}
        if a8_records is not None:
            for arm, by_seed in records.items():
                if not by_seed:
                    continue
                ic = ic_arm(arm)
                ref = a8_records.get(ic, {})
                seeds = sorted(set(by_seed) & set(ref))
                if not seeds:
                    continue
                entry: dict[str, Any] = {"a8_arm": ic, "seeds": seeds}
                for d in DEPTH_KEYS:
                    entry[d] = EVAL.describe([
                        float(by_seed[s]["depths"][d]["log10_fvu"]) - float(ref[s]["depths"][d]["log10_fvu"])
                        for s in seeds
                    ])
                ft_minus_ic[arm] = entry
        summary.update({
            "finetune": True,
            "backend_lr": BACKEND_LR,
            "ft_minus_ic_log10_fvu": ft_minus_ic,
        })
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Amendment A8 / A9 in-context operation inference")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument(
        "--arms", nargs="+", choices=ARMS_IC + ARMS_FT, default=None,
        help="A8: spec_ic dense_ic moe_ic (default). With --finetune: spec_ft dense_ft moe_ft (IC names map to FT).",
    )
    p.add_argument("--finetune", action="store_true", help="A9: jointly fine-tune the back end's allowed coordinates")
    p.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    p.add_argument("--out", type=Path, default=None, help="default: results/a8_incontext, or results/a9_finetune with --finetune")
    p.add_argument(
        "--checkpoint-dir", type=Path, default=None,
        help="default: checkpoints/a8_incontext, or checkpoints/a9_finetune with --finetune",
    )
    p.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    p.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    torch.set_num_threads(1)
    parser = build_parser()
    args = parser.parse_args(argv)
    seeds = list(args.seeds)
    if any(s < 0 or s > 9 for s in seeds) or len(set(seeds)) != len(seeds):
        parser.error("--seeds must be unique integers in 0..9")
    try:
        arms = resolve_arms(args.arms, finetune=bool(args.finetune))
    except ValueError as exc:
        parser.error(str(exc))
    default_out, default_ckpt = default_paths(bool(args.finetune))
    out_dir = args.out if args.out is not None else default_out
    checkpoint_dir = args.checkpoint_dir if args.checkpoint_dir is not None else default_ckpt
    device = resolve_device(args.device)
    epochs, n_train = (TINY_EPOCHS, TINY_N_TRAIN) if args.tiny else (EPOCHS_DEFAULT, N_TRAIN_DEFAULT)
    k, n_eval = K_DEFAULT, N_EVAL_DEFAULT

    # A9 compares against the A8 records; load them before any training so a missing file fails fast.
    a8_records = load_a8_records(arms, seeds) if args.finetune else None

    records: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in arms}
    for seed in seeds:
        for arm in arms:
            rec = run_seed_arm(
                seed,
                arm,
                device=device,
                out_dir=out_dir,
                checkpoint_dir=checkpoint_dir,
                queue_dir=args.queue,
                k=k,
                epochs=epochs,
                n_train=n_train,
                n_eval=n_eval,
                tiny=args.tiny,
            )
            records[arm][seed] = rec

    oracles = {arm: {s: oracle_depths(arm, s) for s in records[arm]} for arm in arms}
    summary = build_summary(
        records,
        oracles,
        git_sha=EVAL.git_sha(),
        k=k,
        epochs=epochs,
        n_train=n_train,
        tiny=args.tiny,
        finetune=bool(args.finetune),
        a8_records=a8_records,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
