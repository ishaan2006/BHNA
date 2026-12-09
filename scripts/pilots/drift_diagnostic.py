"""Exploratory diagnostic (NOT preregistered): do specialists lose on chains because
chained inputs drift outside the atomic training distribution?

For spec (E2), dense_joint (A2) and gated (A3), per seed:
  1. Teacher-forced per-step error along depth-8 chains: feed the TRUE state after k ops
     with op_{k+1}; relative MSE = MSE / Var(target) of step k+1. Isolates input drift
     from error accumulation.
  2. Atomic relative MSE on wider inputs x ~ N(0, s^2 I), s in {1, 2, 4}, all ops.
  3. Norm of true intermediate states by step (how far chains drift).
"""
import importlib.util, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bhna.chain_eval import make_chain_sets, specialist_step, phase1_step, _apply_rows
from bhna.data import _sample_params, encode_sample
from bhna.dense_control import DenseControl
from bhna.late_op import LateOpDense
from bhna.io import load_checkpoint, sha256_file

spec_ = importlib.util.spec_from_file_location("e03b", ROOT / "scripts/03b_eval_chains.py")
EVAL = importlib.util.module_from_spec(spec_); sys.modules["e03b"] = EVAL; spec_.loader.exec_module(EVAL)
torch.set_num_threads(1)
OUT = ROOT / "results/pilot_drift/drift_diagnostic.json"


def models(seed):
    parent = EVAL.load_parent(ROOT / "checkpoints", seed)
    masks, _ = EVAL.load_e1_mask(ROOT / "results/e1_final/selection.json", seed)
    entry, _ = EVAL.e2_seed_entry(ROOT / "results/e2/selection.json", seed)
    specs = EVAL.load_seed_specialists(seed=seed, parent=parent, e1_selection=ROOT / "results/e1_final/selection.json",
                                       seed_entry=entry, e2_base=ROOT / "results/e2")
    a2 = json.loads((ROOT / f"results/a2_dense/seed{seed}.json").read_text())
    cp = Path(a2["checkpoint"]["path"]); assert sha256_file(cp) == a2["checkpoint"]["sha256"]
    dj = DenseControl(EVAL.build_substrate(parent), masks, seed)
    dj.load_state_dict(load_checkpoint(cp, config=parent["config"], parent_checkpoint=parent["path"])["model_state_dict"])
    g = LateOpDense(EVAL.build_substrate(parent), masks, seed); g.configure(trainable=(360, 400), active_end=400, gated=True)
    gcp = ROOT / f"checkpoints/a3_late_op/seed{seed}/gated.pt"
    g.load_state_dict(load_checkpoint(gcp, config=parent["config"], parent_checkpoint=parent["path"])["model_state_dict"])
    for m in [*specs.values(), dj, g]: m.eval()
    return {"spec": specialist_step(specs), "dense_joint": phase1_step(dj), "gated": phase1_step(g)}


def rel_mse(y, p):
    return float(((y - p) ** 2).mean() / y.var(dim=0).mean())


@torch.no_grad()
def run(seed):
    steps = models(seed)
    cs = make_chain_sets(seed)[8]
    states = [cs.x]
    for k in range(8):
        states.append(_apply_rows(states[-1], cs.ops[:, k], cs.params[:, k]))
    res = {"state_norm_median": [float(s.norm(dim=-1).median()) for s in states]}
    for name, step in steps.items():
        tf = [rel_mse(states[k + 1], step(states[k], cs.ops[:, k], cs.params[:, k])) for k in range(8)]
        g = torch.Generator().manual_seed(seed * 1_000_003 + 95_000)
        wide = {}
        for s in (1.0, 2.0, 4.0):
            x = s * torch.randn(6000, 4, generator=g); op = torch.arange(6).repeat_interleave(1000)
            p = _sample_params(6000, 4, 0.25, g)
            wide[str(s)] = rel_mse(_apply_rows(x, op, p), step(x, op, p))
        res[name] = {"teacher_forced_rel_mse_by_step": tf, "atomic_rel_mse_by_input_scale": wide}
    return res


if __name__ == "__main__":
    out = {s: run(s) for s in range(5)}
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(out, indent=1))
    import math
    print("median ||state|| by step (seed0):", [round(v, 2) for v in out[0]["state_norm_median"]])
    for name in ("spec", "dense_joint", "gated"):
        tf = [sum(math.log10(out[s][name]["teacher_forced_rel_mse_by_step"][k]) for s in out) / 5 for k in range(8)]
        wd = {sc: round(sum(math.log10(out[s][name]["atomic_rel_mse_by_input_scale"][sc]) for s in out) / 5, 2) for sc in ("1.0", "2.0", "4.0")}
        print(f"{name:11s} teacher-forced log10 relMSE by step {[round(v, 2) for v in tf]}  wide-input {wd}")
