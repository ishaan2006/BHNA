"""Exploratory pilot (NOT preregistered): add op 5 after ops 0-4, dense vs specialists.

Budget per op: 20k examples, 15 epochs, batch 256, AdamW 3e-3 cosine, CPU 1 thread.
Arms per seed:
  spec        six independent specialists (ops 0..4 untouched when op 5 is added, by construction)
  dense_A     dense units 160:360 trained jointly on ops 0..4, active 0:360
  dense_B_all dense_A + units 360:400, then ALL units 160:400 fine-tuned on op 5 only (no replay), active 0:400
  dense_B_new dense_A + units 360:400, ONLY new units 360:400 trained on op 5 (no replay), active 0:400
  dense_joint units 160:400 trained jointly on ops 0..5 (replay / upper bound; small-scale A2)
"""
import json, math, sys, time
import torch
import torch.nn.functional as F
from bhna.io import load_legacy_phase1_checkpoint, sha256_file
from bhna.substrate import BHNASubstrate
from bhna.specialists import Specialist
from bhna.specialist_training import train_one, make_atomic_stream
from bhna.chain_eval import make_chain_sets, chain_predict, phase1_step, specialist_step, score
from bhna.data import compute_r2

torch.set_num_threads(1)
N, EPOCHS = 20_000, 15
SEEDS = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
SEL = json.load(open("results/e1_final/selection.json"))["selected_masks_by_seed"]


def parent(seed):
    pl = load_legacy_phase1_checkpoint(f"checkpoints/phase1_general_seed{seed}.pt", seed=seed)
    sub = BHNASubstrate(pl["config"]); sub.load_state_dict(pl["model_state_dict"], strict=True)
    e = SEL[seed]; assert sha256_file(e["mask_path"]) == e["mask_sha256"]
    return sub, torch.load(e["mask_path"], weights_only=False)


def unit_mask(lo, hi):
    m = torch.zeros(512); m[lo:hi] = 1.0; return m


class Dense(torch.nn.Module):
    def __init__(self, sub, active_end):
        super().__init__(); self.sub = sub; self.active = unit_mask(0, active_end)
    def forward(self, enc):
        return self.sub(enc, mask=self.active)


def dense_train(model, lo, hi, ops, seed, tag):
    sub = model.sub
    for mod in (sub.input_stem, sub.readout, sub.V_FFN, sub.H_FFN): mod.requires_grad_(False)
    for layer in sub.layers:
        layer.norm.requires_grad_(False)
        for p in (layer.W1, layer.b1, layer.W2): p.requires_grad_(True)
    sub.set_trainable_mask(unit_mask(lo, hi))  # substrate's own grad hooks zero everything else
    before = {k: v.detach().clone() for k, v in sub.named_parameters()}
    parts = [make_atomic_stream(op, seed, "train", N) for op in ops]
    X = torch.cat([p[0] for p in parts]); Y = torch.cat([p[1] for p in parts])
    params = [p for p in sub.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=0.0)
    steps = 0
    for ep in range(1, EPOCHS + 1):
        g = torch.Generator().manual_seed(seed * 1_000_003 + 85_000 + 1000 * tag + ep)
        for ids in torch.randperm(len(X), generator=g).split(256):
            opt.zero_grad(set_to_none=True)
            F.mse_loss(model(X[ids]), Y[ids]).backward(); opt.step(); steps += 1
        sch.step()
    # bitwise freeze audit outside [lo, hi)
    keep = torch.ones(512, dtype=torch.bool); keep[lo:hi] = False
    for k, v in sub.named_parameters():
        b = before[k]
        if k.startswith("layers.") and k.endswith(("W1", "b1")): ok = torch.equal(v[keep], b[keep])
        elif k.startswith("layers.") and k.endswith("W2"): ok = torch.equal(v[:, keep], b[:, keep])
        else: ok = torch.equal(v, b)
        assert ok, f"frozen drift in {k}"
    return steps


@torch.no_grad()
def atomic(model_for_op, seed):
    out = {}
    for op in range(6):
        x, y = make_atomic_stream(op, seed, "eval", 4000)
        m = model_for_op(op)
        out[op] = None if m is None else compute_r2(y, m(x))
    return out


@torch.no_grad()
def chains(step, seed):
    return {d: score(cs.y, chain_predict(step, cs))["log10_fvu"] for d, cs in make_chain_sets(seed).items()}


results = {}
for seed in SEEDS:
    t0 = time.time(); r = {}
    # specialists at pilot budget
    specs, spec_steps = {}, 0
    for op in range(6):
        sub, masks = parent(seed)
        sp = Specialist(sub, masks, op, seed)
        train_one(sp, op, seed, "cpu", lambda *a: None, log=lambda s: None,
                  _test_config={"epochs": EPOCHS, "n_train": N, "n_eval": 4000, "checkpoints": (EPOCHS,)})
        sp.eval(); specs[op] = sp; spec_steps += EPOCHS * math.ceil(N / 256)
    r["spec"] = {"atomic": atomic(lambda op: specs[op], seed), "chains": chains(specialist_step(specs), seed), "steps": spec_steps}

    # dense phase A: ops 0..4 on units 160:360
    sub, masks = parent(seed)
    for op in range(6): Specialist(sub, masks, op, seed)  # E2-identical init of every slice
    dA = Dense(sub, 360); sA = dense_train(dA, 160, 360, range(5), seed, 1); dA.eval()
    r["dense_A"] = {"atomic": atomic(lambda op: dA if op < 5 else None, seed), "steps": sA}
    stateA = {k: v.clone() for k, v in sub.state_dict().items()}

    for name, lo, tag in (("dense_B_all", 160, 2), ("dense_B_new", 360, 3)):
        sub2, _ = parent(seed); sub2.load_state_dict(stateA)
        dB = Dense(sub2, 400); sB = dense_train(dB, lo, 400, [5], seed, tag); dB.eval()
        r[name] = {"atomic": atomic(lambda op: dB, seed), "chains": chains(phase1_step(dB), seed), "steps": sA + sB}

    sub3, masks = parent(seed)
    for op in range(6): Specialist(sub3, masks, op, seed)
    dJ = Dense(sub3, 400); sJ = dense_train(dJ, 160, 400, range(6), seed, 4); dJ.eval()
    r["dense_joint"] = {"atomic": atomic(lambda op: dJ, seed), "chains": chains(phase1_step(dJ), seed), "steps": sJ}

    results[seed] = r
    print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)

out = "results/pilot_plugin/pilot_plugin.json"
json.dump(results, open(out, "w"), indent=1)

arms = ["spec", "dense_A", "dense_B_all", "dense_B_new", "dense_joint"]
print("\nmean atomic eval R2 (ops 0-4 old | op 5 new) and chain log10 FVU (d2, d8):")
for a in arms:
    old = [sum(results[s][a]["atomic"][op] for op in range(5)) / 5 for s in SEEDS]
    new = [results[s][a]["atomic"][5] for s in SEEDS]
    line = f"{a:12s} old={sum(old)/len(old):.4f} (min op {min(min(results[s][a]['atomic'][op] for op in range(5)) for s in SEEDS):.4f})"
    if new[0] is not None: line += f"  new={sum(new)/len(new):.4f}"
    if "chains" in results[SEEDS[0]][a]:
        for d in ("2", "8") if isinstance(next(iter(results[SEEDS[0]][a]["chains"])), str) else (2, 8):
            line += f"  d{d}={sum(results[s][a]['chains'][d] for s in SEEDS)/len(SEEDS):.2f}"
    line += f"  steps={results[SEEDS[0]][a]['steps']}"
    print(line)
