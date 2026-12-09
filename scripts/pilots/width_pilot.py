"""Exploratory pilot (NOT preregistered): does specialist width fix the hard ops (4, 5)?

Trains a width-w specialist for one op on units [160, 160+w) with E2's recipe (train_one:
same streams, 40 epochs, AdamW 3e-3 cosine, freeze checks). Init: half copied from sampled
U ∪ G_domain units with 0.1x outgoing weights, half fresh, as in Specialist.
Usage: drift_width_pilot.py SEED OP W [W ...]
"""
import json, math, sys
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bhna.anchor import CanonicalInterfaceAnchor
from bhna.specialists import OP_DOMAIN
from bhna.specialist_training import train_one
from bhna.io import load_legacy_phase1_checkpoint
from bhna.substrate import BHNASubstrate

torch.set_num_threads(1)


class WideSpecialist(nn.Module):
    def __init__(self, sub, masks, op, seed, width):
        super().__init__()
        self.substrate, self.anchor = sub, CanonicalInterfaceAnchor(64, seed)
        lo, hi = 160, 160 + width; self.lo, self.hi = lo, hi
        union = masks["U"] | masks[OP_DOMAIN[op]]; cand = torch.nonzero(union).flatten()
        act = torch.zeros(512); act[:160] = union.float(); act[lo:hi] = 1; self.register_buffer("active_mask", act)
        g = torch.Generator().manual_seed(seed * 1_000_003 + 97 * op + 13 + 7919 * width)
        n_copy = width // 2; src = cand[torch.randperm(len(cand), generator=g)[:n_copy]]
        with torch.no_grad():
            for L in sub.layers:
                L.W1[lo:lo + n_copy] = L.W1[src]; L.b1[lo:lo + n_copy] = L.b1[src]; L.W2[:, lo:lo + n_copy] = 0.1 * L.W2[:, src]
                nf = width - n_copy
                L.W1[lo + n_copy:hi] = torch.empty(nf, 64).uniform_(-1 / 8, 1 / 8, generator=g); L.b1[lo + n_copy:hi] = 0
                L.W2[:, lo + n_copy:hi] = 0.1 * torch.empty(64, nf).uniform_(-1 / math.sqrt(512), 1 / math.sqrt(512), generator=g)
        for m in (sub.input_stem, sub.readout, sub.V_FFN, sub.H_FFN, self.anchor): m.requires_grad_(False)
        sub.alpha_V.requires_grad_(False); sub.alpha_H.requires_grad_(False)
        for L in sub.layers:
            L.norm.requires_grad_(False)
            for p in (L.W1, L.b1, L.W2): p.requires_grad_(True)
        tm = torch.zeros(512); tm[lo:hi] = 1; sub.set_trainable_mask(tm)

    def allowed_masks(self):
        r = torch.zeros(512, dtype=torch.bool); r[self.lo:self.hi] = True; out = {}
        for i in range(len(self.substrate.layers)):
            out[f"substrate.layers.{i}.W1"] = r[:, None].expand(512, 64).clone()
            out[f"substrate.layers.{i}.b1"] = r.clone()
            out[f"substrate.layers.{i}.W2"] = r[None, :].expand(64, 512).clone()
        return out

    def latent(self, enc):
        z = self.substrate.input_stem(enc)
        for L in self.substrate.layers: z = L(z, self.active_mask)
        return z

    def forward(self, enc): return self.substrate.readout(self.latent(enc))
    def forward_with_anchor(self, enc):
        h = self.latent(enc); return self.substrate.readout(h), self.anchor(h)


if __name__ == "__main__":
    seed, op, widths = int(sys.argv[1]), int(sys.argv[2]), [int(w) for w in sys.argv[3:]]
    sel = json.loads((ROOT / "results/e1_final/selection.json").read_text())["selected_masks_by_seed"][seed]
    masks = torch.load(sel["mask_path"], weights_only=False)
    out = {}
    for w in widths:
        pl = load_legacy_phase1_checkpoint(ROOT / f"checkpoints/phase1_general_seed{seed}.pt", seed=seed)
        sub = BHNASubstrate(pl["config"]); sub.load_state_dict(pl["model_state_dict"])
        m = WideSpecialist(sub, masks, op, seed, w)
        r = train_one(m, op, seed, "cpu", lambda *a: None, log=lambda s: None)
        out[w] = {e["epoch"]: (round(e["val_atomic_r2"], 5), round(math.log10(1 - e["val_atomic_r2"]), 2)) for e in r}
        print(f"seed{seed} op{op} width {w}: val R2/log10FVU by epoch {out[w]}", flush=True)
