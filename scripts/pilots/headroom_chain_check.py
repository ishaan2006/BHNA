import torch, json, glob
from bhna.io import load_legacy_phase1_checkpoint
from bhna.substrate import BHNASubstrate
from bhna.data import get_cyclic_splits, _sample_params, encode_sample, apply_op, compute_r2
from bhna.specialists import Specialist
torch.set_num_threads(1)
_, held = get_cyclic_splits((1,))
print("held-out pairs", len(held))
for seed in range(5):
    pl = load_legacy_phase1_checkpoint(f'checkpoints/phase1_general_seed{seed}.pt', seed=seed)
    m = BHNASubstrate(pl['config']); m.load_state_dict(pl['model_state_dict']); m.eval()
    g = torch.Generator().manual_seed(999_000 + seed)
    direct, chained = [], []
    with torch.no_grad():
        for a, b in held:
            n = 1000; x = torch.randn(n, 4, generator=g)
            pa = _sample_params(n, 4, .25, g); pb = _sample_params(n, 4, .25, g); z = torch.zeros(n, 4)
            y = apply_op(b, apply_op(a, x, pa), pb)
            direct.append(compute_r2(y, m(encode_sample(x, a, pa, b, pb))))
            y1 = m(encode_sample(x, a, pa, 6, z))
            chained.append(compute_r2(y, m(encode_sample(y1, b, pb, 6, z))))
    # specialist contribution: E2 ep40 with private units on vs off
    contrib = []
    sel = json.load(open('results/e1_final/selection.json'))['selected_masks_by_seed'][seed]
    masks = torch.load(sel['mask_path'], weights_only=False)
    for op in range(6):
        f = f'checkpoints/phase3/seed{seed}/op{op}/ep40.pt'
        try: ck = torch.load(f, weights_only=False, map_location='cpu')
        except FileNotFoundError: continue
        sub = BHNASubstrate(pl['config']); sub.load_state_dict(pl['model_state_dict'])
        sp = Specialist(sub, masks, op, seed); sp.load_state_dict(ck['model_state_dict']); sp.eval()
        gg = torch.Generator().manual_seed(777 + op); x = torch.randn(4000, 4, generator=gg); p = _sample_params(4000, 4, .25, gg)
        enc = encode_sample(x, op, p, 6, torch.zeros(4000, 4)); y = apply_op(op, x, p)
        with torch.no_grad():
            on = compute_r2(y, sp(enc)); sp.active_mask[sp.private_start:sp.private_end] = 0; off = compute_r2(y, sp(enc))
        contrib.append((op, round(on, 4), round(off, 4)))
    print(f"seed{seed} heldout direct R2={sum(direct)/len(direct):.4f}  chained-atomic R2={sum(chained)/len(chained):.4f}  specialist on/off={contrib}")
