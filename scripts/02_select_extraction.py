"""Select an E1 mask family from the preregistered five-seed records."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ARMS = ("activation", "whitened", "random")

def _t90(df):
    # Two-sided Student t critical values, df=4 for the five paired seeds.
    return 2.131846786

def select(results_dir):
    root = Path(results_dir)
    rows = {arm: [] for arm in ARMS}
    for seed in range(5):
        for arm in ARMS:
            p = root / f"seed{seed}_{arm}.json"
            record = json.loads(p.read_text())
            if not all(k in record for k in ("retention", "op_scores", "mask_path", "mask_sha256")):
                raise ValueError(f"{p}: missing required fields")
            mask = Path(record['mask_path'])
            if not mask.is_absolute(): mask = root / mask
            digest = hashlib.sha256(mask.read_bytes()).hexdigest()
            if digest != record['mask_sha256']:
                raise ValueError(f"{p}: mask SHA256 mismatch")
            rows[arm].append({"seed": seed, "retention": float(record['retention']), "op_scores": record['op_scores'], "mask_path": str(mask), "mask_sha256": digest})
    means = {a: float(np.mean([r['retention'] for r in rows[a]])) for a in ARMS}
    summaries = {}
    for arm in ARMS:
        vals = [r['retention'] for r in rows[arm]]
        summaries[arm] = {"mean": means[arm], "sample_sd": float(np.std(vals, ddof=1)), "per_seed": vals}
    comparisons = {}
    within = True
    deltas_by_seed = {}
    for arm in ARMS[:2]:
        diffs = [rows['random'][i]['retention'] - rows[arm][i]['retention'] for i in range(5)]
        mean = float(np.mean(diffs)); half = _t90(4) * float(np.std(diffs, ddof=1)) / math.sqrt(5)
        interval = [mean-half, mean+half]
        comparisons[f"random_minus_{arm}"] = {"mean": mean, "sample_sd": float(np.std(diffs, ddof=1)), "90_percent_t_interval": interval, "per_seed_deltas": diffs}
        deltas_by_seed[arm] = diffs
        within &= interval[0] >= -0.01 and interval[1] <= 0.01
    beats_both = means['random'] > means['activation'] and means['random'] > means['whitened']
    selected = "random" if within or beats_both else ("activation" if means['activation'] >= means['whitened'] else "whitened")
    return {"arms": summaries, "comparisons": comparisons, "kill_switch": {"intervals_inside_plus_minus_0.01": within, "random_beats_both": beats_both, "verdict": "random_selected" if selected == "random" else "functional_method_selected"}, "selected_arm": selected, "selected_masks_by_seed": [{"seed": r['seed'], "mask_path": r['mask_path'], "mask_sha256": r['mask_sha256']} for r in rows[selected]]}

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--results-dir', required=True)
    args = parser.parse_args(); result = select(args.results_dir)
    (Path(args.results_dir) / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')

if __name__ == '__main__': main()
