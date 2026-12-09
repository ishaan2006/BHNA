"""Publish immutable E1 raw rows as provenance-aware unified records."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from bhna.io import make_run_record, sha256_file, write_run_record
from bhna.substrate import BHNASubstrate

EXTRACTION_SHA = "2a30fc4"
METHODS = ("activation", "whitened", "random")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/e1_final")
    args = ap.parse_args()
    source = Path(args.results_dir)
    output = ROOT / "results/e1_unified"
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs/bhna_v1.yaml").read_text())
    for seed in range(5):
        for method in METHODS:
            raw_path = source / f"seed{seed}_{method}.json"
            if not raw_path.is_file():
                continue
            raw = json.loads(raw_path.read_text())
            parent, mask = Path(raw["checkpoint"]), Path(raw["mask_path"])
            if sha256_file(parent) != raw["checkpoint_sha256"]:
                raise ValueError(f"parent hash mismatch: {parent}")
            if sha256_file(mask) != raw["mask_sha256"]:
                raise ValueError(f"mask hash mismatch: {mask}")
            masks = torch.load(mask, map_location="cpu", weights_only=False)
            active_mask = torch.zeros(model_size := int(torch.load(parent, map_location="cpu", weights_only=False)["config"]["model"]["d_substrate"]), dtype=torch.bool)
            active_mask[:160] = masks["U"] | masks["G1"]
            if int(active_mask.sum()) != 112:
                raise ValueError(f"expected 112 active mask units: {mask}")
            payload = torch.load(parent, map_location="cpu", weights_only=False)
            model = BHNASubstrate(payload["config"])
            model.load_state_dict(payload["model_state_dict"])
            active_params, total_params = model.count_params(active_mask)
            scores = [float(v["r2"]) for v in raw["op_scores"].values()]
            metrics = {
                "atomic_r2": float(raw["retention"]),
                "mean_op_score": sum(scores) / len(scores),
                "reference": {k: float(v["full_general_r2"]) for k, v in raw["op_scores"].items()},
                "fit_rng_seed": 21000 + seed,
                "evaluation_rng_seed": 22000 + seed,
                "wall_time_s": None,
                "arm": method,
            }
            record = make_run_record(
                experiment_id="bhna_v1_e1", seed=seed,
                active_params=active_params, total_params=total_params,
                active_flops=model.count_active_flops(active_mask),
                checkpoint_path=str(mask), phase="phase2_extraction",
                git_sha=EXTRACTION_SHA, config=config, parent_checkpoint=parent,
                device="cpu", wall_time_s=0.0, arm=method, metrics=metrics)
            record["wall_time_s"] = None
            # make_run_record hashes the artifact and its Phase1 parent; preserve
            # the raw path conventions while adding source identifiers.
            record["raw_checkpoint_path"] = str(parent)
            record["raw_mask_path"] = str(mask)
            write_run_record(output / f"seed{seed}_{method}.json", record)
    print(f"published {len(list(output.glob('seed*.json')))} records to {output}")

if __name__ == "__main__":
    main()
