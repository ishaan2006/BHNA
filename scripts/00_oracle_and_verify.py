"""Oracle composition, algebraic leakage verification, and 5-seed determinism CLI."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
from typing import Any

import torch
import yaml

from bhna.data import (
    NONE_OP,
    NUM_ACTIVE_OPS,
    apply_op_batch,
    compute_r2,
    get_cyclic_splits,
    make_dataloaders,
    verify_no_algebraic_leakage,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "bhna_v1.yaml"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 algebraic leakage, determinism, and Oracle composition checks."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to BHNA YAML configuration.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Seeds to verify loader bit-determinism (defaults to config seeds).",
    )
    parser.add_argument(
        "--oracle-seed",
        type=int,
        default=0,
        help="Seed for Oracle evaluation dataloaders.",
    )
    parser.add_argument(
        "--n-probes",
        type=int,
        default=32,
        help="Number of random probes for algebraic leakage check.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-3,
        help="Tolerance for algebraic leakage detection.",
    )
    parser.add_argument(
        "--jac-eps",
        type=float,
        default=1e-4,
        help="Finite-difference epsilon for numerical Jacobian checks.",
    )
    parser.add_argument(
        "--n-eval-override",
        type=int,
        default=None,
        help="Optional override for data.n_eval (default uses config data.n_eval).",
    )
    return parser.parse_args(argv)


def _verify_determinism(seeds: list[int], cfg: dict[str, Any]) -> None:
    first_atomic_batch: torch.Tensor | None = None
    for seed in seeds:
        loaders_a = make_dataloaders(seed, cfg)
        torch.manual_seed(999_999 + seed)
        _ = torch.randn(16)
        loaders_b = make_dataloaders(seed, cfg)

        if set(loaders_a.keys()) != set(loaders_b.keys()):
            raise AssertionError(
                f"Loader keys mismatch for seed {seed}: {loaders_a.keys()} vs {loaders_b.keys()}"
            )

        for split in loaders_a:
            batches_a = list(loaders_a[split])
            batches_b = list(loaders_b[split])
            if len(batches_a) != len(batches_b):
                raise AssertionError(
                    f"Batch count mismatch for seed={seed} split={split}: {len(batches_a)} vs {len(batches_b)}"
                )
            for batch_idx, (ba, bb) in enumerate(zip(batches_a, batches_b)):
                if len(ba) != len(bb):
                    raise AssertionError(f"Tuple length mismatch for seed={seed} split={split}")
                for ta, tb in zip(ba, bb):
                    if not torch.equal(ta, tb):
                        raise AssertionError(
                            f"Non-deterministic tensor for seed={seed} split={split} batch={batch_idx}"
                        )

        if len(seeds) >= 2 and seed == seeds[0] and len(loaders_a["atomic"].dataset) > 0:
            first_atomic_batch = next(iter(loaders_a["atomic"]))[0]
        elif (
            len(seeds) >= 2
            and seed == seeds[1]
            and first_atomic_batch is not None
            and len(loaders_a["atomic"].dataset) > 0
        ):
            second_atomic_batch = next(iter(loaders_a["atomic"]))[0]
            if torch.equal(first_atomic_batch, second_atomic_batch):
                raise AssertionError(
                    f"Distinct seeds {seeds[0]} and {seeds[1]} produced identical atomic batches!"
                )


def _run_oracle(
    oracle_seed: int,
    cfg: dict[str, Any],
    r2_min: float,
    mse_max: float = 1e-10,
) -> dict[str, tuple[float, float]]:
    loaders = make_dataloaders(oracle_seed, cfg)
    familiar_offsets = tuple(cfg["data"]["familiar_offsets"])
    familiar_pairs, heldout_pairs = get_cyclic_splits(familiar_offsets)
    fam_set = set(familiar_pairs)
    held_set = set(heldout_pairs)

    metrics: dict[str, tuple[float, float]] = {}

    for split in ("atomic", "familiar", "heldout"):
        ys: list[torch.Tensor] = []
        y_hats: list[torch.Tensor] = []
        for x_enc, y in loaders[split]:
            x = x_enc[:, 0:4]
            op1 = x_enc[:, 4:11].argmax(dim=-1)
            p1 = x_enc[:, 11:15]
            op2 = x_enc[:, 15:22].argmax(dim=-1)
            p2 = x_enc[:, 22:26]

            if split == "atomic":
                if not torch.all(op2 == NONE_OP):
                    raise AssertionError("atomic split contains non-NONE op2")
            elif split == "familiar":
                for a, b in zip(op1.tolist(), op2.tolist()):
                    if (a, b) not in fam_set:
                        raise AssertionError(f"familiar split contains non-familiar pair {(a, b)}")
            else:
                for a, b in zip(op1.tolist(), op2.tolist()):
                    if (a, b) not in held_set:
                        raise AssertionError(f"heldout split contains non-heldout pair {(a, b)}")

            y_hat = apply_op_batch(op2, apply_op_batch(op1, x, p1), p2)
            ys.append(y)
            y_hats.append(y_hat)

        y_all = torch.cat(ys, dim=0)
        y_hat_all = torch.cat(y_hats, dim=0)
        mse = float(((y_all - y_hat_all) ** 2).mean().item())
        r2 = compute_r2(y_all, y_hat_all)
        if r2 < r2_min or mse > mse_max:
            raise AssertionError(
                f"Oracle failed on {split}: R2={r2:.12f} (min {r2_min}), MSE={mse:.3e} (max {mse_max})"
            )
        metrics[split] = (r2, mse)
        print(f"Oracle {split}: n={y_all.shape[0]} R2={r2:.12f} MSE={mse:.3e}")

    ys_d3: list[torch.Tensor] = []
    y_hats_d3: list[torch.Tensor] = []
    for x, op1, p1, op2, p2, op3, p3, y in loaders["depth3"]:
        for a, b, c in zip(op1.tolist(), op2.tolist(), op3.tolist()):
            if len({a, b, c}) != 3 or not all(0 <= op < NUM_ACTIVE_OPS for op in (a, b, c)):
                raise AssertionError(f"Invalid depth3 ops {(a, b, c)}")
        y_hat = apply_op_batch(op3, apply_op_batch(op2, apply_op_batch(op1, x, p1), p2), p3)
        ys_d3.append(y)
        y_hats_d3.append(y_hat)

    y_all_d3 = torch.cat(ys_d3, dim=0)
    y_hat_all_d3 = torch.cat(y_hats_d3, dim=0)
    mse_d3 = float(((y_all_d3 - y_hat_all_d3) ** 2).mean().item())
    r2_d3 = compute_r2(y_all_d3, y_hat_all_d3)
    if r2_d3 < r2_min or mse_d3 > mse_max:
        raise AssertionError(
            f"Oracle failed on depth3: R2={r2_d3:.12f} (min {r2_min}), MSE={mse_d3:.3e} (max {mse_max})"
        )
    metrics["depth3"] = (r2_d3, mse_d3)
    print(f"Oracle depth3: n={y_all_d3.shape[0]} R2={r2_d3:.12f} MSE={mse_d3:.3e}")

    return metrics


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    with args.config.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = copy.deepcopy(yaml.safe_load(f))

    if args.n_eval_override is not None:
        if args.n_eval_override <= 0:
            raise ValueError(f"--n-eval-override must be positive, got {args.n_eval_override}")
        cfg["data"]["n_eval"] = int(args.n_eval_override)

    seeds: list[int] = list(args.seeds if args.seeds is not None else cfg["seeds"])
    familiar_offsets = tuple(cfg["data"]["familiar_offsets"])
    r2_min = float(cfg.get("gates", {}).get("oracle_r2_min", 0.999999))

    leak_res = verify_no_algebraic_leakage(
        familiar_offsets=familiar_offsets,
        n_probes=args.n_probes,
        seed=args.oracle_seed,
        atol=args.atol,
        jac_eps=args.jac_eps,
        raise_on_leak=True,
    )
    print(
        f"Algebraic leakage check PASSED: "
        f"familiar={leak_res['n_familiar']} heldout={leak_res['n_heldout']} "
        f"min_output_diff={leak_res['min_output_diff']:.6f} "
        f"min_jx_unswapped_diff={leak_res['min_jx_unswapped_diff']:.6f} "
        f"min_full_jacobian_diff={leak_res['min_full_jacobian_diff']:.6f}"
    )

    _verify_determinism(seeds, cfg)
    print(f"Loader determinism check PASSED across seeds={seeds}")

    _run_oracle(args.oracle_seed, cfg, r2_min=r2_min)
    return 0


if __name__ == "__main__":
    sys.exit(main())
