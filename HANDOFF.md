# BHNA v1.1 — Project Handoff

## 1. Repository & Environment State

- **Workspace**: `/Users/ishaandixit/interesting_project/bhna`
- **Git**: Initialized on `master` at commit `a9fa34d` (`"Initial commit: BHNA v1.1 substrate, Phase 1 training, results, and tests"`).
- **Python / Pytest**: `/Users/ishaandixit/interesting_project/.venv/bin/python` and `/Users/ishaandixit/interesting_project/.venv/bin/pytest`.
- **Git-ignored local artifacts** (via `.gitignore`): `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.py[cod]`, `*.egg-info/`, `checkpoints/`.
- **Local Phase 1 checkpoints on disk** (required by Phase 2+):
  - `checkpoints/phase1_general_seed0.pt` .. `checkpoints/phase1_general_seed4.pt`

---

## 2. Where the Previous Session Left Off

The previous session (`71a6b8c6-c936-4362-be3c-646b6196532b`) executed **Stages 1–2 (Phase 1)** of **BHNA v1.1** (the Weeks 1–6 **BHNA-v1** foundation).

### Completed & Verified
- **Config (`configs/bhna_v1.yaml`)**: Locked `in_dim=26`, `d_model=64`, `num_layers=2`, `d_substrate=512` (`U: 0:64`, `G1: 64:112`, `G2: 112:160`, `S1_priv..S6_priv: 160:400` in 40u slices of `24 private + 16 sub`, `D_lin_priv: 400:456`, `D_vec_priv: 456:512`), `reserve_units=128` (`V_FFN=96`, `H_FFN=32`, `alpha_V=0.0`, `alpha_H=0.0`), seeds `0..4`, and `freeze_schedule` for `phase_1` through `phase_6`.
- **Stage 1 (`bhna/data.py`, `scripts/00_oracle_and_verify.py`)**:
  - Six $\mathbb{R}^4$ atomic ops (`rotate`, `scale`, `shear`, `translate`, `project`, `reflect`) + `NONE` (`id=6`), 26-dim input encoding, deterministic loaders across seeds `0..4`, depth-3 extrapolation tuples, `verify_no_algebraic_leakage()`, and Oracle $R^2 = 1.0$.
- **Stage 2 / Phase 1 (`bhna/substrate.py`, `scripts/01_train_general.py`)**:
  - `BHNASubstrate` with `return_acts=True` and slice-level gradient masking hooks on `W1`, `b1`, `W2`.
  - 5-seed (`0..4`) training + auto-calibration **PASSED** in `calibration_round: 2` (`results/phase1_general_summary.json`):
    - Calibration narrowed `familiar_offsets` from `[1, 2, 3]` -> `[1, 2]` (round 0, held-out $R^2=0.8067$) -> `[1]` (round 1, held-out $R^2=0.7073$) -> round 2 passed.
    - **Round 2 5-seed mean $\pm$ std**:
      - Atomic $R^2$: `0.9975 ± 0.0005` (MSE `0.0025`, gate $\ge 0.98$)
      - Familiar $R^2$: `0.9812 ± 0.0026` (MSE `0.0185`, gate $\ge 0.95$)
      - Held-Out $R^2$: `0.5748 ± 0.0128` (MSE `0.4209`, gate $\le 0.65$)
      - Depth-3 $R^2$: `0.6456 ± 0.0121` (MSE `0.3417`)
- **Non-E2E Unit Tests**: **28/28 passed** (`tests/test_config.py`, `tests/test_data_and_leakage.py`, `tests/test_substrate_safety.py`, `tests/test_train_general.py`).

### Interrupted / Incomplete
- **M5 E2E Re-Verification**: The previous run's final milestone (`M5-T1` through `M5-T5`: re-running `tests/e2e/` Tiers 1–4 + adversarial audit after M4 test fixes) was **in progress at `M5-T1` (`tests/e2e -m tier1`)** when the session stopped.
- **Phases 2–6 (BHNA-v1)** and **BHNA-v2** have **not** been implemented yet (`bhna/` currently only has `__init__.py`, `data.py`, `substrate.py`).

---

## 3. Step-by-Step Plan for the Next Agent

### Step 0: Verify E2E Suite & Commit Handoff
1. Run the full E2E test suite against the current code and `checkpoints/phase1_general_seed{0..4}.pt`:
   ```bash
   /Users/ishaandixit/interesting_project/.venv/bin/pytest tests/e2e -q
   ```
2. Fix any E2E regressions if found (without invalidating Phase 1 checkpoints unless necessary), then commit `HANDOFF.md` (and any fixes).

### Step 1: Phase 2 — Functional Neuron Extraction (`bhna/extract.py`, `scripts/02_extract_masks.py`)
- Load `checkpoints/phase1_general_seed{0..4}.pt`.
- Use `BHNASubstrate(..., return_acts=True)` over General/Universal indices `0:160` to run activation clustering and E1 extraction ablations (Activation, Cluster-Aware Upcycling, random masks).
- Produce/save frozen binary masks for `U` (`0:64`), `G1` (`64:112`), and `G2` (`112:160`).

### Step 2: Phase 3 — Specialist Training & Anchoring (`bhna/anchor.py`, `bhna/specialists.py`, `scripts/03_train_specialists.py`)
- Implement frozen orthogonal & Relative Representation anchors (`anchor.py`).
- Train `S1_priv`..`S6_priv` (`160:400`, 40u per specialist = 24 private + 16 upward-inherited `S_k^sub`) **one specialist slice at a time** using `BHNASubstrate` slice-level gradient masking hooks, keeping `0:160`, `input_stem`, `norms`, `readout`, and all other slices frozen.
- Implement delta initialization and early-stopping checkpoint sweep; save Phase 3 checkpoints and per-seed JSONs.

### Step 3: Phase 4 — Domain-Private Representations & Upward Inheritance (`bhna/domains.py`, `scripts/04_train_domains.py`)
- Implement upward slice selection (`S_k^sub`, 16u per specialist) and bottlenecked domain-private slices `D_lin_priv` (`400:456`) and `D_vec_priv` (`456:512`) operating on aggregated anchored latents (strictly blocking raw `x`).
- Follow `configs/bhna_v1.yaml` `freeze_schedule.phase_2` / `phase_4` and run the E3 Bottom-Up vs. Top-Down ablation.

### Step 4: Phases 5–6 — Bottlenecked Reserve FFNs (`bhna/reserves.py`, `scripts/05_train_reserves.py`)
- Implement `V_FFN` (96u, `alpha_V` initialized at `0.0`) and `H_FFN` (32u, `alpha_H` initialized at `0.0`) per `freeze_schedule.phase_5` and `phase_6`.
- Run E6 schedule & split ablations and save Phase 5–6 checkpoints/results.

### Step 5: Causal Verification & Baselines — BHNA-v1 Gate (`bhna/iia.py`, `bhna/baselines.py`)
- Implement Interchange Intervention Accuracy (`iia.py`) causal auditor and verify the **BHNA-v1 gate** (`mean_iia > 95%`, proving H1–H3).
- Implement and evaluate baselines (`baselines.py`: Dense, MoE, Drop-Upcycling, AdapterFusion, Top-Down) across seeds `0..4`.

### Step 6: BHNA-v2 (Only After BHNA-v1 Clears All Gates) (`bhna/v2_dynamic.py`)
- Implement low-rank hypernetwork edge generator $H_\theta$ (H4) + recurrent Latent Workspace.
- Run zero-shot specialist expansion (introducing unseen specialist `S7`, e.g. `L2 normalize`, which was intentionally withheld from Phase 1) and compile final results/manuscript artifacts.
