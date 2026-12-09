# Orca coordinator prompt: finish BHNA v1.1 (BHNA-v1 Phases 2–6 + IIA/baselines gate, then BHNA-v2)

Paste this whole file into the Orca chat that will coordinate the campaign. It is an execution request, not a request for another plan. The person who wrote it has not started the campaign.

## 0. Agent and model roles (set by the owner)

| Role | Orca agent | Model | Effort | What it does |
|---|---|---|---|---|
| **Coordinator (you)** | `codex` | `gpt-6.2-astra` (GPT Astra) | `high` | Reads, designs, plans the Task DAG, writes spec files and campaign docs, dispatches workers, runs verification commands, reviews evidence, merges, commits, writes the final report. |
| **Coding swarm workers** | `codex` | `gpt-6-luna` (GPT Luna) | `medium` | **All coding**: every source, script, test, config edit, bug fix, plotting/table generator and LaTeX generator. Also runs the experiments their code implements and reports evidence. |
| **Review workers** | `codex` | `gpt-6-luna` | `medium` | Read-only independent review of a finished lane against its spec. They never edit the producer's files. |

Rules for these roles:

- You (Astra) do not write or edit code, tests, or configs yourself, including small fixes. Send every code change to a Luna worker through `worker-start` or `send`. You may write non-code coordination files: the campaign manifest, decision log, design note, worker spec files, status table, and final report.
- Launch every coding/review worker with exactly `--agent codex --model gpt-6-luna --effort medium`. If Orca rejects `gpt-6-luna` at launch, check the model catalog via `--help`/the receipt, use `gpt-5.6-luna` at `medium`, and tell the owner once. Do not silently switch to any other model family.
- "Swarm" means many Luna workers running at the same time on independent Tasks. Run as many as are actually independent and as the machine and Orca really sustain (see §6). There is no fixed worker cap in this prompt.

## 1. Mission and owner intent

Finish **BHNA v1.1** in `/Users/ishaandixit/interesting_project/bhna`, picking up exactly where `HANDOFF.md` leaves off:

1. **Step 0:** finish the interrupted M5 E2E re-verification and fix any regressions.
2. **BHNA-v1:** Phase 2 (E1 extraction), Phase 3 (E2 anchored specialists), Phase 4 (E3 bottom-up domains), Phases 5–6 (E4–E6 reserves), Stage 7 (E9 IIA causal audit + iso-FLOP baselines) and the **hard v1 acceptance gate**.
3. **BHNA-v2**, unlocked only after v1 clears its gate (the owner's own rule from the spec): Relative-Representation anchor, low-rank hypernetwork edge generator, E7–E8 zero-shot `S1'`/`S7` (`L2 normalize`), recurrent Latent Workspace, E10 Transformer-FFN port.
4. **Manuscript artifacts:** `paper/` LaTeX with tables/figures auto-generated from the raw results JSON, every triggered kill-switch documented.

The required outcome is evidence: trained checkpoints, per-seed JSON records, ablation tables, IIA matrices, gate verdicts, and a report. Implemented-but-unrun scripts, smoke tests, or a plan do not count as finishing a phase. A kill-switch that fires, or a hypothesis that fails, is a valid result when measured correctly; record it and follow the spec's prescribed response.

**Authoritative science:** Appendix A (the owner's original BHNA v1.1 spec, verbatim). **Current state:** `HANDOFF.md`, `configs/bhna_v1.yaml`, the code, and `results/`. Where they disagree, use §3 and record every resolution in the decision log.

## 2. Owner permissions: what you may do without asking

So you do not invent restrictions:

- Implement any module, script, test, or config change the spec needs. Modify existing code (`bhna/data.py`, `bhna/substrate.py`, `scripts/*`, tests) when needed, with tests showing that previous behavior and the Phase 1 checkpoints still load and reproduce.
- Install Python packages into `/Users/ishaandixit/interesting_project/.venv` (for example `scikit-learn`, `scipy`, `matplotlib`, `pandas`) and add them to `pyproject.toml`. Only you, the coordinator, change the shared venv, so workers never race on it; workers ask you through `ask`.
- Run as many training runs, seeds, sweeps, ablation arms and reruns as the spec needs. Every BHNA-Small run is minutes long; do not shrink datasets, epochs, seeds, or arm grids to save time. The spec's numbers (60k train samples, 40 epochs, 5 seeds, the specified checkpoint epochs and sweeps) are the standard. Going beyond them (extra seeds, extra diagnostics) is allowed when it strengthens a claim.
- Retrain Phase 1 if a real defect is found in it. Before that, copy the existing `checkpoints/phase1_general_seed*.pt` and `results/phase1_*` to a timestamped backup directory and record why.
- Use MPS or CPU, whichever measures faster (§6).
- Commit to the local repo as work lands (§7).
- Use `pdflatex` (installed at `/Library/TeX/texbin/pdflatex`) to build the paper.

Ask the owner only for:

- Pushing anything to GitHub or any remote, or creating a remote or a public release. No remote is configured. Prepare everything locally so the push is a single step for the owner.
- Spending money on paid cloud compute (the spec reserves cloud GPU only for an expanded E10).
- Deleting or overwriting Phase 1 checkpoints without the backup above.
- Running v2 as exploratory work if, after the diagnosis the spec prescribes, BHNA-v1 still fails its hard gate (§5.7).
- A real scientific choice that the spec, this prompt, and the evidence cannot settle. Keep all independent work moving while waiting for the answer.

## 3. Known facts, gotchas and discrepancies (verify each, then record)

Re-check each item at start-up; the snapshot below was taken while writing this prompt.

**Environment**

- Python/pytest: `/Users/ishaandixit/interesting_project/.venv/bin/python` / `.../.venv/bin/pytest` (Python 3.12.16, torch 2.15.0, numpy only; **no** scipy, scikit-learn, matplotlib or pandas yet).
- Hardware: Apple M4, 10 cores, 16 GB RAM, `torch.backends.mps.is_available() == True`. `configs/bhna_v1.yaml` says `training.device: cpu` (Phase 1 was trained on CPU).
- Git: single branch `master`, HEAD includes `HANDOFF.md`. No remote.
- `checkpoints/` is **git-ignored**. It exists only in the main checkout, so a child worktree will not have it.
- **Editable-install trap:** the venv has `__editable__.bhna-0.1.0.pth` pointing at `/Users/ishaandixit/interesting_project/bhna`. In a child worktree, `import bhna` can silently import the **main checkout's** code instead of the worktree's. Every worker in a child worktree must run with `PYTHONPATH=<its worktree root>` and prove the right code loads with `python -c "import bhna, sys; print(bhna.__file__)"` before trusting any test or result. `scripts/*` and `tests/e2e/conftest.py` already put the repo root first on `sys.path`; the unit tests under `tests/*.py` do not.

**Checkpoint and results store**

- Canonical checkpoint store: `/Users/ishaandixit/interesting_project/bhna/checkpoints/` (absolute path). Phase 1 inputs: `phase1_general_seed{0..4}.pt`. Workers read it by absolute path, write new checkpoints only to unique per-phase paths (for example `checkpoints/phase3/<arm>/seed{n}_ep{e}.pt`), and never overwrite an existing file. New scripts take `--checkpoint-dir` and `--results-dir` arguments, as `scripts/01_train_general.py` does.
- `results/` is tracked. Workers write results in their own worktree; you merge them.

**Phase 1 state (do not redo without cause)**

- Gate passed in calibration round 2 with `familiar_offsets: [1]` (6 familiar pairs) and `heldout_offsets: [2,3,4,5]` (24 held-out pairs). Five-seed means: Atomic R² 0.9975, Familiar 0.9812, Held-Out 0.5748, Depth-3 0.6456 (Appendix B).
- **Deviation from the spec:** the spec's calibration rule shrinks familiar pairs from 18 to 12 (offsets 1 and 2) only when held-out R² is above 0.85. Phase 1 went further, to 6 pairs (offset 1), because held-out R² was still above the 0.65 gate. Keep it; record it as a documented deviation in the decision log and the paper.
- Implemented `input_stem` and `readout` are single `nn.Linear` layers (the spec's sketch used small MLPs). That is the frozen coordinate frame now; keep it.
- `BHNASubstrate` API: `forward(x_enc, mask=None, return_acts=False)` returns `(y_hat, acts_list)` with `return_acts=True`. `get_slice_mask(start, end)`, `get_general_mask()`, `set_trainable_mask(mask)` (gradient hooks on `W1`, `b1`, `W2` per layer), `freeze_phase1()`, `forward_autoregressive_depth3(...)`, `count_params(mask)`, `count_active_flops(mask)`. `V_FFN`, `H_FFN`, `alpha_V`, `alpha_H` exist and are zero-gated or frozen.
- `gates.allow_l2_normalize: false` and `gates.allow_seventh_op: false` are **Phase 1 guards**. They do not forbid v2: E8 must add `L2 normalize` as op 7 / `S7` through an explicit v2 config path, while v1 configs and tests stay unchanged.

**Discrepancies to resolve in the decision log before the affected code is dispatched**

1. **Phase numbering vs `freeze_schedule` keys.** The spec and handoff use Phase 2 = extraction, 3 = specialists, 4 = domains, 5 = V reserve, 6 = H reserve. In `configs/bhna_v1.yaml`, `freeze_schedule.phase_2` describes **domain-private training** (`D_lin_priv`, `D_vec_priv`), `phase_3` specialists, and `phase_4` the `S_k^sub` integration. Extraction trains nothing, so it needs no freeze entry. The handoff already maps domain training to `phase_2` + `phase_4`. Existing tests pin the `phase_1`..`phase_6` keys and `phase_3` contents. Recommended: keep the keys, add an explicit documented `stage -> freeze_schedule key` mapping, and make each script select its freeze set through that mapping. Do not reinterpret the keys silently.
2. **Readout in Phase 5.** The spec says "Train Phase 5 (`V_FFN` + readout)". `freeze_schedule.phase_5` freezes `readout`. Decide with a stated reason; if it is unclear, run both as E6 arms.
3. **Op-to-domain assignment.** The spec needs 3 specialists per domain (`D_lin`, `D_vec`, `G1`, `G2`) but never says which ops go where. Recommended: `D_lin`/`G1` = {rotate, scale, shear} (matrix-parameterized maps, op ids 0–2) and `D_vec`/`G2` = {translate, project, reflect} (vector-parameterized, op ids 3–5). Settle this before Phase 3 because specialists use `U ∪ G_k`. Record whether E1's functional `G1`/`G2` partition actually aligns with it.
4. **Train vs test pairs in domains and reserves.** With `familiar_offsets: [1]`, the intra-domain familiar pairs are few. Domains and reserves train **only** on familiar pairs (and atomics). All held-out pairs and depth-3 remain test-only.
5. **Model selection without test peeking.** The spec selects an "optimal merge checkpoint" over epochs 5, 10, 15, 25, 40 and asks whether early stopping improves downstream compositionality. Select on a validation split built from familiar or training-distribution data with seeds disjoint from the evaluation seeds. Report the held-out results of **all** checkpoint epochs as the E2 finding, but never choose the checkpoint by held-out test score.
6. **IIA "exact match" on continuous outputs.** Pre-register the success criterion before any IIA run. Suggested: an intervention succeeds when the intervened prediction lies within τ of the counterfactual target `f_B(f_A(x2))`, with τ fixed from the unintervened model's own per-pair error distribution (for example its 95th percentile) and also closer to the counterfactual than to the base target. Report the τ-sensitivity curve.
7. **"Statistically outperform."** Pre-register the test before any baseline comparison. Suggested: per-seed values for all 5 seeds, a paired comparison across seeds (paired t-test plus a sign/Wilcoxon check), and 95% bootstrap CIs over evaluation examples. Report effect sizes. Never report only the best seed.

## 4. Orca mechanics

1. Resolve the CLI: `ORCA_CLI_COMMAND` is set to `/Applications/Orca.app/Contents/Resources/bin/orca` on this machine. Use that same executable for every command.
2. Load guides: `orca skills get orchestration`, then `orca skills get orchestration --reference references/coordinator-loop.md` (Task DAGs). Load `references/placement-and-remote.md` before creating child worktrees and `references/recovery-and-cleanup.md` when a worker fails or goes silent. Read the `orca-cli` skill for worktree and terminal operations. Use `--help` for flags rather than guessing.
3. Create one Run for the campaign. Create Tasks with dependencies matching §5 (Task IDs below). Dispatch every Task whose dependencies are met.
4. Write each worker's spec to `campaign/specs/<TASK_ID>.md` and launch with `--spec-file`, so quoting is never an issue. Template:

   ```text
   orca orchestration worker-start \
     --task <task_id> \            # or --spec-file campaign/specs/<TASK_ID>.md --task-title "<TASK_ID> <title>"
     --agent codex --model gpt-6-luna --effort medium \
     --worktree new-child --name bhna-<lane>
   ```

   Use `--worktree current` only for read-only reviews or for work whose writes cannot conflict with anything in flight. Lanes that edit code get their own child worktree on a branch `lane/<lane>`. Let Orca create worktrees; do not make checkouts yourself.
5. After every ready worker is dispatched and you have no coordinator work left, **end your turn**. Orca wakes you with `worker_done`, questions and escalations. Do not poll, run watch loops, or type into worker terminals; use `orca orchestration send`/`reply`.
6. When woken: answer questions from this prompt and the decision log; verify the evidence in each `worker_done`; merge; release dependent Tasks; keep the swarm supplied. A worker reporting failure is a failure, not a completed Task. Send fixes back to the same worker with `send` when it still has the context.
7. Do not re-launch a worker or job just because it is quiet. Follow receipt `next` fields and the recovery reference.

## 5. Task DAG

Task IDs are stable names for the manifest. Each Task's spec must be self-contained (§8). "→" lists dependencies.

### 5.0 Start-up (coordinator)

- **C0 Inventory:** record git HEAD, `git status`, Python/torch versions, hardware, free disk, SHA-256 of `configs/bhna_v1.yaml`, Phase 1 checkpoints and `results/phase1_general_summary.json`. Run `pytest tests -q --ignore=tests/e2e` (expect 28/28).
- **C1 Campaign files:** `campaign/MANIFEST.md` (every Task, owner, dependencies, status), `campaign/DECISIONS.md` (each §3 discrepancy plus later choices, with reason and date), `campaign/PREREG.md` (per-experiment hypothesis, arms, metric, seeds, statistical test, IIA criterion; committed **before** the experiment runs, never edited after results except as an appended, dated amendment).
- **C2 Design note** `campaign/DESIGN.md` (you write it; Luna workers implement from it): the full v1 forward path for atomic, depth-2 and depth-3 inputs. Cover which slices are active per op and per stage; where `Φ_anchor` is applied and what `h̃_k` is exactly; how domains receive only anchored child latents and `z_G` (never raw `x`) and how that bottleneck is enforced and tested; how `V_FFN`/`H_FFN` attach with raw-`x` blocking; the IIA intervention site; and how baselines are matched on active FLOPs, trainable parameters and gradient steps. Have one Luna review worker check the note against Appendix A before Phase 3 code is dispatched. Phase 2 and Step 0 do not wait for it.

### 5.1 Step 0: E2E re-verification (handoff M5-T1..T5)

- **S0-RUN (coordinator):** `cd /Users/ishaandixit/interesting_project/bhna && /Users/ishaandixit/interesting_project/.venv/bin/pytest tests/e2e -q`. If anything fails, rerun the tiers individually with `-m tier1` … `-m tier4` to localize it.
- **S0-FIX (Luna) →** S0-RUN, only if anything fails: fix regressions without invalidating Phase 1 checkpoints unless a real defect forces it (§2). Evidence: the full E2E command output passing, plus unit tests passing.
- **S0-AUDIT (Luna review):** the handoff's "adversarial audit" item: check that the E2E tests actually exercise what they claim (no tautological asserts, no skipped tiers, checkpoints really loaded).
- `HANDOFF.md` is already committed (commit `4a5c78c`). Commit any fixes.

### 5.2 Platform (Luna; starts immediately, in parallel with Step 0)

- **P1 Shared infrastructure:** `bhna/io.py` (or similar): checkpoint load/save with config-hash and parent-checkpoint provenance; the unified per-run JSON record `{experiment_id, seed, active_params, total_params, active_flops, atomic_r2, familiar_r2, heldout_r2, depth3_r2, mean_iia, checkpoint_path}` plus `arm`, `phase`, `git_sha`, `config_sha256`, `parent_checkpoint_sha256`, `device`, `wall_time_s`; an aggregation helper (mean ± std across seeds, per-seed preserved); the stage-to-`freeze_schedule` mapping from Decision 1.
- **P2 Freeze-safety harness:** a reusable check, used by every training script, that after an optimizer step (and at the end of each phase) all frozen slices, `input_stem`, norms, `readout` (when frozen), and prior-phase parameters are bit-identical to the parent checkpoint. This is the spec's parameter-safety rule. Cover AdamW momentum and weight-decay leakage: substrate tensors keep `weight_decay=0.0` or frozen rows are excluded from the optimizer.
- **P3 Run admission:** a small file-lock queue (`campaign/queue/`) so concurrent workers do not oversubscribe the machine: run ID, PID, start time, owner, terminal status JSON. Each job sets `torch.set_num_threads` and `OMP_NUM_THREADS` to the level chosen in §6.

### 5.3 Phase 2: functional extraction, E1 (Luna) → P1

- **E1-IMPL:** `bhna/extract.py` and `scripts/02_extract_masks.py`. Load `phase1_general_seed{0..4}.pt`, run atomic validation batches with `return_acts=True` over indices `0:160`, and partition them into `U` (64), `G1` (48), `G2` (48) with (a) activation frequency/magnitude, (b) Cluster-Aware Upcycling (activation whitening + clustering), and (c) a random partition control. Evaluate few-shot atomic retention per extracted mask. Save frozen binary masks per seed and method plus the E1 table.
- **E1-RUN:** all 3 methods × 5 seeds. Apply the spec's kill-switch exactly: if random matches functional extraction within noise across 5 seeds, lock fixed random masks into `bhna/extract.py` and record it.
- Note: Phase 1 trained `0:160` as one block and the config's `U/G1/G2` ranges are positional. E1's output masks may be non-contiguous index sets inside `0:160`. Downstream code must consume the mask files, not hard-coded ranges.

### 5.4 Anchor (Luna) → P1, C2 (can run in parallel with E1)

- **A-IMPL:** `bhna/anchor.py`: the frozen Canonical Interface Anchor (orthogonal 64×64 matrix + `LayerNorm`, seeded and saved), and Relative Representations over a fixed anchor set (needed by the E3 kill-switch and by v2). Unit tests: orthogonality, frozen-ness, determinism by seed, relative-representation invariance to orthogonal transforms of the latent.

### 5.5 Phase 3: anchored specialists, E2 (Luna) → E1-RUN, A-IMPL, C2, Decision 3

- **E2-IMPL:** `bhna/specialists.py` and `scripts/03_train_specialists.py`. Six specialists, one slice trainable at a time via `set_trainable_mask` (`S1_priv` = `160:200` … `S6_priv` = `360:400`, 40 units each), with frozen `U ∪ G_k` from E1, `input_stem`, norms, `readout` and every other slice frozen. Delta initialization (Drop-Upcycling / partial re-init) as the spec describes. Checkpoints at epochs 5, 10, 15, 25, 40.
- **E2-RUN:** 6 specialists × 5 seeds × all saved epochs. Gate: every specialist reaches standalone atomic R² ≥ 0.98 with consistent anchored latent norms across all six. Select the merge checkpoint per Decision 5, freeze, and record E2 (early stopping vs full convergence on downstream compositionality, measured once the downstream phases exist; rerun downstream on each epoch arm as needed).
- Specialists train independently, so dispatch them as parallel workers or parallel jobs when §6 measurements allow.

### 5.6 Phase 4: bottom-up domains, E3 (Luna) → E2-RUN

- **E3-IMPL:** `bhna/domains.py` and `scripts/04_train_domains.py`. Rank neurons inside each frozen `S_k_priv` by task attribution, tag the top 16 as `S_k^sub` (leaving 24 private). Build `D_lin`/`D_vec` from frozen `U`, `G_d`, the upward `S_k^sub` slices and 56 trainable private units (`D_lin_priv` `400:456`, `D_vec_priv` `456:512`). Enforce and test the bottleneck: domains see only anchored child latents `{h̃_k}` and `z_G`, never raw `x` (a test that perturbs raw `x` with the latents held fixed must leave the domain output unchanged). Train on intra-domain **familiar** compositions only (Decision 4).
- **E3-RUN:** Bottom-Up vs three controls (Top-Down domains, Bottom-Up without overlap, Flat sharing), 5 seeds each. Kill-switch (H1/H2): if Top-Down matches or beats Bottom-Up across 5 seeds, pause Phase 5, diagnose latent drift across `Φ_anchor`, swap to Relative Representations over a fixed anchor set, and rerun E3 before proceeding. Record both runs.

### 5.7 Phases 5–6: reserves, E4–E6 (Luna) → E3-RUN (after its kill-switch is resolved)

- **E6-IMPL:** `bhna/reserves.py` and `scripts/05_train_reserves.py`. `V_FFN` (96u) and `H_FFN` (32u), zero-initialized gates `alpha_V = alpha_H = 0`, strict raw-`x` blocking. Phase 5 trains `V_FFN` (+ `readout` per Decision 2) on familiar compositions, then freezes it. Phase 6 trains `H_FFN` for direct cross-domain specialist chaining.
- **E6-RUN:** V-first vs H-first vs Joint V+H vs Unified 128-unit reserve, plus reserve capacity sweeps at 5%, 10% and 20%, 5 seeds each. The spec labels the reserve deliverable "E4–E6" but only spells out E6. Define E4 and E5 in `PREREG.md` from the Phase 5 and Phase 6 main runs (for example E4 = V reserve contribution, E5 = H reserve contribution) and record that you did. Kill-switch (H3): if a unified 128-unit reserve matches separated V/H on held-out depth-2 and depth-3, simplify BHNA-v1 to the unified pool and record the negative result.

### 5.8 Stage 7: IIA audit and baselines, E9 (Luna)

- **IIA-IMPL** → C2, P1 (start early; test it on Phase 3 specialists and on synthetic models with known causal structure): `bhna/iia.py`. For every held-out pair `f_B(f_A(x))`, swap `h̃_A(x2)` into the `x1` forward pass and score against `f_B(f_A(x2))` with the criterion from Decision 6. Output per-pair IIA matrices (JSON) and heatmaps. Include a positive control (a model where the swap must succeed) and a negative control (a random-intervention site where it should fail).
- **BASE-IMPL** → P1, C2 (start in parallel with Phase 2): `bhna/baselines.py`: Dense FFN, Conventional MoE, Drop-Upcycling MoE, AdapterFusion, Frozen-Substrate Layer Expansion, plus the Top-Down variant used in E3. Make the matching budget a parameter so the final iso-FLOP / iso-parameter / iso-step matching can be computed from the finished BHNA-v1 numbers.
- **E9-RUN** → E6-RUN, IIA-IMPL, BASE-IMPL: `scripts/06_audit_baselines.py`. BHNA-v1 (5 seeds) vs all baselines (5 seeds each, matched active FLOPs, trainable parameters and gradient steps; report the matching table). Held-out depth-2 and depth-3.
- **V1-GATE (coordinator):** pass only if BHNA-v1 statistically outperforms the matched baselines on held-out depth-2 **and** depth-3 (Decision 7) **and** mean IIA > 95%. If IIA < 90%, specialists are being bypassed: dispatch a Luna worker to audit gradient paths and remove unintended information leaks, then rerun. If v1 still fails after real diagnosis, report the result honestly and ask the owner whether to run v2 as exploratory. Do not lower the gate, change the IIA criterion after the fact, or drop a baseline that wins.

### 5.9 BHNA-v2 (Luna) → V1-GATE passed (or owner approval)

- **V2-IMPL:** `bhna/v2_dynamic.py`: switch `Φ_anchor` to Relative Representations; replace static V/H matrices with the scale-normalized low-rank hypernetwork edge generator `E_ij = U_ij V_ij^T` (H4).
- **E7:** zero-shot integration of an independently retrained `S1'`.
- **E8:** zero-shot integration of an unseen 7th specialist `S7` = `L2 normalize`. This needs a v2 data path adding op 7 (one-hot width, encoder and leakage checks extended) without changing v1 data or tests. Phase 1 never saw it, as intended.
- If E7–E8 succeed: **Latent Workspace** (recurrent) for depth-3/4 chains, and **E10**, porting the masked substrate into a small 2-layer Transformer FFN. `scripts/07_run_v2_expansion.py`. Local compute is enough for the small E10 the spec describes. Ask before paying for cloud compute if E10 is expanded.
- If E7–E8 fail, record that, still produce v2 results, and skip only the parts the spec makes conditional.

### 5.10 Manuscript and release (Luna, coordinator integrates)

- **PAPER-SCAFFOLD** (start early, after P1): `paper/` LaTeX skeleton plus a generator script that builds every table and figure from `results/*.json` with no manual transcription. Install `matplotlib` per §2.
- **PAPER-FINAL** → all experiment Tasks: 5-seed tables (mean ± std, per-seed in the appendix), IIA matrices, the baseline matching table, every kill-switch and its outcome, the Phase 1 calibration deviation, and all `DECISIONS.md` entries that affect claims. Build the PDF with `pdflatex`.
- **RELEASE-PREP:** a reproducibility README with exact commands per stage, a checkpoint inventory with SHA-256, and a clean `git status`. Ask the owner before any push (§2).

### 5.11 Reviews (Luna review workers, continuous)

After each of E1, E2, E3, E6, IIA, BASE, E9 and v2 lands, dispatch a **different** Luna worker to review it read-only. Check: freeze-safety evidence; no raw-`x` leak into domains or reserves; no held-out data in training or model selection; per-seed results actually exist and match the checkpoints by hash; the PREREG was committed before the results; matching budgets are correct; the kill-switch logic follows the spec. Reviewers report findings with `file:line`. You send fixes to the producing worker.

## 6. Compute: measure, then scale

No fixed concurrency cap. Choose it from measurements:

1. Before the first heavy sweep, have the P3 worker run the same Phase 1-sized training job (a) on CPU vs MPS, and (b) on CPU at 1, 2, 4 and 8 concurrent jobs with `torch.set_num_threads` = `max(1, 10 // n)`. Record jobs/hour, peak RAM and swap. These models are tiny (≈44k active parameters), so several CPU jobs in parallel may beat MPS; measure it.
2. Use the configuration with the best measured aggregate throughput and no swapping. Re-measure if the job shape changes materially (for example the E10 Transformer).
3. Coding, reviews, LaTeX and analysis do not compete for the queue; keep them running while training jobs run.
4. Every long job writes a log, periodic resumable checkpoints and a final JSON status. A background PID alone is not proof of completion.

## 7. Integration and git

- Each coding lane works on its own branch in its own child worktree. You merge lanes into `master` after: unit tests pass, the relevant E2E tier passes, and the reviewer has no unresolved blocking findings.
- Run `pytest tests -q --ignore=tests/e2e` before and after every merge, and the full `tests/e2e` at each phase boundary. Use the venv's pytest and the `PYTHONPATH` rule from §3.
- Commit code separately from results. Commit `campaign/` files as they change. Checkpoints stay untracked (git-ignored); record their hashes in results JSON and the checkpoint inventory.
- Release finished workers' worktrees when no one will use them. Keep the branches until merged.

## 8. Worker spec template (fill one per Task)

```markdown
# <TASK_ID>: <title>

Repo: /Users/ishaandixit/interesting_project/bhna (you are in a child worktree; use paths relative to it)
Python: /Users/ishaandixit/interesting_project/.venv/bin/python  (pytest: same dir)
Before anything: export PYTHONPATH="$(pwd)"; python -c "import bhna; print(bhna.__file__)" must print a path inside THIS worktree.
Checkpoint store (read): /Users/ishaandixit/interesting_project/bhna/checkpoints/<inputs>
Checkpoint store (write, new files only): /Users/ishaandixit/interesting_project/bhna/checkpoints/<phase>/<arm>/...
Compute: acquire a slot via campaign/queue before training; threads = <N from §6>; device = <cpu|mps from §6>.

Goal: <what and why, linking Appendix A stage and DESIGN.md section>
Inputs/dependencies: <files, masks, checkpoints, decisions D#>
You may edit: <exact files/dirs>. Do not edit: <everything else, esp. other lanes' files and Phase 1 checkpoints>.
Must implement: <bullets>
Pre-registered experiment (if any): campaign/PREREG.md#<id>; do not change arms/metrics/criteria.
Acceptance evidence (all required):
- Unit tests added and passing: <command + expected>
- Freeze-safety check output for every training run
- Results files: <paths>, one JSON per (arm, seed) in the unified schema
- Aggregate table: <path>
- Gate/kill-switch verdict with numbers
A non-zero exit of <command> means the Task failed (unless stated otherwise).
Report via worker_done: what changed (files), exact commands run with exit codes, key numbers, anything unfinished or uncertain. Ask the coordinator (orca orchestration ask) instead of guessing on design questions.
```

## 9. Honest completion

The campaign is finished when every Task in the manifest is either done with evidence or blocked on a named owner decision. Every arm named in Appendix A needs one of: a measured result, a documented infeasibility with evidence, or an explicit open blocker. Do not drop an arm because its result is inconvenient, do not report only the best seed, and do not mark an experiment complete because its code merged.

Final report (`campaign/FINAL_REPORT.md`, also summarized in chat): per Task the outcome, evidence paths and key numbers; the v1 gate verdict with the statistics; each kill-switch and what it triggered; v2 outcomes; deviations from the spec and why; open questions for the owner; and the one command the owner runs to push the release when they choose to.

---

## Appendix A: owner's original BHNA v1.1 specification (verbatim, authoritative for the science)

The Phase 1 implementation tutorial that followed this text in the original request is omitted because Phase 1 is complete.

````markdown
Execute BHNA v1.1 as an **8-week, gate-driven engineering pipeline** split into two strict releases: **BHNA-v1 (Weeks 1–6)** proves hypotheses H1–H3 with formal causal verification (IIA greater than 95%), and **BHNA-v2 (Weeks 7–8)** unlocks the dynamic hypernetwork edge generator (H4), zero-shot specialist expansion, and manuscript completion only after v1 clears its gates.

## 1. Target Repository Layout

Build all experiments inside a single modular repository so every phase loads the exact checkpoint produced by the previous stage:

```text
bhna/
├── configs/
│   └── bhna_v1.yaml           # Shared dims (d_model=64, d_sub=512), seeds 0..4
├── bhna/
│   ├── data.py                # R^4 transforms, 18/12 split, depth-3, leakage checker
│   ├── substrate.py           # Contiguous masked FFN substrate + GeneralCloud
│   ├── extract.py             # Activation, Cluster-Aware Upcycling, & random masks
│   ├── anchor.py              # Frozen orthogonal & Relative Representation anchors
│   ├── specialists.py         # Specialist masks, delta init, early-stopping hooks
│   ├── domains.py             # Upward slice selection + bottlenecked D_lin / D_vec
│   ├── reserves.py            # Bottlenecked V_FFN (96u) & H_FFN (32u), alpha=0 gates
│   ├── iia.py                 # Interchange Intervention Accuracy causal auditor
│   ├── baselines.py           # Dense, MoE, Drop-Upcycling, AdapterFusion, Top-Down
│   └── v2_dynamic.py          # Low-rank hypernet H_theta + recurrent Latent Workspace
├── scripts/
│   ├── 01_train_general.py    # Phase 1 + benchmark gap check
│   ├── 02_extract_masks.py    # Phase 2 + E1 extraction ablation
│   ├── 03_train_specialists.py# Phase 3 + early-stopping checkpoint sweep
│   ├── 04_train_domains.py    # Phase 4 + E3 Bottom-Up vs. Top-Down test
│   ├── 05_train_reserves.py   # Phases 5–6 + E6 schedule & split ablations
│   ├── 06_audit_baselines.py  # E9 IIA causal audit + iso-FLOP baseline suite
│   └── 07_run_v2_expansion.py # E7–E8 zero-shot S1'/S7 + E10 Transformer FFN test
├── results/                   # Per-seed JSON metrics, IIA matrices, saved plots
└── paper/                     # LaTeX manuscript, auto-generated tables & figures

```

---

## 2. End-to-End 8-Stage Execution Blueprint

1. **Lock the Benchmark & Leakage Verifier:** Week 1, Days 1–3 | Deliverable: bhna/data.py + verified dataset splits.
Implement all six $\mathbb{R}^4$ atomic transforms (`rotate`, `scale`, `shear`, `translate`, `project`, `reflect`), the balanced cyclic split (18 familiar depth-2 pairs, 12 held-out depth-2 pairs), and a depth-3 extrapolation split. Write `verify_no_algebraic_leakage()` to compare outputs and numerical Jacobians across random probe vectors so no held-out pair algebraically collapses onto a training pair. Add an **Oracle Composition** script that chains ground-truth operations to establish the theoretical ceiling ($R^2 = 1.0$).

* **Go/No-Go Gate:** Leakage checker passes with zero equivalent pairs across all splits; deterministic data loaders verified across seeds `0..4`.


2. **Train Phase 1 General Cloud & Calibrate the Gap:** Week 1, Days 4–7 | Deliverable: phase1_general_seed{0..4}.pt.
Run `01_train_general.py` using the masked contiguous substrate (`0:160` active, `weight_decay=0.0` on substrate tensors so inactive slots `160:512` stay untouched). Log 5-seed mean $\pm$ std for MSE and $R^2$ on Atomic, Familiar, and Held-Out splits. Once calibrated, **permanently freeze** `input_stem` and substrate indices `0:160` (`U, G1, G2`) so all downstream specialists share one fixed coordinate frame.

* **Go/No-Go Gate:** Atomic $R^2 \ge 0.98$, Familiar $R^2 \ge 0.95$, and Held-Out $R^2 \le 0.65$. If the dense General Cloud already exceeds $0.85$ on held-out pairs, shrink familiar pairs from 18 to 12 (cyclic offsets 1 and 2 only) to widen the compositional gap before continuing.


3. **Run Phase 2 Functional Mask Extraction (E1):** Week 2 | Deliverable: E1 ablation table + frozen U/G masks.
Pass atomic validation batches through the frozen General Cloud with `return_acts=True`. Partition indices `0:160` into Universal $U$ (64 units) and domain-aligned $G_1, G_2$ (48 units each) using three methods: **(a) Activation frequency/magnitude**, **(b) Cluster-Aware Upcycling** (activation whitening + clustering), and **(c) Random partition control**. Evaluate few-shot atomic retention for each extracted subnetwork mask.

* **Kill-Switch:** If random masks match functional extraction within noise across 5 seeds, abandon complex discovery and lock fixed random masks into `bhna/extract.py`.


4. **Train Phase 3 Anchored Specialists (E2):** Week 3, Days 1–4 | Deliverable: Early-stopped specialist checkpoints + frozen anchor.
Build the shared frozen **Canonical Interface Anchor** ($\Phi_{\text{anchor}}$ orthogonal $64 \times 64$ matrix + `LayerNorm`) in `bhna/anchor.py`. Train specialists $S_1 \dots S_6$ independently on their respective atomic ops using frozen $U \cup G_k$ masks plus 40 private delta neurons per specialist (`Drop-Upcycling` / partial re-initialization). Save checkpoints at epochs `5, 10, 15, 25, 40` to test whether **aggressive early stopping** improves downstream compositionality over full convergence.

* **Go/No-Go Gate:** Every specialist reaches standalone atomic $R^2 \ge 0.98$ with consistent anchored latent norms across all six clouds. Freeze all specialist weights after selecting the optimal merge checkpoint.


5. **Construct Phase 4 Bottom-Up Parent Domains (E3):** Week 3, Days 5–7 & Week 4, Days 1–2 | Deliverable: E3 H1/H2 validation results.
Rank internal neurons within each frozen specialist (`S1_priv..S6_priv`) by task attribution and tag the top 16 units per specialist (`S1_sub..S6_sub`) for **upward inheritance**. Construct $D_{\text{lin}}$ and $D_{\text{vec}}$ inheriting frozen $U$, $G_d$, upward specialist slices, and 56 trainable private domain neurons. **Enforce the strict bottleneck:** domains receive only anchored child latents $\{\tilde{h}_k\}$ and $z_G$—never raw $x$. Train $D_{\text{priv}}$ on intra-domain compositions and benchmark directly against three controls: **Top-Down domains**, **Bottom-Up without overlap**, and **Flat sharing**.

* **Kill-Switch (H1/H2 Core Test):** If Top-Down matches or beats Bottom-Up across 5 seeds, pause Phase 5 immediately—diagnose latent drift across $\Phi_{\text{anchor}}$ and swap the orthogonal anchor for **Relative Representations** over a fixed anchor set before proceeding.


6. **Train Phases 5–6 Bottlenecked Reserves & Schedule Ablations (E4–E6):** Week 4, Days 3–7 & Week 5, Days 1–3 | Deliverable: E4–E6 reserve ablation tables.
Implement standalone `V_FFN` (96 units, 75% reserve) and `H_FFN` (32 units, 25% reserve) with zero-initialized scalar residual gates ($\alpha_V = 0, \alpha_H = 0$) and strict raw-$x$ blocking. Train Phase 5 (`V_FFN` + readout) on familiar compositions, freeze `V_FFN`, then train Phase 6 (`H_FFN`) for direct cross-domain specialist chaining. Run **E6 ablations**: V-first vs. H-first vs. Joint V+H vs. Unified 128-unit reserve, plus reserve capacity sweeps (5%, 10%, 20%).

* **Kill-Switch (H3 Core Test):** If a single unified 128-unit reserve matches separated V/H reserves on held-out depth-2 and depth-3 compositions, simplify BHNA-v1 to a unified reserve pool and record the negative result cleanly.


7. **Execute Causal IIA Audit & Iso-FLOP Baselines (E9):** Week 5, Days 4–7 & Week 6 | Deliverable: IIA heatmaps + matched-FLOP baseline comparison.
Implement `bhna/iia.py` to run **Interchange Intervention Accuracy (IIA)** across every held-out pair $f_B(f_A(x))$: swap $\tilde{h}_A(x_2)$ into the $x_1$ forward pass and measure exact match against $f_B(f_A(x_2))$. Then benchmark BHNA-v1 (5 seeds, matched active FLOPs, matched trainable parameters, matched gradient steps) against **Dense FFN**, **Conventional MoE**, **Drop-Upcycling MoE**, **AdapterFusion**, and **Frozen-Substrate Layer Expansion**.

* **Hard v1 Acceptance Gate:** BHNA-v1 must statistically outperform matched baselines on held-out depth-2 and depth-3 compositions **and** achieve mean IIA greater than 95%. If IIA falls below 90%, specialists are being bypassed—audit gradient paths and remove any unintended information leaks before moving to Stage 8.


8. **Unlock BHNA-v2 Expansion, Scaling & Manuscript (E7–E8, E10):** Weeks 7–8 | Deliverable: v2 zero-shot tests, Transformer port, LaTeX paper & GitHub release.
Only after Stage 7 passes, unlock v2 in `bhna/v2_dynamic.py`: switch $\Phi_{\text{anchor}}$ to **Relative Representations**, replace static $V/H$ matrices with the scale-normalized low-rank hypernetwork edge generator ($E_{ij} = U_{ij} V_{ij}^\top$), and run **E7–E8** testing zero-shot integration of an independently retrained checkpoint $S_1'$ and an unseen 7th specialist $S_7$ (`L2 Normalize`). If E7–E8 succeed, add the recurrent **Latent Workspace** for depth-3/4 chains and port the masked substrate into a small 2-layer Transformer FFN (**E10**). Finally, compile the LaTeX paper with auto-generated 5-seed tables, IIA matrices, and every triggered kill-switch documented transparently, then push reproducible scripts and checkpoints to GitHub.


---

## 3. Experimental Discipline & Compute Standards

* **Compute Budget:** Every BHNA-Small run (640 total hidden units, 60k samples, 40 epochs) trains in roughly 1–3 minutes on local MPS/CUDA hardware. A full 5-seed sweep of any single ablation takes under 15 minutes—run fast local iterations for Stages 1–7, and reserve cloud GPU compute only if you expand E10 into multi-layer Transformers.
* **Unified Logging Schema:** Save one JSON record per run containing `{experiment_id, seed, active_params, total_params, active_flops, atomic_r2, familiar_r2, heldout_r2, depth3_r2, mean_iia, checkpoint_path}` so your LaTeX tables and matplotlib figures generate directly from raw logs with zero manual transcription.
* **Parameter-Safety Rule:** Whenever you freeze a mask slice inside `BHNASubstrate`, verify with a unit test (`assert torch.allclose(W1_before[frozen_idx], W1_after[frozen_idx])`) after one optimizer step. Masked zero-gradients still drift if weight decay or momentum buffers leak onto frozen rows.

---
````

## Appendix B: Phase 1 results (from `results/phase1_general_summary.json`)

Calibration: `familiar_offsets` [1,2,3] → [1,2] (round 0, held-out R² 0.8067) → [1] (round 1, held-out R² 0.7073) → passed in round 2.

| Split | R² (5-seed mean ± std) | MSE | Gate |
|---|---|---|---|
| Atomic | 0.9975 ± 0.0005 | 0.0025 | R² ≥ 0.98, MSE ≤ 0.02 |
| Familiar | 0.9812 ± 0.0026 | 0.0185 | R² ≥ 0.95, MSE ≤ 0.05 |
| Held-out | 0.5748 ± 0.0128 | 0.4209 | R² ≤ 0.65 |
| Depth-3 | 0.6456 ± 0.0121 | 0.3417 | (reported) |

Active params 43,524 / total 151,110; active FLOPs 85,760. Checkpoints: `checkpoints/phase1_general_seed{0..4}.pt`. Unit tests 28/28 passing at handoff.
