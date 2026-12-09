# BHNA v1.1 • Orca run run_14f64fc2f7d7

| Task | Owner | Prerequisites | Evidence or state |
|---|---|---|---|
| C0/C1/C2 | Coordinator | Phase 1 | Inventory, decisions, preregistration and reviewed design in this directory |
| S0-RUN/AUDIT/FIX | Coordinator / Luna | Phase 1 | 28 unit and 152 E2E passed; audit corrections in 728f90f, worker verified full suite |
| P1/P2 | Luna | None | Integrated checkpoint provenance and freeze checker, 4834c5a and 247ef4f |
| P3 | Luna | None | Queue merged, benchmark reconciliation in progress |
| E1-IMPL/RUN | Luna | P1 | Ready for extraction, no training |
| A-IMPL, BASE-IMPL, IIA-IMPL | Separate Luna workers | P1, C2 | Ready |
| PAPER-SCAFFOLD | Luna | P1 | Ready |
| E2-IMPL/RUN | Luna | E1 reviewed, anchor, C2 review, P2/P3 | Pending |
| E3-IMPL/RUN | Luna | E2 gate | Pending |
| E4/E5/E6 | Luna | E3 including anchor fallback | Pending |
| E9-RUN | Luna | E6, IIA, BASE | Pending |
| V1-GATE | Coordinator | E9 review | Pending |
| V2-IMPL/E7/E8 | Luna | V1-GATE | Locked |
| Workspace/E10 | Luna | E7/E8 success | Locked |
| Scientific reviews | Independent Luna per lane | E1,E2,E3,E6,IIA,BASE,E9,v2 producers | Pending each submission |
| PAPER-FINAL/RELEASE-PREP | Luna / coordinator | All measured or gated tasks | Pending |

## Integration update

The anchor (db575c4) and corrected benchmark (35e5ece) are merged. Post-merge unit suite passed 42 tests. E1 is split between partitioning and the data/retention CLI. IIA is back with its producer after independent review. Baseline routing and manuscript tables are in progress. See decision 8 for measured device admission.

## E1 release

All 15 full-covariance E1 cells and five selected masks are measured and hash-verified. See results/e1_final/selection.json and results/e1_unified/. Activation retention leads at 0.88666; random fails equivalence. The E1 phase boundary passed 54 unit and 152 E2E tests. IIA utilities, baseline implementations and paper scaffold are integrated. Their actual stage-7 and manuscript results depend on later experiments. Specialist implementation has three parallel child worktrees (bhna-e2-model, bhna-e2-loop, bhna-e2-cli), with checkpoint selection in bhna-e2-gate. No E2 outcome yet.

## E2 release

All 30 specialists (seeds 0–4 × ops 0–5) trained on MPS, one job at a time, 150 checkpoint records in results/e2/. Selection (validation only) chose epoch 40 for every seed. Gate passed: all 30 confirmatory eval atomic R² ≥ 0.9982, all anchored norms 8.000 (√64). Independent read-only review found no blocking issues; a bitwise audit of seed0/op3 confirmed no drift of frozen parent parameters. Amendment A1 (chained comparators, compounding depth) preregistered before E3. E3 is unblocked.

## A2 result (capacity-matched dense control)

Dense-FT (units 160:400 trained jointly, all inputs through 0:400, 56,280 updates vs 56,400) selected epoch 40 for all seeds, no flags. Preregistered A2 verdicts, specialist_chain − dense_chain log10 FVU: depth 2 = +0.144, 90% CI [0.071, 0.217], "Dense better"; depth 8 = +0.051, CI [−0.039, 0.141], "Inconclusive". Dense_chain − phase1_chain ≈ −0.79 to −0.87 at all depths, i.e. the A1 specialist gain is explained by added trained capacity, not modularity. Descriptive only: specialist slope is 0.014 log10/step lower than dense (CI [−0.024, −0.005]), so the gap narrows with depth. Specialists use 152 active units per input vs 400 for dense.

## Exploratory pilot: late op addition (not preregistered)

scripts/pilots/pilot_plugin.py, results/pilot_plugin/pilot_plugin.json. 3 seeds, 20k examples/op, 15 epochs, CPU. Dense joint training on all six ops beat specialists (chain log10 FVU d2 −2.85 vs −2.45, d8 −2.25 vs −1.88). Adding op 5 after ops 0–4 without old data: dense fine-tune dropped old-op R² 0.9997→0.9865 (all units) / 0.9831 (new units only), chain log10 FVU d2 −1.61/−1.51 and d8 −0.81/−0.73 vs specialists −2.45/−1.88, consistent in every seed. This pilot informed Amendment A3 and is disclosed there. scripts/pilots/headroom_chain_check.py is the pre-A1 chaining diagnostic.

## A3 result (late-op addition)

All 5 seeds, all arms, freeze audits passed; EWC λ=1000 selected in every seed. Preregistered primary, spec − replay5 chain log10 FVU: depth 2 = −0.008, 90% CI [−0.064, 0.047], "Equivalent"; depth 8 = −0.104, CI [−0.193, −0.016], one-sided p = 0.033, "Specialists better" (mean only just past the −0.1 threshold). Descriptive: naive fine-tune, new-units-only and EWC forget heavily (old-op log10 FVU −1.3 to −1.6 vs −4.07 before); replay1 −3.03, replay5 −3.43; gated dense keeps old ops exactly (−4.07) and beats spec on chains (spec − gated +0.114 d2, +0.060 d8). Specialists have the most accurate old-op atomics of any arm (spec − dense_joint −0.53, spec − gated −0.26) yet lose to dense_joint and gated on chains.

## Exploratory drift diagnostic and width pilot (not preregistered)

scripts/pilots/drift_diagnostic.py, results/pilot_drift/. Chain states do not drift (median norm ≈1.7 at every step); specialists extrapolate to wider inputs better than dense (log10 relMSE at 4σ −1.08 vs −0.56). The chain deficit comes from ops 4 and 5: per-op log10 relMSE spec vs dense_joint = ops 0–3 −4.0…−5.0 vs −3.7…−4.1, op4 −3.12 vs −3.28, op5 −2.77 vs −3.04. The A3 "specialists best on old-op atomics" reading reflected averaging per-op log FVU (a geometric mean favoring easy ops). Width pilot, seed 0 (scripts/pilots/width_pilot.py): op4 val log10 FVU −3.08/−3.42/−3.60 at width 40/80/120; op5 −2.80/−3.24/−3.36; ops 0–3 at width 20 −3.52, −4.33, −4.42, −4.62. Motivated Amendment A4.

## A4 result (difficulty-aware widths)

30 specialists trained (widths 20/20/20/20/80/80), gate passed, epoch 40 selected for all seeds. Preregistered primary, spec_alloc − dense_joint chain log10 FVU: depth 2 = −0.108, 90% CI [−0.173, −0.043], one-sided p = 0.012, "Specialists better"; depth 8 = −0.173, CI [−0.249, −0.096], p = 0.004, "Specialists better". Advantage grows with depth (−0.108, −0.115, −0.152, −0.162, −0.173). Also better than gated (−0.137 d2, −0.164 d8) and E2 specialists (≈ −0.22 at all depths). Active units per input 132–192 vs 400 for dense. Caveats: the depth-2 mean barely clears −0.1 and seed 1 is ≈0 there; the allocation came from a seed-0 pilot (disclosed), and the dense control received no matching tuning iteration.

## A5 result (tuning-matched dense control)

Dense with per-op loss weights 0.5/0.5/0.5/0.5/2/2 was worse than unweighted dense on validation in all 5 seeds (mean val FVU higher), so dense_best = dense_joint everywhere. Preregistered primary, spec_alloc − dense_best: depth 2 −0.108 [−0.173, −0.043] p=0.012 "Specialists better"; depth 8 −0.173 [−0.249, −0.096] p=0.004 "Specialists better" (identical to A4). spec_alloc − dense_reweighted: −0.21 to −0.38 at all depths. The A4 result survives the matched tuning iteration.

## A6 result (learned-routing baselines in the substrate)

All 15 runs complete (fusion_e2 selected epoch 15 for seed 0, 40 elsewhere). Preregistered primary, spec_alloc − moe_top1 chain log10 FVU: depth 2 = −0.474, 90% CI [−0.532, −0.415]; depth 8 = −0.466, CI [−0.527, −0.404]; both "Specialists better" (p < 1e-4). Secondary: spec_e2 − moe_top1 −0.22 / −0.24 (oracle routing beats learned routing even at equal widths); spec_alloc − moe_top2 −0.30 / −0.37; spec_alloc − fusion_e2 −0.25 / −0.22. Learned top-1 routing purity 0.55 (top-2 0.32) despite the op one-hot in the router input. Fusion over frozen E2 specialists reproduces the E2 specialist chain to two decimals (−3.01 / −2.41). The A6 driver required coordinator fixes before the production run (commit 2736c0d).

## A7 result (confirmatory replication, fresh seeds 5–9)

Full pipeline rerun on never-inspected seeds with nothing re-tuned. Phase 1 gate passed (atomic 0.9976, familiar 0.9805, held-out 0.597); E2/A4 selection gate passed (epoch 40 for every seed). Preregistered primary, chain log10 FVU: spec_alloc − dense_joint depth 2 = −0.120, 90% CI [−0.171, −0.069], p = 0.004; depth 8 = −0.168, CI [−0.222, −0.114], p = 0.001. spec_alloc − moe_top1 depth 2 = −0.458 [−0.512, −0.404]; depth 8 = −0.512 [−0.570, −0.454] (p < 1e-4). All four verdicts "Specialists better": REPLICATED. Pooled seeds 0–9 (not confirmatory): vs dense −0.114 / −0.170, vs MoE −0.466 / −0.489.

## A8 result (in-context operation inference, seeds 0–9)

No op labels; the op must be inferred from 4 demonstrations by an identical learned front end (task loss only) over frozen back ends. Preregistered primary, chain log10 FVU: spec_ic − dense_ic depth 2 = −0.800, 90% CI [−1.229, −0.370], p = 0.004; depth 8 = −0.743 [−1.133, −0.353], p = 0.003. spec_ic − moe_ic depth 2 = −1.021 [−1.437, −0.604]; depth 8 = −0.929 [−1.312, −0.547] (p < 0.001). All four "Specialists better". Mechanism (descriptive): the front end reached ≥99.8% op accuracy with specialists on 10/10 seeds, but merged two ops (83.3% = 5/6) with dense on 3/10 seeds and with MoE on 4/10. Exploratory, excluding every seed with a collapse in any arm (seeds 0,2,3,5,6,9): specialists still lead dense by −0.42/−0.38 and MoE by −0.48/−0.43 at depths 2/8. Cost of not being told the op (vs the oracle-label result): spec +0.29/+0.39, dense +0.98/+0.96, MoE +0.85/+0.83. Caveat: back ends are frozen and were trained on exact one-hots; dense/MoE receive the soft op code as input while specialists mix outputs; jointly fine-tuned back ends were not tested.

## A9 result (in-context inference, jointly fine-tuned back ends, seeds 0–9)

Back-end trainable coordinates fine-tuned jointly with the front end (back-end lr 0.001). Preregistered primary, chain log10 FVU: spec_ft − dense_ft depth 2 = −0.161, 90% CI [−0.192, −0.131], p = 2e-6; depth 8 = −0.124 [−0.187, −0.061], p = 0.003. spec_ft − moe_ft depth 2 = −0.434 [−0.479, −0.389]; depth 8 = −0.361 [−0.443, −0.279]. All four "Specialists better" (depth-8 dense mean only modestly past −0.1; seed 9 favours dense at depth 8). Fine-tuning closes most of the A8 gap for dense (ft − ic −0.61/−0.57) and MoE (−0.56/−0.52) but not for specialists (+0.03/+0.05). Op collapses (op accuracy < 0.95): spec 0/10, dense 1/10, MoE 3/10. With fine-tuned back ends the in-context advantage is about the size of the oracle-label A4/A7 advantage over dense, i.e. A8's larger gap was mostly frozen back ends handling an unfamiliar soft code.

## Re-scoped plan (2026-12-04, DECISIONS 10)

| Stage | State |
|---|---|
| E3 hierarchy, E4–E6 reserves | Closed before implementation (DECISIONS 10) |
| E9 IIA gate | Closed: trivially ≈1 for any chained model (DECISIONS 10) |
| A1–A9 | Complete and published (results/, paper/main.pdf) |
| Plug-in new skill (v2 aim) | Proposed; design choice pending owner approval |

## A10 result (plug-in of a new L2-normalize operation, seeds 0–9)

Op 7 (L2-normalize, never seen by the parent) added with op-7 data only; op label given. Preregistered primary, mixed-chain log10 FVU: spec_plug − dense_replay5 depth 2 = −0.021 [−0.055, 0.014] "Equivalent"; depth 8 = −0.254 [−0.275, −0.233], p = 2e-9, "Specialists better". spec_plug − dense_gated depth 2 = +0.069 [0.045, 0.092] "Equivalent"; depth 8 = −0.022 [−0.043, −0.000] "Equivalent". spec_plug − dense_naive ≈ −2.55 / −2.64 (naive fine-tuning destroys old ops). Old-op retention: spec_plug and dense_gated bit-identical to their start models in every seed; replay and naive degrade. New-op atomic R² ≈ 0.999 in every arm. Mixed chains condition on ≥1 op 7 (rejection sampling), so op 7 is over-represented in early positions; all arms share identical chain sets. Production run was interrupted three times by the 2-hour background limit while the machine was on battery under heavy load; the resumable driver skipped finished arms and no run was repeated or overwritten.

## A11 result (automatic validation-only width allocation, seeds 0–9)

300-cell width grid (10 seeds × 6 ops × widths 10/20/40/60/80) trained on MPS in two resumable chunks (first chunk stopped by the 2-hour background limit; finished cells were skipped, none retrained). Chosen allocations: op0 40 (10/10 seeds), ops 1–3 mostly 20 (occasionally 10), op4 60 (8/10) or 80, op5 80 (10/10); total 240 in every seed. Preregistered primary, spec_auto − dense_joint chain log10 FVU: depth 2 = −0.139, 90% CI [−0.174, −0.105], p = 2e-5; depth 8 = −0.208 [−0.250, −0.165], p = 4e-6; both "Specialists better". Secondary: spec_auto − spec_alloc (hand A4 widths) −0.025 / −0.037 (within ±0.1, small consistent gain); spec_auto − moe_top1 −0.491 / −0.526. The hand allocation's main deviation from the rule is op0 (20 vs 40 units).
