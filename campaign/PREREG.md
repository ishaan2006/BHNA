# Preregistration • 2026-12-03

Use seeds 0–4, paired evaluation inputs and existing Phase 1 split definitions. All trained arms use 60,000 samples and 40 epochs unless the specified early checkpoint is the intervention. Report all seeds, sample SD, losses and split R². Train/validation/test random streams must be disjoint; persist actual stream IDs. Gate comparisons below use seed as the unit. Report paired t estimates and exact signed-rank sensitivity, plus 95% paired bootstrap intervals over examples with pair strata and seeds retained. All threshold comparisons use unrounded data.

* E1: Estimate atomic retention with each frozen U+G_d subnetwork on identical 64 validation examples per op, independent of mask fitting. Compare activation, whitened clustering and seeded random. Use random when its paired 90% CI for difference against each functional arm lies inside ±0.01 R², or it beats both. Otherwise choose better mean functional validation retention, ties favor activation.
* E2: Record six op-specific atomic R² and interface norms at epochs 5,10,15,25,40. Select per seed the common epoch with best mean disjoint atomic-validation R² among epochs at which every specialist clears 0.98, ties favor earlier. Confirm on independent atomic evaluation, with mean norm per specialist within 1% of sqrt(64). Report downstream depth-2/3 at all five epochs using identical downstream training and the selected E3/E6 architecture.
* E3: Compare bottom-up, top-down, bottom-up without overlap, flat sharing by held-out intra-domain R². Trigger anchor diagnosis and relative representation repeat when mean top-down minus bottom-up is nonnegative or its paired 90% CI lies within ±0.01. Report depth-3 and all-pair R² as well.
* E4: compare domain-only with V-first after its V stage. E5: compare V-only with V then H. E6: cross V-first, H-first, joint and unified at default 128 and 5/10/20% of 640 (32,64,128; reuse 128). Separated widths split 75/25. Equalize update counts across schedule arms and publish allocation. Main gate candidate defaults to 128 V-first unless unified matches or beats it on both held-out metrics (paired 90% CI inside ±0.01 or positive mean superiority with one-sided paired p<0.05 on each metric).
* E9: per held-out ordered pair, fix tau as 95th percentile of unintervened four-vector Euclidean prediction error on separate calibration examples of that same pair used only after all training and selection. Swap succeeds when distance to donor target ≤tau and strictly smaller than distance to base target. Publish matrices at calibration percentiles 50,75,90,95,99. Macro-average equally across pairs then seeds. Require mean IIA >0.95; below 0.90 investigate bypasses, correct unintended paths and rerun under a documented amendment.
* E9 baselines: dense, conventional MoE, Drop-Upcycling MoE, AdapterFusion and frozen-substrate expansion. Pair each baseline with BHNA by seed for held-out depth-2 and depth-3. Require positive mean improvement and one-sided paired t p<0.05 for every comparison (joint intersection requirement), with exact signed-rank and paired bootstrap sensitivity reported. Require identical steps and within 1% of each active compute and trainable parameter target; record infeasibility rather than silently relaxing.
* E7/E8 conditional on v1: freeze integrator, independently retrain a replacement rotate specialist or add L2-normalize through explicit v2 encoding. Measure atomic, pair and depth-3 R² on chains involving the new child; declare success for each if all five standalone atomics reach 0.98 and mean compositional improvement over omitting the new interface is positive with paired one-sided p<0.05 on both depths. If both pass compare recurrent workspace and 2-layer transformer FFN port with depth-3/4 controls (E10); report budget, R² and IIA.

## Amendment A1 • 2026-12-03 (recorded before any E3 code, training or results)

Motivation, disclosed in full: after E2 began, the coordinator measured on held-out depth-2 pairs that the Phase 1 parent scores R² 0.53–0.60 when both ops are encoded in one step, but 0.994–0.996 when applied as two chained atomic steps (op A, feed its prediction back with op B). Zeroing a specialist's private units dropped its atomic R² from ≥0.998 to 0.72–0.98. No E3/E6/E9 outcome existed. All original endpoints and rules above are retained unchanged; A1 adds comparators and endpoints.

* Comparators (no training, evaluated on identical examples per seed):
  - Phase1-direct: the parent with both ops of a pair in one encoding; for depth >2, forward_autoregressive_depth3-style (joint first pair, then chained atomic steps).
  - Phase1-chain: the parent applied as successive atomic steps, encode_sample(prev, op_k, p_k, NONE, 0), prev starting at x.
  - Specialist-chain: each step uses the E2-selected specialist for op_k on the same atomic encoding (readout output fed forward). Isolates per-step precision without the domain hierarchy.
  - BHNA: every E3 arm and the selected E3/E6 architecture.
* Evaluation sets (evaluation only, never used for training, selection or calibration): per seed, depth 2 = the 24 held-out ordered pairs × 250 examples (generator seed×1_000_003+90_100); depths d ∈ {3,4,6,8} = 2000 chains each (generator seed×1_000_003+90_000+d), op sequences uniform over 0..5 with no two consecutive ops equal. x ~ N(0,I₄) drawn first, then each step's params via _sample_params(n,4,0.25,g) in step order. No teacher forcing.
* Clarification (before any A1 run): op sequences use first op uniform on 0..5, then op_k = (op_{k−1}+u_k) mod 6 with u_k uniform on 1..5 (uniform over all no-repeat sequences); ops are drawn as one block before x. Depth 2 draws x, then p1, then p2.
* Metric: log10 FVU, FVU = 1 − R² (compute_r2, truth first), floored at 1e-12. Also report R² and per-depth slope (OLS of log10 FVU on depth over {2,3,4,6,8}) per seed.
* Primary A1 endpoints, contrast = selected BHNA architecture minus Phase1-chain, paired across seeds 0–4:
  P1 held-out depth-2 log10 FVU; P2 depth-8 log10 FVU.
  Superiority on an endpoint: mean difference ≤ −0.1 (≥~21% less unexplained variance) and one-sided paired t p < 0.05.
  No benefit beyond chaining: paired 90% t-interval within ±0.1. Otherwise: inconclusive.
  Report verbatim, whichever applies; a "no benefit" outcome must be stated in the abstract.
* Secondary: same contrasts at depths 3,4,6 and for slope; BHNA minus Specialist-chain (hierarchy contribution); Specialist-chain minus Phase1-chain (specialization contribution). No multiplicity correction claims; secondary results are descriptive.
* E9 tables add Phase1-chain and Specialist-chain rows for accuracy context (IIA undefined for them).

## Amendment A2 • 2026-12-03 (recorded before any dense-control code or results)

Purpose: test whether the A1 specialist-chain advantage over Phase1-chain (mean −0.73 log10 FVU, results/a1_chain) is explained by the 240 extra trained units rather than op-specific modularity.

* Dense-FT control, per seed 0–4: start from the pinned Phase 1 parent. Initialize units 160:400 exactly as the six E2 specialists did (apply each op's Specialist initialization to its own slice; slices are disjoint). Train all 240 units 160:400 jointly (W1 rows, b1, W2 columns, both layers); freeze everything else bitwise (stem, norms, readout, units 0:160, 400:512, reserves), verified after first update and at every checkpoint. Active mask for every input: all units 0:400 (no routing, no op-specific units). Trainable parameter count is identical to the six specialists combined; active compute per step is larger (400 vs 152 units), which favors the control.
* Data and updates: the union of the six E2 training streams (make_atomic_stream(op, seed, "train", 60000) for op 0..5; 360,000 examples, identical to what the specialists saw), shuffled per epoch with generator seed×1_000_003+84_000+epoch, batch 256, 40 epochs (56,280 updates vs 56,400 summed specialist updates), AdamW lr 0.003 wd 0, cosine to 0, MSE.
* Checkpoints at epochs 5,10,15,25,40; per-op atomic R² on the six E2 val streams and eval streams. Selection by the E2 rule using validation only (best mean val R² across six ops among epochs where all six ≥ 0.98; ties earlier; if none qualify, take best mean val R² and flag it).
* Evaluation: Dense-chain = selected Dense-FT applied as successive atomic steps on the A1 chain sets (identical examples).
* Primary A2 contrast: Specialist-chain minus Dense-chain log10 FVU at depth 2 (held-out pairs) and depth 8, paired across seeds.
  "Specialization beyond capacity": mean ≤ −0.1 and one-sided paired t p < 0.05.
  "Capacity explains the A1 gain": paired 90% t-interval within ±0.1.
  "Dense better": mean ≥ +0.1 and one-sided p < 0.05 in that direction. Otherwise inconclusive. Report whichever applies verbatim, including in any abstract claiming the A1 result.
* Secondary, descriptive: Dense-chain minus Phase1-chain at all depths; per-depth slopes; per-op atomic R².

## Amendment A3 • 2026-12-03 (late-op addition / forgetting; recorded before any A3 code or full-budget results)

Disclosure: designed after the exploratory pilot in scripts/pilots/pilot_plugin.py (3 seeds, reduced budget; results/pilot_plugin), whose numbers motivated this test. A3 is a v1 experiment over the existing six ops (op 5 is the late op); it does not use v2 machinery and does not replace E7/E8.

* Setting: ops 0–4 are learned first; op 5 arrives later. Except in replay arms, no op 0–4 training data is available after the first stage. Validation streams of all six ops count as available for λ selection only (disclosed).
* Shared: seeds 0–4, pinned Phase 1 parents, E2-identical initialization of units 160:400, AdamW lr 0.003 wd 0, cosine to 0 per stage, batch 256, MSE, 40 epochs per stage, data from make_atomic_stream(op, seed, "train", 60000). Units 0:160, stem, norms, readout, reserves frozen bitwise in every arm, audited after the first update and at the end of each stage. No epoch selection: every arm uses the end of its final stage. One MPS job at a time (DECISIONS 8).
* Arms:
  - spec: the E2-selected specialists (existing). Adding op 5 changes no op 0–4 parameter by construction.
  - dense_A (stage 1): units 160:360 trained jointly on ops 0–4 (300,000 examples; shuffle seed×1_000_003+86_000+epoch), active 0:360 for all inputs.
  - Stage 2 from dense_A on op 5 (60,000 examples; shuffle seed×1_000_003+87_000+100×arm_index+epoch), active 0:400 for all inputs unless stated:
    naive_all: train units 160:400. naive_new: train only 360:400.
    replay1 / replay5: train units 160:400 on op 5 data plus a fixed buffer of the first 600 / 3,000 rows of each op 0–4 training stream (3,000 / 15,000 rows total), shuffled together.
    ewc: train units 160:400 with penalty (λ/2)·Σ F_i(θ_i − θ_A,i)², F = diagonal empirical Fisher of the stage-1 MSE loss at dense_A on the first 2,000 rows of each op 0–4 training stream (per-example squared gradients, averaged); λ ∈ {10, 100, 1000, 10000} chosen per seed by best mean validation atomic R² over all six ops (ties: smaller λ).
    gated: train only 360:400; those units are active only for op 5 inputs (op 0–4 inputs use active 0:360).
  - dense_joint: the A2 Dense-FT (existing; full-replay reference).
* Evaluation: per-op atomic R² on the six E2 eval streams; A1 chain sets (all depths) as successive atomic steps.
* Primary A3 contrast: spec minus replay5, chain log10 FVU at depth 2 and depth 8, paired across seeds; verdict labels and thresholds exactly as A2 ("Specialization beyond capacity" renamed "Specialists better", "Capacity explains" renamed "Equivalent", "Dense better" renamed "Replay better", or "Inconclusive").
* Secondary, descriptive: spec minus every other arm on chains and on mean op 0–4 atomic log10 FVU; forgetting = op 0–4 mean atomic log10 FVU after stage 2 minus dense_A; gated vs spec.
* Reporting: every arm, λ choices, update counts, and the pilot disclosure.

## Amendment A4 • 2026-12-03 (difficulty-aware specialist widths; recorded before any A4 code or full results)

Disclosure: designed after the exploratory drift diagnostic and the seed-0 width pilot (results/pilot_drift), which showed the specialist chain deficit comes from ops 4–5 and that wider specialists fix them. The allocation below is the one the pilot tested; it is fixed here and not tuned further.

* Specialists ("spec_alloc"), per seed 0–4: same parent, E1 masks, active set U ∪ G_domain ∪ own private units, anchor, data streams, recipe (train_one: 40 epochs, AdamW 0.003 wd 0, cosine, batch 256), freeze audits, checkpoint epochs and E2 selection rule (validation only) as E2. Only the private widths change, total still 240 units within 160:400: op0 160:180, op1 180:200, op2 200:220, op3 220:240, op4 240:320, op5 320:400. Initialization as Specialist: first half copied from sampled U ∪ G_domain units with 0.1× outgoing weights, second half fresh, generator seed×1_000_003+97×op+13.
* Evaluation: E2-style atomic val/eval R² per op; A1 chain sets as successive atomic steps (specialist_step).
* Primary A4 contrast: spec_alloc minus dense_joint (A2 Dense-FT, same 240 trainable units, more active units) chain log10 FVU at depth 2 and depth 8, paired across seeds; thresholds and labels as A2 ("Specialists better" if mean ≤ −0.1 and one-sided p < 0.05; "Equivalent" if 90% CI within ±0.1; "Dense better" mirror; else "Inconclusive").
* Secondary, descriptive: spec_alloc minus gated (A3) and minus E2 spec at all depths; per-op pooled log10 relative MSE; active units per input (op0–3: 132, op4–5: 192, dense 400).
* If the E2 selection rule finds no eligible epoch for a seed, report it and use the best mean-validation epoch, flagged.

## Amendment A5 • 2026-12-03 (tuning-matched dense control; recorded before any A5 code or results)

Purpose: A4 gave the specialists one data-informed design iteration (capacity moved to the hard ops 4–5); the dense control got none. A5 gives dense the analogous iteration and compares against the better dense model, chosen on validation only.

* dense_reweighted, per seed 0–4: identical to A2 Dense-FT (same init, units 160:400, active 0:400, data, shuffle, 40 epochs, optimizer, schedule, freeze audits) except the MSE is weighted per example by op: weights 0.5 for ops 0–3 and 2.0 for ops 4–5 (proportional to the A4 widths 20/80; mean weight 1). Checkpoints at 5,10,15,25,40; epoch chosen by the A2 rule (validation only).
* dense_best per seed: whichever of dense_joint (A2) and dense_reweighted has the lower arithmetic mean of validation FVU (1 − R²) over the six ops at its selected epoch (validation only; ties → dense_joint).
* Primary A5 contrast: spec_alloc (A4) minus dense_best, A1 chain log10 FVU at depths 2 and 8, paired across seeds; labels and thresholds as A4.
* Secondary, descriptive: spec_alloc minus dense_reweighted at every depth; which dense variant was chosen per seed; per-op pooled log10 relative MSE.

## Amendment A6 • 2026-12-03 (learned-routing baselines in the same substrate; recorded before any A6 code or results)

Purpose: A4/A5 specialists receive the op identity and route to their own units (oracle routing). A6 asks whether learned routing over the same parent, units and budget matches them. bhna/baselines.py models are standalone networks without the Phase 1 parent, so A6 re-implements the §5.8 routing baselines inside the substrate for a like-for-like comparison.

* Shared: per seed 0–4, pinned Phase 1 parent with stem, norms, readout, units 0:160, 400:512 and reserves frozen bitwise (audited after the first update and at every checkpoint); units 160:400 initialized E2-identically (six 40-unit slices as the E2 specialists); data = union of the six E2 training streams (360,000 rows), shuffle seed×1_000_003+88_000+100×arm_index+epoch, batch 256, AdamW lr 0.003 wd 0, cosine to 0, 40 epochs, checkpoints 5,10,15,25,40, epoch chosen by the A2 rule on validation only.
* Arms:
  - moe_top1 (arm_index 0; upcycled from the parent units, as Drop-Upcycling: half copied, half re-initialized): six experts = the six 40-unit slices; router = linear 26→6 on the encoded input (seeded N(0, 0.02²) weights, zero bias), trained jointly with units 160:400. Each input activates units 0:160 plus its top-1 expert's slice, with that slice's activations scaled by the router softmax probability of the chosen expert (Switch-style). Loss = MSE + 0.01 × load-balancing loss (6 · Σ_i f_i · P_i, f_i = fraction of the batch routed to expert i, P_i = mean router probability of expert i). Active units per input: 200.
  - moe_top2 (arm_index 1): as moe_top1 with top-2 experts, slice activations scaled by the softmax renormalized over the two chosen experts. Active units per input: 240.
  - fusion_e2 (arm_index 2; AdapterFusion analogue): the six E2-selected specialists frozen; a trainable fusion layer, linear 26→6 (zero init), gives softmax weights; output = Σ_k w_k(x) · specialist_k(x); every specialist runs on every input.
* Evaluation: E2 atomic val/eval per op; A1 chain sets as successive atomic steps; routing purity = for each op, the fraction of that op's eval inputs sent (top-1) to the op's majority expert, averaged over ops.
* Primary A6 contrast: spec_alloc (A4) minus moe_top1, chain log10 FVU at depths 2 and 8, paired across seeds; thresholds and labels as A4 ("Specialists better" / "Equivalent" / "MoE better" / "Inconclusive").
* Secondary, descriptive: spec_e2 minus moe_top1 (oracle vs learned routing at equal widths and init); spec_alloc minus moe_top2 and minus fusion_e2; routing purity; active units and trainable parameters per arm.

## Amendment A7 • 2026-12-04 (confirmatory replication on fresh seeds 5–9; recorded before any seed 5–9 artifact exists)

Purpose: the A4 allocation (20/20/20/20/80/80) was chosen from a seed-0 pilot and every later comparison reused seeds 0–4. A7 reruns the full pipeline on seeds that have never been trained or inspected. Nothing is tuned: every recipe, rule and threshold is the one already used.

* Pipeline per seed 5–9, in order:
  1. Phase 1 parent: scripts/01_train_general.py with the current configs/bhna_v1.yaml (familiar_offsets [1], the calibrated setting) and --no-calibrate, written to a separate directory (checkpoints/rep_phase1). Phase 1 gates are reported per seed; every seed proceeds regardless. SHA-256 digests are pinned in a committed file immediately after training and before any downstream use.
  2. E1 masks: activation method only (the E1-selected method), same profiles and partition_masks code; a seed 5–9 E1 selection file listing mask paths and digests.
  3. spec_alloc: the A4 recipe and allocation unchanged; E2 selection rule (validation only).
  4. dense_joint: the A2 Dense-FT recipe unchanged.
  5. moe_top1: the A6 recipe unchanged.
* Evaluation: A1 chain sets for seeds 5–9 (the generator formulas already depend on seed) as successive atomic steps.
* Primary A7 contrasts, chain log10 FVU paired across seeds 5–9, at depths 2 and 8: (i) spec_alloc − dense_joint, (ii) spec_alloc − moe_top1; labels and thresholds exactly as A4. "Replicated" only if all four verdicts are "Specialists better"; each is reported verbatim either way.
* Secondary, descriptive: all depths, slopes, Phase 1 gate metrics, E1 retention, routing purity, and pooled 10-seed estimates (seeds 0–9), clearly marked as not confirmatory.

## Amendment A8 • 2026-12-04 (in-context operation inference; recorded before any A8 code or results)

Purpose: every positive result so far gives the model the operation identity. In this task (x, p) are drawn identically for every op, so the op cannot be inferred from the query alone. A8 removes the op label and supplies k = 4 demonstrations (x_i, p_i, y_i) of the same op with independent x_i and p_i, so the op is identifiable only from examples. It tests whether the specialist advantage survives when the op must be inferred.

* Front end (identical for every arm): a DeepSets op inferrer. φ: 12 → 64 → 64 (GELU) applied to each [x_i, p_i, y_i], mean-pooled over the demos, then ρ: 64 → 64 → 6, softmax → q (soft op code). It is seeded per run (seed×1_000_003 + 93_000) and trained from the task loss only; op labels are never used in training.
* Back ends, all frozen bitwise (audited at the end of training), per seed 0–9 using the already-selected checkpoints:
  - spec_ic: the A4 width-allocated specialists (seeds 0–4 results/a4_spec; 5–9 results/rep/a4_spec). Output = Σ_k q_k · specialist_k(encode(x, k, p, NONE, 0)).
  - dense_ic: the A2 Dense-FT (seeds 0–4) / A7 dense (seeds 5–9) model, with q in place of the op one-hot (slots 0–5 of the op1 block, NONE slot 0).
  - moe_ic: the A6 / A7 moe_top1 model, with q in the same place (router input included).
* Training: queries are the union of the six E2 training streams (make_atomic_stream(op, seed, "train", 60000)). Demos per query row come from generator seed×1_000_003 + 91_000 + 101×op (x_i ~ N(0, I), p_i via _sample_params, in row order). Per-epoch shuffle seed×1_000_003 + 94_000 + epoch. Batch 256, AdamW lr 0.003 wd 0, cosine to 0, 10 epochs, MSE on query targets. No epoch selection: the end of training is used. The same recipe is used for every arm.
* Evaluation: A1 chain sets, each step's query paired with 4 fresh demos of that step's op (generator seed×1_000_003 + 92_000 + 1000×depth + step), soft q at evaluation as in training, no teacher forcing; chain log10 FVU. Also op-inference accuracy (argmax q vs true op) on the six E2 eval streams with fresh demos (seed×1_000_003 + 95_000 + 101×op).
* Clarification (before any A8 run, raised by the implementing worker): the chain-demo generator seed seed×1_000_003 + 92_000 + 1000×depth + step collides with the shuffle seeds (depth 2) and eval-demo seeds (depth 3). It is replaced by seed×1_000_003 + 200_000 + 1000×depth + step, which collides with no other generator in the study.
* Primary A8 contrasts, chain log10 FVU paired across seeds 0–9, depths 2 and 8: (i) spec_ic − dense_ic, (ii) spec_ic − moe_ic; thresholds and labels as A4. Each is reported verbatim.
* Secondary, descriptive: the cost of inference per arm (arm_ic − the same back end with the true op one-hot, from A4/A2/A6/A7 results), op-inference accuracy, all depths.

## Amendment A9 • 2026-12-04 (in-context inference with jointly fine-tuned back ends; recorded before any A9 code or results)

Purpose: in A8 the back ends were frozen and trained on exact one-hot op codes, so dense and MoE received the inferred soft code as an unfamiliar input while specialists mixed their outputs. A9 lets every back end adapt jointly with the front end.

* Identical to A8 (front end, initialization seed, data, demos, shuffle, batch 256, 10 epochs, cosine to 0, evaluation incl. collision-free chain-demo seeds, seeds 0–9) except:
  - Back-end trainable coordinates are unfrozen and trained jointly with the inferrer: spec_ft = each A4 specialist's own private units (W1 rows, b1, W2 columns of its slice) in its own substrate; dense_ft = units 160:400; moe_ft = units 160:400 plus the router. Everything else stays frozen bitwise, audited after the first update and at the end (stem, norms, readout, units 0:160 and 400:512, reserves).
  - AdamW with two parameter groups: inferrer lr 0.003, back-end lr 0.001; wd 0; one cosine schedule to 0.
  - Back ends start from the same selected checkpoints as A8; the inferrer starts from its seeded initialization (not from A8's trained inferrer).
* Primary A9 contrasts, chain log10 FVU paired across seeds 0–9, depths 2 and 8: (i) spec_ft − dense_ft, (ii) spec_ft − moe_ft; thresholds and labels as A4.
* Secondary, descriptive: arm_ft − arm_ic (A8) per arm and depth; op-inference accuracy; number of seeds with an op collapse (mean op accuracy < 0.95); arm_ft − the oracle-label result.

## Amendment A10 • 2026-12-04 (plug-in of a genuinely new operation; recorded before any A10 code or results; owner approved the design, unlocking the v2 plug-in aim)

Purpose: add an operation the Phase 1 parent never saw, L2-normalization y = x / max(‖x‖, 1e-6) (op id 7, "l2n"; p is sampled as for other ops and ignored), using only op-7 training data, and measure new-op accuracy, old-op retention and mixed composition. The op label is given (as in A4–A7).

* Encoding for an op-7 step: the canonical 26-dim encoding with the op1 one-hot all zeros (no op), p in its slot, op2 = NONE one-hot, zeros; plus a separate binary flag f = 1 for op 7 (0 otherwise) that only new op-7 parameters can read. Ops 0–5 use their existing encoding with f = 0.
* Per seed 0–9, starting from the existing selected models (spec: A4 width-allocated specialists; dense: A2 Dense-FT for seeds 0–4 and A7 dense for 5–9). Data: op-7 training stream 60,000 rows (generator seed×1_000_003 + 96_000), op-7 validation/eval streams 4,000 rows each (seed×1_000_003 + 97_000 / 98_000); x ~ N(0, I₄), p via _sample_params. Recipe for every trained arm: batch 256, AdamW lr 0.003 wd 0, cosine to 0, 40 epochs, MSE; shuffle seed×1_000_003 + 99_000 + 100×arm_index + epoch; no epoch selection (end of training); bitwise freeze audits after the first update and at the end.
* Arms:
  - spec_plug (arm_index 0): a new specialist for op 7 on units 400:440 (E2-style init: half copied from sampled general units 0:160 with 0.1× outgoing weights, half fresh; generator seed×1_000_003 + 97×7 + 13), active set = all general units 0:160 plus 400:440, trained on op-7 data only. Old specialists are untouched.
  - dense_naive (1): the dense model gains units 400:440 (same init) active for all inputs, plus a new stem column for f (64 weights, zero init); units 160:440 and the f column trained on op-7 data only.
  - dense_replay5 (2): as dense_naive, plus a fixed replay buffer of the first 3,000 rows of each of the six old training streams (18,000 rows, 5%) mixed in.
  - dense_gated (3): units 400:440 active only when f = 1, plus the f column; only those are trained, on op-7 data only. Old-op behaviour is unchanged by construction.
* Evaluation: (a) op-7 atomic eval R²; (b) old-op retention: mean atomic log10 FVU over ops 0–5 on the E2 eval streams and the A1 chain sets (old ops only); (c) mixed chains: per depth d ∈ {2,3,4,6,8}, 2,000 chains over ops {0..5, 7} without immediate repeats, each containing op 7 at least once (generator seed×1_000_003 + 300_000 + d; rejection-sample sequences), no teacher forcing; log10 FVU.
* Primary A10 contrasts, mixed-chain log10 FVU paired across seeds 0–9, depths 2 and 8: (i) spec_plug − dense_replay5, (ii) spec_plug − dense_gated; thresholds and labels as A4 ("Specialists better" / "Equivalent" / comparator better / "Inconclusive").
* Secondary, descriptive: op-7 atomic R² per arm; old-op retention change versus the starting model; spec_plug − dense_naive.

## Amendment A11 • 2026-12-05 (automatic, validation-only width allocation; recorded before any A11 code or results)

Purpose: the A4 widths (20/20/20/20/80/80) were hand-chosen from a one-seed pilot. A11 replaces the hand choice with a fixed rule that uses validation data only, applied independently per seed.

* Width grid W = {10, 20, 40, 60, 80}. For each seed 0–9, op 0–5 and w ∈ W, train one specialist with the E2/A4 recipe (train_one: same parent, E1 masks, active set U ∪ G_domain ∪ private units, init rule, data streams, 40 epochs) with private units 160:160+w. (Each specialist owns its own substrate copy, so slice position does not affect the function.) Its end-of-training validation FVU (1 − val atomic R²) is its score.
* Allocation rule: choose one width per op from W to minimize Σ_op val FVU_op(w_op) subject to Σ_op w_op ≤ 240 (exact search over all 5⁶ combinations; ties → smaller total width, then lexicographically smaller width vector). Rationale, fixed in advance: with ops uniform along a chain, expected chain error grows roughly with the summed per-step error. No eval data, chains or test sets are used in the choice.
* spec_auto per seed = the six already-trained grid specialists at the chosen widths (no retraining). Evaluation: E2 atomic eval R² per op and A1 chain sets (specialist_step), as in A4.
* Primary A11 contrast, chain log10 FVU paired across seeds 0–9, depths 2 and 8: spec_auto − dense_joint (A2 for seeds 0–4, A7 dense for seeds 5–9); thresholds and labels as A4.
* Secondary, descriptive: spec_auto − spec_alloc (A4 hand allocation; A4 for 0–4, A7 for 5–9) at every depth; the chosen allocations per seed; total width used; spec_auto − moe_top1.
