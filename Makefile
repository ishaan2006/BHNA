# BHNA release tooling. Run from the repository root.
#
#   make test           unit tests (tests/e2e excluded)
#   make verify         offline audit of committed results (no training, no checkpoint loading)
#   make manifest       write campaign/CHECKPOINT_MANIFEST.json from checkpoints/ (read-only on the store)
#   make manifest-check re-hash checkpoints/ against the manifest; nonzero exit on any difference
#   make tables         regenerate paper findings tables and figure
#   make paper          tables, then pdflatex twice in paper/
#   make release-check  test + manifest-check + verify + paper
#
# Nothing here trains a model or rewrites a result. The full rerun is documented
# (commented, not executed) at the end of this file.

PY ?= /Users/ishaandixit/interesting_project/.venv/bin/python
PDFLATEX ?= /Library/TeX/texbin/pdflatex
RUN = PYTHONPATH=$(CURDIR)

.PHONY: test verify manifest manifest-check tables paper release-check

test:
	$(RUN) $(PY) -m pytest tests --ignore=tests/e2e -q

verify:
	$(RUN) $(PY) scripts/verify_release.py

manifest:
	$(RUN) $(PY) scripts/checkpoint_manifest.py

manifest-check:
	$(RUN) $(PY) scripts/checkpoint_manifest.py --check

tables:
	$(RUN) $(PY) paper/generate_findings.py --results-dir results --output-dir paper/generated

paper: tables
	cd paper && $(PDFLATEX) -interaction=nonstopmode main.tex
	cd paper && $(PDFLATEX) -interaction=nonstopmode main.tex

release-check: test manifest-check verify paper

# ---------------------------------------------------------------------------
# Full rerun from scratch (documentation only; no target executes these lines).
#
# Flags are transcribed from each script's argparse; run `$(PY) <script> --help`
# to confirm before a long job. Each stage reads the outputs of the stages above it.
# Device: E2 and later were trained on MPS (--device mps); analysis drivers run on CPU.
# Checkpoints go to checkpoints/ (gitignored); results/ is committed.
#
# 0. Data generator oracle and verification (optional sanity check):
#    $(PY) scripts/00_oracle_and_verify.py --config configs/bhna_v1.yaml --seeds 0 1 2 3 4
#
# 1. Phase 1 parents, seeds 0-4 (calibrated default):
#    $(PY) scripts/01_train_general.py --config configs/bhna_v1.yaml --checkpoint-dir checkpoints --results-dir results --seeds 0 1 2 3 4
#
# 2. E1 masks, seeds 0-4 (activation, whitened, random):
#    $(PY) scripts/02_extract_masks.py --checkpoint-dir checkpoints --results-dir results/e1 --seeds 0 1 2 3 4 --methods activation whitened random
#    $(PY) scripts/02_select_extraction.py --results-dir results/e1
#    Then populate results/e1_final (selection.json and raw rows) as recorded in campaign/specs/E1-RECORDS.md, and publish:
#    $(PY) scripts/02_publish_e1.py --results-dir results/e1_final   # writes results/e1_unified
#
# 3. E2 specialists (allocation e2), seeds 0-4 x ops 0-5, then validation-only selection:
#    $(PY) scripts/03_train_specialists.py --all --seeds 0 1 2 3 4 --allocation e2 --e1-selection results/e1_final/selection.json --checkpoint-dir checkpoints/phase3 --results-dir results/e2 --parent-dir checkpoints --device mps
#    $(PY) scripts/03_select_specialists.py --results-dir results/e2 --seeds 0 1 2 3 4
#
# 4. A1 chain comparators, seeds 0-4:
#    $(PY) scripts/03b_eval_chains.py --seeds 0 1 2 3 4 --out results/a1_chain
#
# 5. A2 capacity-matched dense control, seeds 0-4:
#    $(PY) scripts/03c_dense_control.py --seeds 0 1 2 3 4 --checkpoint-dir checkpoints/a2_dense --out results/a2_dense
#
# 6. A3 late-operation addition, seeds 0-4:
#    $(PY) scripts/03d_late_op.py --seeds 0 1 2 3 4 --checkpoint-dir checkpoints/a3_late_op --out results/a3_late_op
#
# 7. A4 difficulty-aware widths (allocation a4), specialists then evaluation:
#    $(PY) scripts/03_train_specialists.py --all --seeds 0 1 2 3 4 --allocation a4 --e1-selection results/e1_final/selection.json --checkpoint-dir checkpoints/phase3_a4 --results-dir results/a4_spec --parent-dir checkpoints --device mps
#    $(PY) scripts/03_select_specialists.py --results-dir results/a4_spec --seeds 0 1 2 3 4
#    $(PY) scripts/03e_eval_a4.py --seeds 0 1 2 3 4 --a4-selection results/a4_spec/selection.json --out results/a4_eval
#
# 8. A5 tuning-matched dense control (op weights a5), then evaluation:
#    $(PY) scripts/03c_dense_control.py --seeds 0 1 2 3 4 --op-weights a5 --checkpoint-dir checkpoints/a5_dense --out results/a5_dense
#    $(PY) scripts/03f_eval_a5.py --seeds 0 1 2 3 4 --out results/a5_eval
#
# 9. A6 learned-routing baselines, seeds 0-4:
#    $(PY) scripts/03g_routing_baselines.py --seeds 0 1 2 3 4 --checkpoint-dir checkpoints/a6_routing --out results/a6_routing
#
# 10. A7 confirmatory replication on fresh seeds 5-9 (nothing re-tuned):
#    Phase 1 parents without calibration:
#    $(PY) scripts/01_train_general.py --config configs/bhna_v1.yaml --checkpoint-dir checkpoints/rep_phase1 --results-dir results/rep/phase1 --seeds 5 6 7 8 9 --no-calibrate --device mps
#    E1 activation masks for seeds 5-9:
#    $(PY) scripts/02_extract_masks.py --checkpoint-dir checkpoints/rep_phase1 --results-dir results/rep/e1 --seeds 5 6 7 8 9 --methods activation --write-selection results/rep/e1/selection.json --selected-method activation
#    (pin the new Phase 1 digests in campaign/phase1_pins.json before this step)
#    Specialists (a4 recipe) and their evaluation:
#    $(PY) scripts/03_train_specialists.py --all --seeds 5 6 7 8 9 --allocation a4 --e1-selection results/rep/e1/selection.json --checkpoint-dir checkpoints/rep_a4 --results-dir results/rep/a4_spec --parent-dir checkpoints/rep_phase1 --device mps
#    $(PY) scripts/03_select_specialists.py --results-dir results/rep/a4_spec --seeds 5 6 7 8 9
#    $(PY) scripts/03e_eval_a4.py --seeds 5 6 7 8 9 --a4-selection results/rep/a4_spec/selection.json --e1-selection results/rep/e1/selection.json --parent-dir checkpoints/rep_phase1 --out results/rep/a4_eval --no-comparators
#    Dense-FT control (A2 recipe) and MoE top-1 (A6 recipe):
#    $(PY) scripts/03c_dense_control.py --seeds 5 6 7 8 9 --no-a1 --e1-selection results/rep/e1/selection.json --parent-dir checkpoints/rep_phase1 --checkpoint-dir checkpoints/rep_a2_dense --out results/rep/a2_dense
#    $(PY) scripts/03g_routing_baselines.py --seeds 5 6 7 8 9 --arms moe_top1 --e1-selection results/rep/e1/selection.json --parent-dir checkpoints/rep_phase1 --checkpoint-dir checkpoints/rep_a6 --out results/rep/a6_routing --no-comparators
#    Replication summary (pooled 0-9 is descriptive only):
#    $(PY) scripts/04_replication.py --seeds 5 6 7 8 9 --out results/rep/summary.json
#
# 11. A8 in-context operation inference (frozen back ends), seeds 0-9:
#    $(PY) scripts/05_incontext.py --seeds 0 1 2 3 4 5 6 7 8 9 --checkpoint-dir checkpoints/a8_incontext --out results/a8_incontext
#
# 12. A9 in-context inference with jointly fine-tuned back ends, seeds 0-9:
#    $(PY) scripts/05_incontext.py --finetune --seeds 0 1 2 3 4 5 6 7 8 9 --checkpoint-dir checkpoints/a9_finetune --out results/a9_finetune
#
# 13. A10 plug-in of new operation 7, seeds 0-9:
#    $(PY) scripts/06_plugin.py --seeds 0 1 2 3 4 5 6 7 8 9 --checkpoint-dir checkpoints/a10_plugin --out results/a10_plugin
#
# 14. A11 automatic width allocation (300-cell grid, then validation-only selection), seeds 0-9:
#    $(PY) scripts/07_auto_alloc.py --seeds 0 1 2 3 4 5 6 7 8 9 --device mps --checkpoint-dir checkpoints/a11_auto --out results/a11_auto
#
# 15. Paper tables, paper, and manifest of the regenerated store:
#    make tables paper
#    make manifest
#    make release-check
