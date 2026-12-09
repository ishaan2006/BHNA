<div align="center">

# BHNA

### How much capacity does each operation need?

[Research paper](paper/main.pdf) · [Results](results/) · [Preregistration](campaign/PREREG.md)

<img src="paper/generated/findings_depth.png" width="760" alt="Mean log unexplained variance versus chain depth across five seeds, with sample standard deviations">

<sub>Chain error by depth. Points average seeds 0–4. Error bars show sample standard deviation. Lower is better.</sub>

</div>

I trained neural networks to compose up to eight operations on four-dimensional vectors. With 240 trained units to spend, giving every operation an equal share lost to a dense network. Giving the harder operations more units changed the result. The specialists beat the tuned dense model and the learned-routing mixture of experts while activating **2–3× fewer units per input**.

## Replication on five fresh seeds

I fixed the allocation at 20 units for each of the four easier operations and 80 for each of the two harder ones. On fresh seeds, the specialists won all four preregistered comparisons without retuning. The table reports the paired difference in log₁₀ unexplained variance. Negative values favor the specialists.

| Baseline | Two operations, mean difference [90% CI] | Eight operations, mean difference [90% CI] |
|---|---:|---:|
| Dense network | −0.120 [−0.171, −0.069] | −0.168 [−0.222, −0.114] |
| Top-1 mixture of experts | −0.458 [−0.512, −0.404] | −0.512 [−0.570, −0.454] |

At depth eight, the latter difference corresponds to about **31% of the mixture-of-experts baseline’s unexplained variance** on a geometric-mean basis. The confirmatory comparisons use seeds 5–9. The figure above shows the earlier seeds 0–4. [Replication statistics](paper/generated/findings_replication.tex)

### Capacity allocation in the hand-set model

```mermaid
flowchart LR
    op[Operation at this chain step] --> r[Select specialist]
    r --> a[Four easier operations · 20 units each]
    r --> b[Two harder operations · 80 units each]
    a --> x[Updated vector]
    b --> x
    x --> next[Next chain step]
```

![Phase one model fit by operation](paper/generated/phase1_r2.png)

## Experiments

The task has six atomic operations on vectors in ℝ⁴: rotate, scale, shear, translate, project and reflect. A model applies them step by step along chains of depth 2–8. Accuracy is reported as log₁₀ of the fraction of unexplained variance (lower is better). Every contrast is paired across 5–10 seeds. A difference counts only if it is at most −0.1 with one-sided p < 0.05, or if its 90% interval falls within ±0.1 (equivalence).

| | Finding | Status |
|---|---|---|
| A1 | Chaining atomic steps composes held-out pairs at R² ≈ 0.995, so held-out pair accuracy is no bar | Measured |
| A2 | Equal-width specialists vs. a dense model with the same 240 trained units | **Dense better** (the first gain was capacity) |
| A3 | Late-added operation: specialists vs. 5% replay | Equivalent (depth 2), specialists better (depth 8); gated dense beats both |
| A4/A5 | Specialists with **difficulty-aware widths** (20 units ×4 easy ops, 80 ×2 hard) vs. dense and tuned dense | **Specialists better** (−0.11 / −0.17) |
| A6 | vs. learned-routing mixture-of-experts and fusion | **Specialists better** (≈ −0.47 vs. MoE) |
| A7 | Replication on fresh, never-inspected seeds 5–9, nothing re-tuned | **Replicated** (4/4 verdicts) |
| A8 | No op label; op inferred from 4 demonstrations, frozen back ends | **Specialists better**; op inference reliable only with specialists |
| A9 | Same, back ends fine-tuned jointly | **Specialists better** (−0.16 vs. dense, −0.43 vs. MoE) |
| A10 | Plug in a never-seen operation (L2-normalize) with its data only | Specialists ≈ gated dense; tie replay at depth 2, beat it at depth 8 |
| A11 | Widths chosen automatically from validation error (no hand choice) | **Specialists better** (−0.14 / −0.21 vs. dense); matches or slightly beats the hand allocation |

The experiment covers six synthetic operations, a fixed budget of 240 units and one device type (Apple MPS). A11 tests the allocation rule itself: choosing widths from validation error matched or slightly improved on the hand allocation.

## Reproducing

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt   # Python 3.12
make PY=.venv/bin/python test            # unit tests
make PY=.venv/bin/python verify          # recompute every preregistered verdict from per-seed results (no training)
make PY=.venv/bin/python PDFLATEX=pdflatex paper  # regenerate paper tables/figure and build paper/main.pdf (needs pdflatex)
make PY=.venv/bin/python manifest-check  # verify local checkpoints against campaign/CHECKPOINT_MANIFEST.json
```

The `Makefile` also has a commented "full rerun" section listing, in order, the commands that regenerate every result from scratch:

1. Phase 1 parents (seeds 0–4 and 5–9)
2. E1 masks
3. E2 specialists
4. A1–A11 drivers

One MPS job runs at a time through the admission queue in `campaign/queue`. Every training driver is resumable and refuses to overwrite a published checkpoint. Checkpoints (~1.2 GB) are not in git, and their SHA-256 digests are pinned in `campaign/CHECKPOINT_MANIFEST.json`.

## Layout

| Path | Contents |
|---|---|
| `bhna/` | Library: substrate, data, specialists, training loops, chain evaluation, baselines, in-context and plug-in models |
| `scripts/` | One driver per stage (`01_` Phase 1 … `07_` A11), plus `verify_release.py` and `checkpoint_manifest.py` |
| `scripts/pilots/` | Exploratory, non-preregistered analyses (disclosed in the amendments they motivated) |
| `results/` | Per-seed and summary JSON for every stage |
| `campaign/PREREG.md` | Preregistration and amendments A1–A11, each dated and recorded before its data |
| `campaign/DECISIONS.md` | Decision log, including closing the original E3–E6/E9 plan (decision 10) |
| `campaign/MANIFEST.md` | Run history, with every result as it was published |
| `paper/` | Manuscript, generated tables (`generate_findings.py`) and the PDF |
| `tests/` | Unit tests (`make test`), plus end-to-end tests in `tests/e2e` |

## Process notes

- **Workflow.** Implementation was split across worker agents in isolated git worktrees. The coordinator reviewed each change, required an end-to-end smoke test on real artifacts, and ran every production job.
- **Preregistration.** Each amendment was committed before its code or data existed. Pre-run clarifications, such as a seed-collision fix in A8, are recorded inline.
- **Disclosed pilots.** Two pilots shaped later designs: the late-op pilot (A3) and the drift/width pilot (A4). Both are disclosed in their amendments.
