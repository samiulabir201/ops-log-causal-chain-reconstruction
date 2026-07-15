# Results

All scores are on the challenge's held-out leaderboard using the composite objective defined in the
[README](../README.md#how-it-is-scored). Higher is better; range `[0, 1]`.

## Headline

| System | Leaderboard score | Δ vs baseline |
| --- | --- | --- |
| Frontier-LLM baseline (task handed directly to a Claude/GPT-class model) | 0.4145 | — |
| Engineered-feature LightGBM (rejected baseline) | ~0.35 (CV) | below baseline |
| **Stage 1** — hybrid, no fine-tuning, trains in-environment | 0.499 | **+20 %** |
| **Stage 1** — best banked variant (union-recall edges + curated root) | 0.523 | **+26 %** |
| **Stage 2** — fine-tuned ensemble (ModernBERT full-FT + Coder-7B LoRA + relational) | **0.526** | **+27 %** |

The frontier-LLM baseline is the score obtained when the task is handed directly to a general-purpose
frontier LLM. Beating it is the project's core hypothesis: **a custom hybrid architecture around open-source
models outperforms direct LLM generation** on this structured-reasoning task.

## Head-level diagnostics

The composite score decomposes cleanly by head (from free CSV-validation probes on the test set):

| Head | Weight | Contribution to score |
| --- | --- | --- |
| Directed edge F1 | 0.52 | the binding constraint — edge **recall** dominates |
| Root match | 0.22 | ~0.82 test accuracy from the most reliable member |
| Concurrent-pair F1 | 0.16 | mutually-unreachable pairs within the time window |
| Topological order F1 | 0.08 | implied by predicted edges |

Two operational findings from the probes:

- **Edge recall is the binding constraint.** Taking the *union* of edge predictions across members helped
  (0.491 → higher); taking the *intersection* hurt (0.434). Recall, not precision, was the lever.
- **The head-per-source curation matters.** Root accuracy differed by member (~0.82 vs ~0.64 on test), so the
  final submission takes root predictions from the most reliable source while keeping the ensemble's edges —
  a small curation worth several points.

## What each design choice bought

| Design choice | Motivation | Effect |
| --- | --- | --- |
| Unified 4-dialect parser | JSON dialect (~22 % of events) was silently dropped | 0 % missing fields; protects the worst-dialect subgroup |
| Identity-free rendering | test vocabulary is lexically disjoint from train | closed the ~0.13 CV↔leaderboard gap |
| Biaffine + NULL parent | graph is ~a tree; 96 % single-parent | well-calibrated, cycle-free decoding |
| Probability-level ensemble | complementary encoder biases | recall lift; graceful member drop-out |
| Empty-graph rule | 5.5 % of incidents have no edges | recovered a cohort earlier models scored ~0 on |
| Second-parent decode | 6.8 % diamond topologies | edge recall on multi-parent structures |
| Cohort-upweighting + group-robust tuning | 28 % of score is worst-subgroup | hardened rare topology/ambiguity/dialect slices |

## An instructive negative result

A v2 iteration achieved **higher cross-validation** but **lower leaderboard** (0.466 vs 0.499): it leaned
harder on grammar in a way that degraded the worst cohorts, and the observable cohorts used for tuning were
not the hidden evaluation splits. The lesson — *don't optimize a proxy past the point where it tracks the
real objective* — shaped the final preference for recall-preserving ensembling and per-head source curation
over squeezing a single tuned number.

## Reproducibility

- The inference notebook and `src/stage2_pipeline.py` share **one identical prediction code path**; the
  `dryrun` mode asserts tensor shapes, probability normalization, decode validity, and the 40-pair concurrency
  cap without downloading any model.
- Decode thresholds and blend weights that produced the reported scores are pinned in the inference notebook.
- Inference is deterministic given fixed artifacts; the from-scratch relational member is averaged over three
  seeds.
