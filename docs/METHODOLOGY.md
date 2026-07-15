# Methodology — the research story

This document is the part a reviewer usually cares about most: *how the design was arrived at*, what the data
actually said, the mistake that cross-validation hid, and how the pipeline was corrected. The engineering is
in [`ARCHITECTURE.md`](ARCHITECTURE.md); this is the reasoning.

The work followed a deliberate two-stage protocol: **prove the hypothesis cheaply first, then invest in
fine-tuning.** The hypothesis was that a *custom hybrid architecture built around open-source models* beats
handing the task to a frontier LLM directly. Stage 1 proves it with no fine-tuning; Stage 2 pushes for the
best score.

---

## 1 · What the data said

Before any modeling, the training corpus (2,160 incidents, ~11 events each) was analyzed to find *learnable,
transferable* signal. The findings shaped every later decision:

- **The causal graph is nearly a tree.** In-degree ≤ 2 for essentially all events, and 96 % of non-root
  events have exactly one parent. Known-root incidents have exactly one source, which *is* the root. About
  47 % of events are isolated noise. → motivates a **dependency-parser** formulation with a NULL parent,
  decoded to a single-source arborescence, rather than free-form edge classification.
- **Time is a feature, not a rule.** 99.98 % of true edges fall in `Δt ∈ [-300, +500] ms` (good for candidate
  pruning), but **11.6 % of edges are time-reversed** — a child is logged *before* its parent. Any
  timestamp-sorting heuristic therefore has a hard ceiling.
- **Concurrency has a crisp definition.** Concurrent pairs are exactly the pairs that are mutually
  unreachable in the true DAG **and** within `|Δt| ≤ 400 ms` — and about 26 % of unreachable in-window pairs
  are concurrent. This makes concurrency a clean pairwise-classification-plus-reachability-filter problem.
- **`UNKNOWN` roots are real and not rule-derivable.** 27.7 % of incidents have an `UNKNOWN` root, and some of
  those still present a single graph source — so `UNKNOWN` needs a *learned* classifier, not a "no source ⇒
  unknown" rule.
- **Four dialects, one schema** — including a JSON dialect (~22 % of events) that a single-dialect regex
  parses to nothing. → the unified parser.

## 2 · Why a hybrid, and not just a prompt

An engineered-feature LightGBM baseline reached only ≈ 0.35 mean row-score — well short of the 0.4145
frontier-LLM baseline. The lift clearly required a **context model** that reasons over the whole incident,
not per-pair hand features. That justified the neural dependency-parsing architecture with learned event
representations. Stage 1 proved the hypothesis (beat the baseline) **without any fine-tuning**, using frozen
encoders + light heads trained in-run.

## 3 · The mistake cross-validation hid — and the fix

This is the pivotal finding of the project.

Stage-1 models scored a **cross-validated mean row-score of 0.58–0.62**, but only **~0.49 on the held-out
leaderboard**. A 0.13 gap that large is not noise — it is a *distribution* problem. Investigation revealed
the cause:

> **Lexical identity does not transfer; grammar does.** The test set shares 32/32 operations and 42/42 states
> with training, but only **25 of 218 services and 1 of 591 templates**. Any feature or embedding keyed on
> service/template/token identity works beautifully in cross-validation — because the folds share a vocabulary
> pool — and then **dies on the test set**, which is lexically disjoint.

A striking corollary: a large frozen text encoder (a 27B embedding model) scored *worse* out-of-fold (0.58)
than a tiny `MiniLM` (0.62), because the big model spends its capacity encoding exactly the surface identity
that fails to transfer. Bigger was actively harmful here.

**The fix — identity-free by construction:**

- render everything the models see through the **canonical schema**, with services/refs/codes replaced by
  **within-incident indices** (coreference kept, identity removed);
- rely on canonical op/state verbs (which transfer 100 %) and on **within-incident relational** signals
  (shared ref → 6.7× edge lift, op-transition tables, severity transitions, time deltas);
- discard signals that only looked good because of vocabulary overlap.

This single reframing is what turned a misleading CV number into a robust held-out score, and it is the main
transferable lesson of the project: **validate on a split that mirrors the real generalization axis, and be
suspicious of any metric that improves by memorizing identity.**

## 4 · Robustness, not just mean accuracy

28 % of the final score is the mean over the *worst* hidden subgroup along three axes (topology shape,
ambiguity regime, dialect style). Two moves target this directly:

1. **Cohort-upweighted training + a group-robust tuning objective.** Decode thresholds and blend weights are
   optimized against a proxy that mirrors the leaderboard's worst-subgroup weighting, not raw mean accuracy.
2. **Explicit handling of rare structures** the earlier models ignored: an **empty-graph rule** (5.5 % of
   incidents), **second-parent decoding** for diamond topologies (6.8 %), and dialect-rerendering augmentation
   so training incidents appear in all four dialects (the test set's dialect mix differs sharply from train's).

An important negative result kept the project honest: a v2 iteration with *higher* cross-validation actually
scored *lower* on the leaderboard (0.466 vs 0.499), because it leaned harder on grammar in a way that hurt the
worst cohorts. **Observable cohorts are not the hidden splits** — so ensembling for recall and curating the
most reliable per-head source (e.g. taking root predictions from the model with the best held-out root
accuracy) proved more durable than chasing a single proxy number.

## 5 · Stage 2 — fine-tuning

Once the hypothesis was proven, the architecture was scaled to full fine-tuning:

- **ModernBERT-large**, fully fine-tuned as a long-context bidirectional encoder;
- **Qwen2.5-Coder-7B**, LoRA-adapted (code-pretrained models handle structured/log text well);
- the **relational transformer** retained as a from-scratch member that trains inside the inference run;
- all three feeding the shared biaffine heads, blended at the probability level, decoded under the
  group-robust objective.

Training happens on Colab (A100/H100) with no hardware limit; only the resulting artifacts must load and run
within the 24 GB / 30-minute inference budget. This "**train free, infer lean**" split is what makes a 7B
member feasible at submission time — it ships as a LoRA adapter, and members load sequentially with cache
clearing between them.

See [`RESULTS.md`](RESULTS.md) for the score progression and per-decision ablations.
