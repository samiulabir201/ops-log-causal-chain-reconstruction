# Architecture

This document walks through the pipeline component by component, from raw log text to the final graded
submission. The canonical implementation lives in [`src/stage2_pipeline.py`](../src/stage2_pipeline.py)
and the inference-only deliverable in [`notebooks/solution.ipynb`](../notebooks/solution.ipynb).

The design principle throughout: **expose only what generalizes.** Every representation decision is filtered
through a single question — *will this signal survive when the test corpus uses a vocabulary the model has
never seen?* (See [`METHODOLOGY.md`](METHODOLOGY.md) for why that question dominates.)

---

## 1 · Unified dialect parser

Log lines arrive in **four distinct dialects** that all encode the same latent fields:

| Dialect | Example shape | `op` | `state` | `ref` | `code` | `span` |
| --- | --- | --- | --- | --- | --- | --- |
| A — key/value | `op=… state=… ref=… code=… span=…` | `op` | `state` | `ref` | `code` | `span` |
| B — colon/space | `svc: op state rc=… link=… span=…` | word 1 | word 2 | `link` | `rc` | `span` |
| C — pipe | `svc\|op/state\|u=…\|m=…\|x=…` | before `/` | after `/` | `u` | `m` | `x` |
| D — JSON | `{"mark":…,"gate":…,"ref":…,"sig":…,"span":…}` | `mark` | `gate` | `ref` | `sig` | `span` |

The parser dispatches on structural cues (leading `{`, presence of `|`, `key=` pairs, colon prefix) and maps
each dialect onto **one canonical schema** `(op, state, ref, code, span)`. The payoff is coverage: a naïve
`key=value` regex parses dialect A only and silently drops the ~22 % of events written in JSON — those events
then contribute nothing to the graph. The unified parser reaches **0 % missing `op`** across all dialects.

This also matters for the scoring function's hidden **dialect-style subgroup** term: a model that only
understands one dialect is guaranteed to collapse on a worst-dialect slice worth 8 % of the final score.

## 2 · Identity-free canonical rendering

Each incident is rendered to a compact text block, one line per event, for the language-model encoders:

```
t0142 ERR  svc=S0 op=latch  st=grain ref=R0 code=C1 span=P0
t0143 WARN svc=S1 op=relay  st=open  ref=R0 code=C2 span=P1
...
```

The critical transform: **services, refs, codes, and spans are replaced by within-incident indices**
(`S0, S1, …`, `R0, R1, …`). This preserves *coreference* — "these two lines mention the same ref" is the
single strongest causal signal (6.7× lift) — while destroying the *global identity* that a model would
otherwise memorize and fail to transfer. Canonical `op`/`state` verbs and severity are kept verbatim,
because those **do** transfer (the test set shares 32/32 operations and 42/42 states with training).

## 3 · Feature tensors

Alongside the rendered text, each incident is turned into dense tensors consumed by the heads and the
relational member:

- **Per-event features** (14 dims): normalized/absolute timestamp, incident size, service/template/timestamp
  multiplicities, first/last-event flags, ref presence and repeat count, positional index, fleet-hint match.
- **Pairwise features** (24 dims) for every candidate `(parent, child)` within the empirically derived time
  window `Δt ∈ [-300, +500] ms` (which covers 99.98 % of true edges): a one-hot bucketing of `Δt`, sign and
  magnitude of `Δt`, same-service / same-template / **same-ref** / same-code / same-op / same-state indicators,
  shared span prefix length, severity levels and their transition, and dialect-match.
- **Masks**: a candidate-edge mask (time-window pruned) and a concurrency-candidate mask (`|Δt| ≤ 400 ms`).

Pairwise candidate pruning by the time window keeps the biaffine scorer's search space small and is a pure
recall-preserving optimization.

## 4 · Three encoder members

All three members produce a **per-event vector**, then hand off to the *same* head module — so the ensemble
combines representations, not architectures-plus-heads.

| Member | Backbone | Training | Role |
| --- | --- | --- | --- |
| **A** | `answerdotai/ModernBERT-large` | full fine-tune (8 epochs, bs 16, lr 3e-5) | long-context bidirectional encoder over the incident |
| **B** | `Qwen/Qwen2.5-Coder-7B` | LoRA (r=16, α=32, dropout 0.05; q/k/v/o-proj; 2 epochs) | code-pretrained model, strong on structured/log text |
| **C** | SymNet — relational transformer | from scratch, in-environment (16 epochs, 3 seeds) | explicit pairwise-feature attention bias; identity-free by design |

For the LM members, the backbone encodes the rendered text and each event's vector is the **mean of its
line's token hidden states** (recovered via tokenizer offset mapping). SymNet embeds canonical
op/state/severity/dialect ids plus the engineered features, and runs four relational-attention layers whose
attention logits are **biased by the pairwise-feature MLP** in both directions — giving the model a direct
channel for "these two events share a ref / are 100 ms apart" without any identity leakage.

## 5 · Shared parsing heads

A single `Heads` module (see `stage2_pipeline.py`) consumes any member's per-event vectors + pairwise
features and emits four signals:

- **Biaffine parent scorer** — `hᵖᵀ · W · hᶜ` bilinear term plus a pairwise-feature MLP, giving a
  parent-probability for every candidate edge.
- **NULL-parent logit** — per event, the probability of having *no* parent (root or noise). Parent selection
  is a softmax over `{candidate parents} ∪ {NULL}`, exactly as in neural dependency parsing.
- **Root / `UNKNOWN` head** — scores each event as the incident's originating cause, with an explicit
  `UNKNOWN` class.
- **Concurrent-pair head** — a symmetric bilinear/MLP scorer over event pairs (logits symmetrized).

The training loss is a weighted sum: focal-style weighted BCE on edges, cross-entropy on the
parent-including-NULL distribution, cross-entropy on the root/UNKNOWN head, and weighted BCE on concurrency —
with **per-incident cohort up-weighting** so hard topology/ambiguity slices pull harder on the gradient
(directly attacking the worst-subgroup objective).

## 6 · Probability-level blend

Members are blended as a weighted average of their four probability tensors:

```
blend weights (ModernBERT, Coder-LoRA, SymNet) = (0.35, 0.20, 0.45)
```

Weights are tuned on out-of-fold predictions against the group-robust proxy objective (below), not raw
accuracy. Because the blend is at the probability level, a member that fails to load (or is skipped by the
inference time budget) simply drops out and the remaining members renormalize.

## 7 · Group-robust decoding

The blended probabilities are decoded once into the structured outputs:

1. **Edges** — greedily accept the highest-probability parent per child (thresholded against the NULL
   logit), rejecting any edge that would close a cycle → a **single-source arborescence**. A secondary pass
   admits a **second parent** above a higher threshold to capture *diamond* topologies (≈ 6.8 % of incidents).
2. **Empty-graph rule** — if the strongest edge is too weak, emit an empty graph and force `UNKNOWN` root
   (5.5 % of incidents genuinely have no edges; earlier iterations never predicted this and lost the whole cohort).
3. **Root** — if the `UNKNOWN` probability exceeds a gate *or* no source exists, output `UNKNOWN`; otherwise
   pick the decoded source maximizing root-score (tie-broken by descendant count).
4. **Concurrent pairs** — among mutually **unreachable** event pairs (no causal path either way) within the
   time window, take those above threshold, **capped at 40 pairs** (train labels are capped at 40; over-long
   JSON cells score zero).
5. **Confidence** — derived from mean parent-probability, mapped into `[0, 1]` for the calibration term.

The decode thresholds are tuned against a **proxy of the exact leaderboard objective**:

```
proxy = 0.70·mean(head_score)
      + 0.12·min over topology cohorts   {empty, diamond, dense, deep, star, huge, tree}
      + 0.10·min over ambiguity cohorts  {ts_flat, ts_heavy, dup_heavy, normal}
      + 0.08·min over dialect cohorts     {A, B, C, D, mix}
```

## 8 · Train-free / infer-lean split

| Phase | Where | What runs |
| --- | --- | --- |
| **Train** | Colab A100 / H100 (no limit) | full fine-tune ModernBERT, LoRA-tune Coder-7B, push artifacts to HF Hub |
| **Infer** | single A10G, 24 GB, < 30 min | download tuned artifacts, train the light SymNet member in-run, blend + decode |

Inference stays inside the budget by loading members sequentially with `torch.cuda.empty_cache()` between
them, keeping the 7B member as a LoRA adapter, and guarding each member behind a wall-clock budget so a slow
load degrades gracefully to a smaller ensemble rather than a timeout.
