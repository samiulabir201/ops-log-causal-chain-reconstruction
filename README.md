# Ops-Log Causal-Chain Reconstruction

> Learning to read raw distributed-systems telemetry the way an on-call SRE does — reconstructing
> *which event caused which*, *what the root cause was*, and *what merely happened at the same time* —
> as a structured graph-prediction problem.

<p align="center">
  <img alt="Task" src="https://img.shields.io/badge/task-structured%20causal%20reconstruction-1f6feb">
  <img alt="Domain" src="https://img.shields.io/badge/domain-AIOps%20%2F%20log%20reasoning-8957e5">
  <img alt="Models" src="https://img.shields.io/badge/models-ModernBERT%20%2B%20Qwen2.5--Coder%20%2B%20relational%20transformer-0a7">
  <img alt="Result" src="https://img.shields.io/badge/vs%20frontier--LLM%20baseline-%2B27%25-2da44e">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

---

## TL;DR

Given a raw incident — a stream of interleaved log lines from many services, plus a structured event
list — the system predicts a **directed causal edge list**, a **root-cause event (or `UNKNOWN`)**, and a
set of **concurrent event pairs**, together with a **calibrated confidence**.

The solution is a **hybrid ensemble** that treats causal-chain reconstruction as *dependency parsing over
events*: two fine-tuned language-model encoders and a from-scratch relational transformer feed a shared
**biaffine parsing head**, whose probabilities are blended and decoded into a cycle-free causal graph
under a group-robust objective.

| Approach | Leaderboard score |
| --- | --- |
| Frontier-LLM baseline (task handed directly to a Claude/GPT-class model) | **0.4145** |
| This work — Stage 1 (no fine-tuning, trains in-environment) | **0.499 → 0.523** |
| This work — Stage 2 (fine-tuned ensemble, LoRA + full-FT) | **0.526** |

**≈ +27 % over the frontier-LLM baseline.** The central research finding — that *lexical identity does
not transfer but grammar does* — is documented in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) and was the
difference between a misleading 0.62 cross-validation estimate and a real held-out score.

---

## The problem

When a distributed service degrades, an on-call engineer reads logs from many services and reconstructs
what actually happened. This project turns that incident-review workflow into a supervised structured-NLP
benchmark over synthetic-but-realistic server telemetry.

Each **incident** contains ~11 observed events. Every event has a coarse timestamp, an (anonymized)
service code, a template id, a raw log line, and a severity. From this the model must output, per incident:

1. **`causal_edges`** — a directed graph of `[parent_event, child_event]` pairs (the causal cascade).
2. **`root_cause_id`** — the single originating event, or `UNKNOWN`.
3. **`concurrent_pairs`** — unordered pairs of events that genuinely co-occurred (no causal path between them).
4. **`confidence`** — a scalar in `[0, 1]`, scored for calibration.

Three properties make this hard and interesting:

- **Timestamps lie.** Asynchronous logging means sorting by time is *not* enough — 11.6 % of true causal
  edges are time-reversed. Temporal order is a feature, never a rule.
- **Surface vocabulary is randomized per corpus.** Service names and template ids in the test set are
  almost entirely unseen in training (**1 of 591 templates shared**). Any model that keys on token
  identity memorizes the training corpus and collapses on the test set.
- **Four log dialects, one latent schema.** Events are rendered in four different syntaxes (three
  key-value styles and a JSON style). A naïve regex parses only one of them and silently drops ~22 % of events.

### How it is scored

```
head_score  = 0.52·edge_F1 + 0.22·root_match + 0.16·concurrent_F1 + 0.08·topological_order_F1
row_score   = head_score + 0.02·calibration
Final       = 0.70·mean(row_score)
            + 0.12·(worst mean over hidden topology shapes)
            + 0.10·(worst mean over hidden ambiguity regimes)
            + 0.08·(worst mean over hidden dialect styles)
```

The **28 % weight on worst-subgroup performance** is what drives most of the design: it is not enough to be
good on average, the model must not fall apart on any hidden slice. This directly motivated the
identity-free features and group-robust decoding described below.

---

## Architecture at a glance

```mermaid
flowchart TD
    A["Raw incident<br/>(interleaved multi-service logs + event JSON)"] --> B

    subgraph P["1 · Unified parsing & normalization"]
        B["Dialect-agnostic parser<br/>4 syntaxes → 1 canonical schema<br/>(op, state, ref, code, span, severity)"]
        B --> C["Identity-free rendering<br/>services/refs/codes → within-incident indices<br/>(cross-line coreference kept, memorizable identity removed)"]
    end

    C --> D & E & F

    subgraph M["2 · Three encoder members"]
        D["ModernBERT-large<br/>full fine-tune"]
        E["Qwen2.5-Coder-7B<br/>LoRA adapter"]
        F["Relational transformer (SymNet)<br/>from scratch, trains in-environment"]
    end

    D & E & F --> G

    subgraph H["3 · Shared parsing heads"]
        G["Biaffine parent scorer (+ NULL parent)<br/>root/UNKNOWN head · concurrent-pair head"]
    end

    G --> I["Probability-level blend<br/>weights tuned on group-robust objective"]
    I --> J["Group-robust decoder<br/>single-source arborescence · 2nd-parent for diamonds<br/>empty-graph rule · UNKNOWN gate · concurrency cap"]
    J --> K["submission.csv<br/>edges · root · concurrent pairs · calibrated confidence"]
```

**Why this shape?**

- **Dependency-parsing view.** The causal graph is nearly a tree (96 % of events have exactly one parent),
  so a **biaffine parent scorer with a NULL parent** — borrowed from neural dependency parsing — is a
  natural, well-calibrated fit, decoded into a single-source arborescence.
- **Ensemble of complementary inductive biases.** A masked-LM encoder (ModernBERT), a code-pretrained
  decoder (Qwen2.5-Coder, well suited to log/structured text), and a lightweight relational transformer
  with explicit pairwise features hedge each other's failure modes and are blended at the probability level.
- **Identity-free by construction.** Because token identity does not transfer, only *canonical grammar*
  (operation/state verbs, which transfer 100 %) and *within-incident relational structure* (coreference,
  time deltas, severity transitions) are exposed to the models.
- **Group-robust decoding.** Decode thresholds and blend weights are tuned against the leaderboard's exact
  worst-subgroup objective, not raw accuracy — with explicit rules for empty graphs, diamond (two-parent)
  topologies, and the `UNKNOWN`-root gate.

Full details: **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

---

## Repository layout

```
ops-log-causal-chain-reconstruction/
├── README.md                     ← you are here
├── docs/
│   ├── ARCHITECTURE.md           ← component-by-component design + tensor shapes
│   ├── METHODOLOGY.md            ← the research story: analysis, the OOF↔LB gap, iterations
│   └── RESULTS.md                ← scores, ablations, and what each design choice bought
├── notebooks/
│   ├── solution.ipynb            ← canonical inference deliverable (self-contained, A10G/24 GB, <30 min)
│   ├── colab_stage1.ipynb        ← Stage-1 pipeline (no fine-tuning; trains light heads in-run)
│   └── colab_stage2.ipynb        ← Stage-2 training (full-FT + LoRA on Colab A100/H100)
├── src/
│   ├── stage1_pipeline.py        ← Stage-1 source of truth (notebooks are generated from these)
│   └── stage2_pipeline.py        ← Stage-2 source of truth (parser, models, heads, decode, metric)
└── data/
    └── README.md                 ← data schema + why the corpus itself is not distributed
```

---

## Running it

The data itself is **not** included in this repository — it is a private benchmark corpus (see
[`data/README.md`](data/README.md)). With the data placed under `./dataset/public/`, the pipeline runs as:

```bash
# Inference (reproduces the graded submission).
# Loads the fine-tuned encoders, trains the light relational member in-run, decodes, and writes
# ./working/submission.csv. Designed for a single 24 GB GPU in under 30 minutes.
jupyter nbconvert --to notebook --execute notebooks/solution.ipynb

# End-to-end logic self-check with no model downloads (stub encoders, shape/decode assertions):
STAGE2_MODE=dryrun python src/stage2_pipeline.py

# Full fine-tuning (Colab A100/H100) — produces the HF artifacts the inference notebook consumes:
STAGE2_MODE=train python src/stage2_pipeline.py
```

The notebooks and source share **one identical inference code path**, so what is validated offline is
exactly what is submitted.

### Engineering constraints (deliberate)

The project is split into an *unconstrained training* phase and a *tightly-budgeted inference* phase:

| Phase | Environment | Constraint |
| --- | --- | --- |
| Train | Colab A100 / H100 | none — full fine-tuning, augmentation, sweeps |
| Infer | single NVIDIA A10G, 24 GB VRAM / 64 GB RAM | **< 30 minutes**, relative paths only, no package installs |

Cost is pushed to train time (merge/quantize adapters, precompute); inference stays lean — the 7B
Coder member is a LoRA adapter, members load sequentially with cache clearing between them, and a wall-clock
budget gracefully skips a member rather than overrunning.

---

## Tech stack

`PyTorch` · `Hugging Face Transformers` + `PEFT` (LoRA) · `ModernBERT-large` · `Qwen2.5-Coder-7B` ·
`LightGBM` · `scikit-learn` · `NumPy` / `pandas`. Custom components: a dialect-agnostic log parser, a
biaffine causal-dependency parser with NULL-parent decoding, and a group-robust arborescence decoder.

---

## License

Code released under the [MIT License](LICENSE). The benchmark dataset is **not** included and is not
covered by this license.
