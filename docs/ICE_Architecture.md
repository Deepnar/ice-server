# Architecture of ICE

**Infinite Context Engine — a systems description**

> A technical reference for the ICE codebase, derived from the source tree.
> **Where this document and the code disagree, the code is authoritative.**
> Features that are experimental, gated off, or not yet wired into the live path are
> flagged inline.

`Last updated: 22 December 2026` · `Scope: v3, frozen as evaluated in the paper` · [Roadmap](ROADMAP.md) · [Provenance](PROVENANCE.md)

> **⚑ Z3 freeze (2026-11-05) — what FINAL runs.** Measured in Z3's retests (RETESTS R2–R4, R7, R10) and
> decided by the maintainer: **reads show a turn's original words** (`turn_summaries_in_reads=False`;
> summaries are still written and searched); **a "no memory" decision is reconsidered by the reranker**
> (`memory_source_rescue_mode="reranker"`, bar 0); 256 reranker candidates. **Switched off, code kept**
> (deleted only after FINAL; off means no job queued or run, nothing written, nothing in a prompt): the
> conversation fold (`conversation_notes_enabled`), batch summaries and their leg (`batch_summaries_enabled`),
> procedural memory — extractor and leg (`procedural_memory_enabled`); session summaries since 2026-10-27.
> The sections below describe these parts as built; where one says it runs, read it as "runs when switched
> on". The record is FEATURE_INVENTORY's "Z3 FREEZE" section. R7 (B 69% vs plain search 57%, C 52% vs 27%).

---

## Contents

| # | Section | Covers |
|--:|---|---|
| 1 | [System Overview](#1-system-overview) | request lifecycle, component map |
| 2 | [Classification Engine](#2-classification-engine) | the 27-logit head, schema v2, the retrieval decision |
| 3 | [Memory Architecture](#3-memory-architecture) | episodic, codex, procedural, documents, slots, clusters, decay |
| 4 | [Codex — verified facts](#4-codex--verified-facts-codex_v4-v3-system) | fact sentences, validity and replacement, entities, the facts leg |
| 5 | [Procedural Memory](#5-procedural-memory) | pattern extraction, trigger gating, promotion |
| 6 | [Hybrid Retrieval Orchestrator](#6-hybrid-retrieval-orchestrator) | the legs, RRF fusion, budgeting, scoping, time-scoped retrieval, leg-failure reporting |
| 7 | [Prompt Assembly](#7-prompt-assembly) | stable-prefix ordering, rendering, budget enforcement |
| 8 | [Background Maintenance Runtime](#8-background-maintenance-runtime) | in-process scheduler, extractors, decay, the maintenance agent |
| 9 | [Model Registry & MoE Routing](#9-model-registry-and-mixture-of-experts-routing) | registry, expert selection, session stickiness |
| 10 | [Operational Infrastructure](#10-operational-infrastructure) | API surface, database, configuration, observability |
| 11 | [Service Layer & ICE-as-MCP](#11-service-layer--ice-as-mcp-e0e7) | HTTP-free services, the MCP server |
| 12 | [Coding ICE](#12-coding-ice-e-coding-core-2026-07-18) | project state, code graph, reconcile-on-commit |
| 13 | [Ingestion Engine](#13-ingestion-engine-f10f14-conversation-import-2026-07-20) | conversation import and replay |
| 14 | [Documents](#14-documents-c12a-2026-07-28) | document store and chunk-level retrieval |
| 15 | [Rules that came later](#15-rules-that-came-later-and-still-hold) | later changes still in force, one line each |

---

*This section describes the system as implemented in the source tree at the time of writing. Where the legacy design documents (`architecture.md`, `architecture_v2.md`) conflict with the code, the code is treated as authoritative. Features that are experimental, gated off, or not yet wired into the live path are flagged inline.*


## **1. System Overview**

ICE (Infinite Context Engine) is an **OpenAI-compatible memory middleware** that sits between a conversational client and a pool of locally-served large language models (Ollama / SGLang). It is not a model itself: every request addressed to the synthetic model name "ice-proxy" is intercepted by a FastAPI proxy that classifies the turn, retrieves relevant context from four long-lived memory stores, assembles a KV-cache-friendly prompt, routes the request to a per-turn specialist model, streams the response back over Server-Sent Events (SSE), and then dispatches a fan-out of background workers that extract, decay, cluster, and crystallise the new turn into long-term memory. The net effect is that any downstream model — regardless of its native context window — operates against an effectively unbounded, personalised context that is selectively rebuilt on every turn.

ICE therefore occupies the layer conventionally called *memory and retrieval orchestration* in a conversational-AI stack: above the model-serving substrate (Ollama, SGLang, Hugging Face text-generation inference) and below the client. It exposes the standard /v1/chat/completions endpoint, so existing OpenAI-compatible clients require no modification beyond pointing at the proxy and (optionally) sending an X-ICE-Conversation-ID header.

### **1.1 Request lifecycle**

Each turn traverses a **pre-flight** (synchronous, in the request path) and a **post-flight** (asynchronous, after the stream closes) phase.

**Pre-flight.** (0) After conversation/scope resolution and *before* any classification, a message that begins with `/` and a word is handed to the command list (C11, §11.4) — a handled command streams its confirmation as a normal SSE completion and the rest of the lifecycle (classification, retrieval, the model, storage, post-flight) never runs. (i) The user message is classified by a single PyTorch head over the frozen embedder — 27 all-sigmoid logits across three heads (11 topic, 12 intent, 4 independent context-reliance signals), from which the legacy single `context_reliance` string is derived. The rule-based pre-classifier (DI3) that used to run first was deleted by D8 (§2.2). (ii) A single classifier-trusting decision (B2, §2.4) combines the reliance probability with a memory-pressure prior and soft bumps in log-odds space to decide whether long-term retrieval fires — it *prefers* memory but no longer *forces* it. (iii) A *Hybrid Retrieval Orchestrator* runs its retrieval legs (BM25, vector, Codex graph, procedural, batch summaries, cold storage, timeline — the RAG leg was deleted by C12), fuses them with weighted Reciprocal Rank Fusion (RRF), and post-processes the fused list with keyword/recency/length bonuses, session diversification, deduplication, and a dynamic token budget. (iv) A *Prompt Assembler* concatenates the retrieved fragments with persistent memory slots, recent turns, and the live user message under a stable prefix that maximises KV-cache reuse. (v) A *Mixture-of-Experts* (MoE) router selects the best locally-served model for the assembled prompt, with per-conversation stickiness.

**Post-flight.** (i) A *Post-Flight Evaluator* runs density/document detection and summary generation, writing auxiliary episodic fields. (ii) Every non-private turn reaches the facts stage (CODEX_V4: the claim pass's verified sentences become codex facts) and procedural extraction, each independently idempotent. A facts failure does not prevent procedural progress; failures remain propagated to bounded runtime retry and never become completion markers. (iii) The in-process maintenance runtime (§8) keeps the stores maintained over time — Decay, Clustering, Reflection, Batch Summariser and the Memory Maintenance Agent (which replaced the Sentinel Monitor in D1/D2) on ledger-driven cadences, plus the consent-gated Fine-Tune proposal.

### **1.2 High-level component map**

The system decomposes into the following components, each described in the corresponding section below:

```
                    ┌──────────────────────────────────────────────┐
 Client ──HTTP/SSE─▶│               FastAPI Proxy                  │
                    │  /v1/chat/completions   /memory-slots        │
                    │  /user-control          /model-registry      │
                    └───┬──────────────────────────────┬───────────┘
        pre-flight (sync)                               post-flight (async)
                        │                               │
         ┌──────────────▼──────────────┐  ┌─────────────▼──────────────────┐
         │  Classification Engine      │  │  Maintenance Runtime (C7)      │
         │  (27-logit head, schema v2) │  │  in-process asyncio + ledger   │
         └──────────────┬──────────────┘  │                                │
                        │                 │  post_flight · fact_extractor  │
         ┌──────────────▼──────────────┐  │  procedural_extractor · decay  │
         │  Hybrid Retrieval           │  │  codex_decay · procedural_decay│
         │  Orchestrator (7 legs, RRF) │  │  reflection · clustering       │
         └──────────────┬──────────────┘  │  batch_summarizer · decision   │
                        │                 │  maintenance_agent · fine_tune │
         ┌──────────────▼──────────────┐  └─────────────┬──────────────────┘
         │  Prompt Assembler           │                │
         └──────────────┬──────────────┘                │
                        │                               │
         ┌──────────────▼──────────────┐  ┌─────────────▼──────────────────┐
         │  MoE Router (registry)      │  │  PostgreSQL + pgvector         │
         └──────────────┬──────────────┘  │                                │
                        │                 │  episodic_memory · documents   │
         ┌──────────────▼──────────────┐  │  codex_entities · codex_edges  │
         │  Ollama / SGLang model pool │  │  procedural_memory · clusters  │
         └─────────────────────────────┘  │  memory_slots · batch_summaries│
                                          │  review_queue · cold_storage   │
                                          │  idempotency_keys              │
                                          └────────────────────────────────┘
```


### **1.3 How it was measured**

The development-era measuring instrument is described in the
[dated notes](outdated/ICE_Architecture_dated_notes_2026-12-22.md); the paper's test is LSREP, now in a repository of its own, and every result is in
[`ALL_RESULTS.md`](../experiments/final/results/ALL_RESULTS.md).


## **2. Classification Engine**

The classification engine produces, for each user turn, a set of **topic tags**, a set of **intent tags**, and — since B1 (2026-07-25) — **four independent context-reliance signals** from which the legacy single context-reliance string is *derived*. These outputs drive every downstream decision — which retrieval legs are weighted, how the token budget is split, whether the wide-net fallback fires, and which model the MoE router selects. The engine is a **single** small PyTorch head over a frozen embedding, resolving every turn with sub-millisecond CPU inference. It was a two-stage cascade until D8 (2026-07-27) deleted the rule-based pre-classifier (DI3): measured against the promoted v2 head on the 9,441 held-out rows it would have intercepted, DI3 lost every slice on every metric, so keeping it meant two disagreeing classifiers where the worse one won by running first (§2.2).

**The head layout is data, not code.** data/labeled/label_schema.json declares each head's labels, activation and decision rule; src/classifier/schema.py loads it and every consumer asks it for widths and offsets. Before B1 the layout lived as magic numbers scattered across classifier.py, orchestrator.py and fine_tune.py (outputs[:, 11:22], probs[22:], torch.zeros(n, 25)), so adding one label meant hunting slices and hoping none were missed. A grep-gate (`[:11]|11:22|22:]|== 25`) keeps src/ and scripts/ clean of them.

### **2.1 The PyTorch classifier (schema v2)**

The model is a small trunk with one head per label group (classifier/model.py), ~663k parameters:

```
Linear(1024→512) → GELU → Dropout(0.2) → Linear(512→256) → GELU → Dropout(0.2)
  ├── Linear(256→11)   topic
  ├── Linear(256→12)   intent
  └── Linear(256→ 4)   context_reliance
```

The input is the **native 1024-dim embedding** from the process-shared embedder (src/memory/embedder.py::get_embedder()). C17 (2026-07-19) staged the classifier on the **slice384 MRL prefix** so the frozen v1 checkpoint kept working; B1 retrains at native width and retires that staging for this consumer (the micro-NER remains on slice384 until A9).

`forward()` returns the heads concatenated in schema order (27 logits), so every consumer slices with `schema.slice(head)`; `forward_heads()` returns them separately for per-head losses. All three heads are **sigmoid**; each head's loss is BCE-with-logits with per-label positive weights (neg/pos, **capped at 3**).

**The pos-weight cap is a calibration knob, and run 1 set it wrong.** At 20 (the original value) a ~1%-prevalence label saturates the cap, so the loss pays 20× more for a miss than a false alarm and every head learns to answer yes: run 1 produced recall 0.87–0.97 with precision 0.04–0.81 on all 28 labels. A 3/5/10/20 sweep over identical splits (2026-07-27) showed the cap matters far less than the *threshold* — at per-label fitted thresholds all four land within 0.585–0.602 mean macro-F1 — but the low caps put the optimum back in a sane band (0.55–0.65) instead of 0.85–0.95, which is the same finding read twice. The shipped model uses **cap 5**; the module default is 3.

- **topic** — 11 labels, unchanged: Software_&_Tech, STEM_&_Academics, Business_&_Finance, Creative_&_Media, Admin_&_Productivity, Lifestyle_&_Health, Social_&_Relationships, World_&_Current_Events, Meta_AI, Null_Noise, General_Reference_&_Trivia. A label is selected when prob > the checkpoint's **tag_threshold**, with argmax fallback.

**The decision threshold travels inside the checkpoint.** A threshold is a property of trained weights, not of an installation: v1 was calibrated at 0.3 and the v2 head's own sweep puts its optimum at **0.65** (fitted on val, reported on test). One global setting cannot serve both, and both remain in play — v2 is live, and v1 is still loadable for the gate and for rollback. `sweep_threshold.py --write` therefore stamps `tag_threshold` into the checkpoint and `classifier._tags_above` reads it, falling back to `settings.classifier_threshold` for checkpoints predating the stamp. Promoting a model promotes its calibration with it — no .env edit to remember, and no way for the two to drift apart. This is not cosmetic: on the shipped model, scoring at the inherited 0.3 gives mean macro-F1 0.526 against **0.610** at the fitted threshold, so the wrong number costs more than every architecture change in B1 combined. Per-label thresholds were measured too and rejected — they score identically (0.610 vs 0.609), and the head where they would earn their complexity, context_reliance, does not go through `_tags_above` at all (its consumers read the raw scalars and apply their own thresholds by design).
- **intent** — 12 labels: the original eleven (Factual_Retrieval, Troubleshooting, Generation, Ideation, Analysis_&_Summarization, Strategic_Planning, Decision_Making, Emotional_Processing, Utility_Formatting, Casual_Banter, Open_Exploration) plus **Code_Change** (the codebase should differ afterwards), appended **last** so v1 indices survive — which is what makes the D5 gate's shared-subset comparison possible. **Codebase_Query was appended alongside it and then dropped before the shipped run** (see below).
- **context_reliance** — 4 **independent** sigmoids: **Needs_Memory**, **Temporal_Recall**, **Needs_Live_Info**, **High_Complexity**. Any combination is legal. Only the first two reach a live decision: `p_ltm` (= p_mem) and `p_temporal` feed B2 (§2.4). **`p_complex` has no consumer at all** — it is computed, carried on the result, stored, and read by nothing; F11/B3 are its only prospective readers and neither exists. It is retained deliberately (user, 2026-07-27) so the signal keeps being recorded, **not** because it is trusted: measured against hand-authored probes the head behaves as a *verbosity* detector rather than a difficulty one (0.98 on "walk me through how a request flows…", 0.79 on the trivial "add a retry with exponential backoff", 0.20 on a genuinely hard two-domain prompt), and its inter-labeler agreement is the worst of the four at F1 0.42. Treat it as unvalidated.

**Why Codebase_Query was dropped (2026-07-27).** It cleared §4's *count* floor (219 training positives, above the <150 drop rule) but failed the *learnability* bar: test F1 0.10 at fitted thresholds, precision 0.16, recall 0.08 — the head effectively never fired, and lowering the pos-weight cap did not rescue it. The cause is supervision, not architecture. The two labelers tagged 452 and 221 rows and **overlapped on 33** (agreement F1 0.10); the trained head scored 0.10, i.e. exactly its supervision's ceiling. The corpus could not contain the class: it is website-chat data where the assistant had no repository access, so "where is X in my project" was a pointless thing to ask. The label lives on in the data (rows keep their annotations; `dataset.py` ignores tags absent from the schema), so re-adding the schema entry and retraining restores it with **no relabeling** — but that is only worth doing once ICE-as-MCP (E7) produces real navigation traffic. Roadmap **E12** owns the decision.

**Why the context head changed shape.** v1 decoded this block with softmax over {Zero_Shot, Long_Term_Memory, Real_Time_Search}, forcing every prompt to be exactly one. "What's the current price of the GPU I told you I was saving for" is both — it needs live data *and* memory — and the single-label head had to discard one. Real_Time_Search being orthogonal to memory is the original B1 observation; Temporal_Recall and High_Complexity join as signals the 3-way could never express.

**Zero_Shot is no longer a label.** It is the derived state "all reliance signals low".

The output is wrapped in a ClassificationResult dataclass (topic_tags, intent_tags, context_reliance, raw_probs (schema-wide: 27 under schema v2, 25 under a schema v1 checkpoint), max_confidence, prompt, plus the B2 scalars p_ltm / p_rts / ctx_confidence, B1's p_temporal / p_complex, and head_confidences). The retired DI3 reference_signal is not a current field.

**Both checkpoint generations load.** A checkpoint records its own schema_version, template_version, input_dim and label names; `load_checkpoint` dispatches on them, returning the v2 network or LegacyICEClassifierV1. This is not politeness — D5's non-regression gate has to *run* the old model to compare against it, and it is what makes a **rollback a file swap rather than a code change**. Since B1's promotion (2026-07-27) `settings.classifier_model_path` is `models/classifier/ice_classifier_v4_schema2.pt`; the displaced v1 model keeps its own name, `ice_classifier_v3_qwen_ft3.pt`, and is the rollback artifact. The live path was renamed in the same session — it had been the v3_qwen_ft3 filename holding a v2 model, which is harmless to code that reads `schema_version` and misleading to a human.

**The derivation layer (D6)** lives in schema.py as pure label logic (`finalize_context_scalars`), not on the classifier class, so it is testable without a loaded model:

```
zero  = 1 − max(p_mem, p_live)
context_reliance = argmax{Zero_Shot: zero, Long_Term_Memory: p_mem, Real_Time_Search: p_live}
p_ltm = p_mem ;  ctx_confidence = top1 − top2 of that derived three-way
```

Every pre-B1 consumer keeps reading `context_reliance` / `p_ltm` / `ctx_confidence` and never learns the head changed shape underneath it. B2's scalar seam was designed for exactly this swap (§2.4) and needed no change.

### **2.2 DI3 — Dynamic Intent Inferencer (DELETED, D8, 2026-07-27)**

For most of ICE's life a rule-based pre-classifier ran *before* the MLP and could answer without it. It computed five density signals from the raw prompt (code / sentiment / meta / noise / reference) and returned the first of five thresholded rules that fired. **D8 deleted it in full** — `di3.py`, `di3_signals.py`, `di3_config.py`, `di3_logger.py`, the seven `DI3_*` settings, `settings.ltm_bump_reference` and `ClassificationResult.reference_signal`.

The rule was promote → measure → delete: on the rows each path *actually intercepted* (first-match order, 9,441 held-out rows), the v2 head had to tie or win. It won every slice on every metric — code (675 rows) topic F1 .878 → .928 and intent .191 → .515; sentiment (92) .238 → .791 / .246 → .622; meta (149) .248 → .790 / .156 → .594 — and the retrieval decision improved on all three. Two paths deserve their own note. The **noise** rule fired on **zero** rows: it requires a pure-punctuation string of ≤3 distinct characters, so it never matched the keyboard-mash strings it explicitly listed (`asdf` scores 0.5, `zzzzzzzz` 0.5, against a 0.8 threshold) — the anticipated "keep a small noise guard" fallback had no population to justify it. The **reference** rule, which alone deferred to the MLP for tags and contributed only an anaphora flag, made B2's decision measurably *worse*: accuracy .852 → .777, buying six extra correct retrievals for sixty-five spurious ones. That knob had never actually been measured — `tune_b2.py` swept it but never set the flag it depended on, so it was one of that sweep's inert knobs.

Two findings outlived the deletion. `conversation_length` was passed by **no caller**, so three of the five rules' `Long_Term_Memory` branches were unreachable and the documented two-tier reference threshold never used its second tier — a documented behaviour that had never once executed. And DI3 reached into Track T: T2's joint gate consumed `reference_signal` as one of four arms, where it was admitting 49 false time-windows on long pasted documents whose *length* had accumulated enough instances of "the" to cross a density threshold (§2.6).

The measurement is preserved in `scripts/classifier/pipeline/eval_di3.py`, which carries a **frozen copy** of DI3's signal functions and thresholds so the finding stays re-runnable after the code it judged is gone — the same discipline `templates.py` applies to v1's prompt strings.

### **2.3 Context-aware classification**

When a conversation_id is supplied, the MLP path queries the **last three `episodic_memory` turns** for that conversation (_get_context_turns, n=3, max_total_words=500). Current v3 applies shared `choose_representation` eligibility first: only current independently supported, coverage-qualified summaries can supply the summary-preferred prefix. Unsupported/stale/unknown summaries retain raw text under the existing 150-word raw prefix cap. The classifier does not run NLI or generate a new summary; source-read failure warns by error class before standalone classification. The context is prepended to the prompt as natural-language text under a fixed template ("Conversation context (summarized):\\n\{context\}\\n\\n… User prompt: \{prompt\}") before embedding — there is no separate context vector or pooling. The same embedder is used with or without context.

**B1 (2026-07-25) made the templates shared and versioned.** They live in src/classifier/templates.py and are imported by *both* the inference path and the training pipeline. Before this, inference rendered the template inline while the trainer embedded bare prompt text — the model was trained on one distribution and served another, which was the single biggest known defect in the v1 classifier. Now the mismatch is impossible by construction: if training stops calling `templates.render`, nothing silently drifts because there is only one renderer. The `truncate_context` budget helper is shared the same way, so an offline context prefix can't be longer than the live one.

Templates are versioned alongside the schema — the v1 strings are frozen verbatim (D5's gate must render the *old* model's input the way that model actually saw it, or the comparison is rigged against the baseline), and v2 names the real v2 categories. A checkpoint records its `template_version`, so a loaded model always knows how its input must be rendered.

### **2.4 The memory-retrieval decision (B2)**

> **⚑ v3 2026-10-15 (audit A11):** the memory-pressure term's logit is clamped to ±`ltm_length_logit_cap` (3.0) before its 0.8 weight. Unbounded, it reached ~+20 log-odds on long histories and base_retrieve was True on 518/519 development prompts, leaving the source-need LLM gate as the only real decision. Cap 3 keeps all 67 reviewed memory questions retrieving (bumps ignored).

**Reworked 2026-07 (roadmap B2).** The old design forced Long_Term_Memory from four scattered places — `_apply_hard_overrides` (Creative ⇒ LTM; Software+referential ⇒ LTM), DI3's reference rule, an api/main.py bias (`turn_count>10 or max_confidence<0.95 ⇒ LTM`), and an orchestrator safety override (`Zero_Shot+conversation_id ⇒ LTM`). Together they made retrieval fire for almost every turn regardless of the classifier — "safe, not smart." All four are removed. In their place, `api/memory_decision.py::decide_memory_retrieval` makes **one** decision, in log-odds space, that *prefers* memory but never *forces* it:

```
logit(P_need_mem) = logit(P_ltm) + ltm_prior_bias
                    + ltm_length_weight · logit(P_len)      # memory pressure
                    + Σ bumps (creative / referential / low-confidence / temporal / coding)
retrieve  ⇔  P_need_mem > ltm_decision_threshold
```

- **`P_ltm`** in current v3 is the schema-v2 `Needs_Memory` sigmoid, with `ctx_confidence` the top1−top2 margin of the derived Zero_Shot/memory/live states. The legacy schema-v1 loader uses softmax mass. Both pass through shared `finalize_context_scalars`; DI3 is retired, and label-only fallback is defensive rather than a live classification path.
- **`P_len` (memory pressure)** is a *one-sided* logistic in how much conversation history sits **beyond the sliding window** (the recent-turn token budget, §6.3) — neutral while the window still covers the conversation, rising only as unseen history accumulates. This is the "sliding window + total turns + total context" signal: no `turn_count>10` cliff.
- **Bumps** in current v3 are Creative topic, referential-word presence, low-confidence, temporal and attached-project nudges; DI3 anaphora was removed. **T2 adds `ltm_bump_timescope` (+3.0)** when a non-current TimeScope was detected (passed as a kwarg, not a ClassificationResult field — an explicit "what did I think in 2025" is definitionally a memory query, but it stays a log-odds term with breakdown telemetry, never an early-return override).
- **B1 D7 — the detector and the `Temporal_Recall` label are equivalent evidence for that bump: OR, never AND, never counted twice.** Either a fired detector or `p_temporal ≥ settings.temporal_label_threshold` (**0.85** since 2026-07-27, raised from 0.6) adds `ltm_bump_timescope` exactly once. The raise is measured, not cosmetic: the v2 `Temporal_Recall` head does not fire as an independent time signal but as a **shadow of `Needs_Memory`**, with which it co-occurs in 79% of its training positives — mean p_temporal 0.87 across hand-authored memory-needing prompts carrying no temporal content at all. Because the two evidences are OR'd, a low threshold makes the deterministic parser redundant and drags the decision toward always-retrieve, which is the failure B2 exists to prevent. They catch different things: the classifier catches "what was I leaning towards back then" (no parseable date, detector silent), the detector catches "in March 2026" on a prompt the head reads as ordinary. Note what the label explicitly does *not* do: **only the deterministic detector ever sets a time window.** A sigmoid inventing "two years ago" would be a hallucinated filter, so the label gates and boosts while the parser resolves.
- **⚠ E12 (2026-07-27) measured that temporal arm and it is inert.** Over 9,441 held-out rows the label fires without the detector on 175 and is right about them (85% genuinely need memory, against the detector's own 52%) — but those rows carry mean `p_ltm` **0.931**, so 172 of 175 already retrieve, and disabling the arm moves **one decision in 9,441**. The cause is structural rather than a threshold: measured on gold labels, **78.1%** of `Temporal_Recall` rows are also `Needs_Memory`, because a question about the past needs memory by definition. **A signal that is a subset of another cannot improve that signal's own decision**, so no value of `temporal_label_threshold` rescues this and Z1-prep should not sweep it expecting movement. The label is not wasted — only **20.3%** of memory queries are time-shaped, so it is the only "is this about the past" signal ICE has — but its earned consumers are both in Track T and both unwired: tightening §2.6's joint gate (precision 84% → 93%) and flattening the ranker's recency preference for the 250-of-557 time questions carrying no parseable date. Roadmap **T5**, scheduled post-Z1.
- **All weights are settings** (`ltm_decision_threshold`, `ltm_prior_bias`, `ltm_length_weight`, `ltm_pressure_midpoint_tokens`, `ltm_pressure_scale_tokens`, `ltm_bump_*`). This is deliberate: B2 sits on top of the *current* classifier, which roadmap B1 will retrain — so `P_ltm` is consumed as a scalar (surviving a softmax-3 → multi-label-sigmoid change) and the decision is re-tuned, not rewritten. The full `breakdown` dict is logged (`memory_decision` event) and is a candidate for the F5 SSE attribution layer.

When the final decision is to retrieve, the shared preparation called by main.py sets `context_reliance = "Long_Term_Memory"` so downstream gates/storage/telemetry still key off the label. **Persistent memory is not gated by this decision:** memory slots and bookmarks are user-level standing context, so they (and prompt assembly generally) run on *every* turn — only the retrieval `fragments` are conditional. This matters because B2 genuinely skips retrieval on confident standalone turns, where the old design (which forced retrieval on nearly every turn) had incidentally always injected slots too.

**v3 source refinement, 2026-09-27:** `memory_preparation.py` now owns final
chat preparation, shared with answer/replay instruments through
`production_parity.prepare`. The B2 score remains the baseline probability;
**v3 question-breadth repair, 2026-10-09.** The question-only framer previously
turned an unspecified workplace into a city; filling then refused a true
employer before NLI ran. Existing E4B instructions now preserve answer-category
breadth, while explicitly requested subtypes and every qualifier remain required.
Four workplace style variants support the employer; explicit-city, wrong-year,
hypothetical, undated-past and unknown-import-clock controls retain source guards.
A real44-turn shared preparation rescues one proven original outside the40-turn
recent window. The prior13-case development guard panel stays11/13 with zero
false admissions and the same two unresolved misses. No extra stage/model or
NLI threshold change; broader entity/style/context-material and answer utility
remain unqualified. A dated present-status statement is not a clean negative
for then-current status; it cannot establish a separate job start date.

**Positive skip removed 2026-10-29 (Z2 F1, fix-pass):** a positive B2 decision is no
longer put to the source judge — the current-message proof checked the message against
itself and, at Z2 scale, cancelled needed memory on 18 of B's 174 questions and 16% of real
replay turns while correctly skipping none ([FINDINGS](../experiments/z2/results/FINDINGS.md)).
The text below on current-source proof for positives is historical.
`memory_source_gate_enabled` and `memory_source_rescue_enabled` together enable bounded
negative rescue. The user
selected the best measured complete E4B version on2026-09-27, ending candidate
search rather than returning to the older baseline. A fitted baseline retains standing
slots, bookmarks, source notes and constraints. Existing positives use only the
complete current request as original evidence. `source_proof.py` freezes two
question-derived factual forms (typed attribute and direct assertion), then
fills one common source value with an unchanged attributed citation. Both forms
must pass the unchanged source verifier against BOTH full original and original leading context through citation
end; missing/unknown retains B2. The old binary quote-only path is superseded,
not a second suppression rule. No probability or stored fact is changed.
Negative rescue first uses the four-choice full-fitted-context source judge,
then provisionally searches through the existing scoped, budgeted, reranked
path. Final admission calls factual proof only on complete original episodic
turns surviving eviction; graph prose, summaries and excerpts cannot prove
themselves. Eligible sources share one request-local immutable question frame,
bound to its exact request, so another source cannot change its interpretation.
One proof admits only its original: reassemble with that source alone, recheck
fit/eviction, then expose it. No global/private-request cache. Failure restores the original prompt and classification. This is a
partial candidate scope, not verified cross-leg rescue or a solved intent head.
Earlier quote-only checks falsely suppressed7/22 and admitted2/22 unrelated
controls. Paired question-first proof passed13 reused DEVELOPMENT controls with
detached sources, then the actual combined current request passed10/13: NLI
imported unsupported date/body-part conditions from the question; one valid
supplied fact got malformed frames. The selected cited-leading-context repair
preserves attribution; bare answer spans lose necessary speaker context. The complete source plus cited-leading-context development replay remains
11/13. Actual final preparation starter22/24 still has two style flips
(historical command5/6, supplied port5/6). This is development decision quality,
not heldout answer accuracy or whole-style invariance. Both switches now defaultON;
the earlier quote-only version remains superseded. Unknown/malformed/overlength calls warn with their reason and retain
B2. Native local `gemma4:e4b` owns32768 context; intent calls use256 output tokens
with thinking OFF, question-frame/source-fill calls use2048 with thinking ON.
Complete caps remain8192 estimated tokens and16384 UTF-8 bytes (instructions
plus payload), leaving template/tokenizer headroom; no source cut. Source NLI
retains its512 complete-pair bound and.95 threshold; request-time proof forces
this existing float32 verifier ontoCPU, while background consumers retain their
configured device. Native proof calls unload E4B with keep_alive=0. The generative/NLI cost
belongs in qualification; fewer foreground tokens alone is no latency gain.
Chat candidate reads defer episodic retention and cold restoration until final
admission. Direct search callers keep their prior behaviour, and reading never
adds graph corroboration. The Laya source-need prototypes remain unpromoted;
the complete G28 sweep and final answer-per-token comparisons remain open.

**Reranker rescue (R10, 2026-11-01; the default since the Z3 freeze).** The rescue above judges the *visible* prompt
first; in a new conversation that is only the question, and on Z2's complete LongMemEval oracle run
B2 refused 146 of 456 questions, the rescue admitted memory on 16, and **130 were read with no memory**
although plain search held the evidence on every one checked (FINDINGS F4) — a decision made from the
question's wording. `memory_source_rescue_mode="reranker"` reconsiders a negative by what memory holds:
it retrieves through the normal path and admits that retrieval, exactly as a positive's, when the best
raw reranker score of any scored representation (`orchestrator._rerank` → `last_rerank_top`; log-odds
of "relevant", 0 = even odds) reaches `memory_source_rescue_min_score` (default 0.0). No judge, no proof,
no model call beyond the reranker the retrieval already runs. Below the bar or with nothing retrieved the
prompt keeps no memory (INFO); an unscored retrieval cannot meet a bar and warns. The best score is kept
admitted or not (`PreparedMemory.rescue_score`, the read gate record), so one read with the bar off
replays every bar (`experiments/z2/r10_report.py`). Positives are untouched. Rewording the question
(the deleted HyDE path — see the note in `orchestrator.py` where `_hyde_rewrite` was) is not part of
it: search already finds the evidence, and a generated rewrite would invent private specifics.

### **2.5 Training pipeline (v2, B1 — `scripts/classifier/pipeline/`)**

Eight standalone stages, each resumable by row id, writing into data/labeled/v2/. Each rewrites its v1 predecessor, now frozen under scripts/classifier/legacy/ for provenance.

**Stage 1 — extract.** Three sources, deduplicated by normalised content hash: (i) the public datasets (LMSYS / WildChat / ShareGPT), pulled **larger and bucket-weighted** — a cheap keyword bucketer caps how much of the pull any one theme may occupy, because an unweighted pull is dominated by coding help and roleplay while thin topics stay thin; (ii) the user's own exports in data/simulation/, parsed through **F10's ingestion adapters** (src/ingestion/formats.py) rather than a bespoke parser; (iii) the v1 25k corpus — its **text is reused, its labels are discarded**. Unlike v1, which took only each conversation's first user turn, any turn *k* can be emitted with its prior turns attached.

**Stage 2 — stitch_icedev.** ICE was designed across a series of separate DeepSeek chats (ICE-1, ICE-2, …), a new one each time the previous hit its context limit. They are one continuous project conversation that a UI boundary cut into pieces, and a decision made in ICE-2 is referenced in ICE-5 — exactly the beyond-the-window case ICE exists to serve. This stage stitches them chronologically into one conversation (3,473 turns, 2026-06-04 → 07-03) and writes it in the dialogue shape F10 can re-import. It is a **shared asset with FINAL**, where it serves as a real long-project memory test.

**Stage 3 — synth.** Casual-voice prompt generation for **measured** gaps: the stage reads actual per-label counts and generates only for labels under the floor. Rows carry `meta.target_label` as a generation *hint* and are then labeled like every other row — v1 stamped the intended label onto the row, which is self-certification, and it matters most for exactly the labels synth exists to seed.

**Stage 4 — label.** **Two labelers from different model families**, run sequentially (24 GB holds one at a time), each labeling from scratch, blind to each other and to the v1 labels. Independence is the whole quality signal: two variants of one family agreeing measures a model against itself. Agreement is kept; disagreement goes to a **third-family tiebreak**; a genuine three-way split goes to the **human review queue**, which concentrates the user's limited review time on exactly the rows where competent models disagree. Context reliance requires an *exact* set match to count as agreement (four binary signals, and they are what this retrain exists to fix); topic and intent require a non-empty intersection, since two competent labelers routinely pick 2-of-3 the same and demanding equality there would bury the user in reviews that don't change the model. The v1 rubric — source-aware evidence thresholds, six immunity traps, signals A–F, reasoning-before-labels — is reused nearly verbatim, but its decision *tree* is gone: v1 stopped at the first hit ("if real-time signals → Real_Time_Search. STOP."), while v2 asks four independent questions and answers all four. Label definitions are rendered **from label_schema.json**, so a label cannot mean one thing to the labeler and another to the trained head. **Temporal_Recall gets free weak supervision**: T2's deterministic detector (src/retrieval/timescope.py) runs over the corpus and every hit is a positive — the only label starting from zero positives that can be seeded without fabrication. Output is JSON-schema constrained at the server, which replaces v1's `instructor` retry-on-invalid-JSON loop.

**Stage 4b — reconciliation, and what reaches a human.** Agreement is decided per head, and the three heads are not equal. Context reliance demands an exact match on the three memory signals; `High_Complexity` is excluded (`SOFT_CTX_LABELS`) and settled by majority with a 1-1 split resolving to absent, because it is the weakest-agreeing label (83–84%) and its errors are **asymmetric in exactly one deployment**: local-only and cloud-only ignore the signal entirely, while in mixed local+cloud a false positive spends the user's credits and a false negative costs one turn's answer quality. Topic and intent are fuzzy multi-label sets, so a three-way split there **resolves by union rather than by a person** — measured, 4,657 of 5,201 queued rows were fuzzy-head-only disputes, i.e. 14 hours of reading to adjudicate tags that nudge leg weights, while the 544 context disputes decide whether memory is consulted at all. Union imports some false positives; that is the cheap direction. Net result over the real corpus: **98.8% settled, and the human queue is 544 rows, all context reliance**.

**Stage 4c — the two synthetic piles, which must not be conflated.** *Pile A* (`synth.py`) is bulk model-generated filler for measured gaps and earns its labels through the normal two-labeler path, because generation drifts (ask for `Codebase_Query`, receive a `Code_Change`). *Pile B* (`authored.py`) is hand-written **for** a specific label combination, ships its label WITH the prompt, and never reaches the labelers — sending it to them would let two local models overrule an authored ground truth, and for the labels Pile B exists to fix the labelers are precisely what gets them wrong.

Pile B exists because of **capability censoring**: a label gated on a capability the data-collection environment lacked stays rare no matter how much data is gathered, and scaling the corpus cannot fix it. The corpus is website chats, so: `Codebase_Query` had 65 rows (no repo access — "where is X in my project" was a pointless question); **`Needs_Memory` across conversations had ZERO of 6,806** (referring to another conversation is futile when the assistant cannot see it, so nobody phrases it that way — and that is the single case ICE exists to serve); `Memory + Live_Info` ~137 (no web search); `Meta_AI` about ICE's own memory none (no system worth interrogating). In the real run Pile A was never needed — Pile B closed the only remaining gap and `measure_gaps` returned empty.

**Stage 5 — build.** Joins labels to text (human decisions override models), down-samples *standalone* rows until context-prefixed rows reach **≥40%** (never the reverse — context rows are the scarce ones), synthesises **hard-negative context pairs**, reports per-label floors, and splits **grouped by conversation** so two turns of one conversation cannot straddle train and test.

The hard-negative pairs are the payoff of the context-aware exercise, and need no second labeling call: take a row the labelers saw *with* context and judged not to need memory — the context supplied the referent — whose text is referentially ambiguous alone ("so which of those should I pick?"); strip the context and the referent is definitionally gone, so the twin *does* need memory. Identical text, opposite answer, and the only difference is whether history was attached. Referential detection reuses `memory_decision.REFERENTIAL_WORDS` rather than a second private list.

**Stage 6 — train.** Trunk + three heads (§2.1) on the native 1024 embedding, per-head BCE with capped per-label pos-weights (`--pos-weight-cap`, shipped at 5), AdamW(lr 1e-3), early stopping on held-out loss. Every row is rendered through the shared templates (§2.3). Trunk width stays deferred to Z1-prep; the tag threshold is no longer deferred — it is fitted by **stage 6c** and stamped into the checkpoint (§2.1).

**Stage 6c — sweep_threshold.** Fits the decision threshold on val, reports on test, and with `--write` stamps `tag_threshold` into the checkpoint. This exists because the inherited 0.3 was badly wrong for a pos-weighted model and no amount of retraining fixes a bad threshold: 0.526 → **0.610** mean macro-F1 from this step alone, larger than every architectural change in B1 put together.

**Stage 6b — the independent evaluation set (`build_eval_probes.py`).** `train/val/test` all descend from the same two labelers, so they inherit whatever those labelers are jointly wrong about; a split cannot detect the bias of the process that produced it, and Pile B cannot serve as the exam because it is trained on. `data/labeled/v2/eval_probes_independent.jsonl` holds **207 probes the user wrote months earlier** for Experiment-1 curation, untouched by any labeler in this pipeline (238 unique of 708 rows; 42 dropped as already present in the corpus). It asserts ONE label — `Needs_Memory`, true by construction, since a curation probe is asked precisely to test recall — and carries the old topic/intent as an unscored hint. The gate it provides is narrow and exactly the behaviour the memory system rests on: *on real memory-needing prompts the user actually typed, how often does the head fire `Needs_Memory`?*

**Stage 7 — evaluate.** Per-label and per-head macro-F1, plus **D5's non-regression gate**: both models scored on *identical* rows, each rendered as it was trained (the baseline through the frozen v1 template and slice384, the candidate through v2 at 1024), compared only on labels both can express — 11 topic, the first 11 intent, and the derived three-way. **Each model is scored at its own stamped `tag_threshold`**, since holding one number fixed across generations measures the calibration gap rather than the models. The roadmap's "we cannot know whether the retrain lands better or worse" made operational. Stated caveat: gold labels are v2 labels, so the baseline is graded on a rubric it never saw; the gate is a floor ("not worse at the old job"), not proof of improvement.

**Stage 7b — `eval_probes.py` and `score_hard_probes.py`, the independent gates.** The probe gate scores the 207 user-written probes for `Needs_Memory` firing, always beside a **false-fire control** drawn from held-out rows with no memory label — a recall-only set is trivially gamed by a head that fires on everything, which was run 1's exact pathology. `hard_probes.py` adds **104 hand-authored adversarial probes** (in the script, so they are version-controlled unlike `data/labeled/`), 52% positives and 48% must-stay-silent controls, each carrying the boundary it tests and what a failure would prove. `score_hard_probes.py` runs the real inference path and **prints every miss with the model's probabilities**, because a pass rate alone repeats the mistake the whole exercise exists to correct.

**What the v2 run actually established — the label ceiling (2026-07-27).** The most important result of B1 is not a score, it is a limit. Measuring per-label agreement *between the two labelers* and placing it beside the trained model's per-label F1 gives a correlation of **0.90 with a mean gap of −0.01**: on every label the model scores within a hair of what its own supervision agrees on (Needs_Memory 0.79 labelers / 0.79 model; Generation 0.76 / 0.75; Codebase_Query 0.10 / 0.10). **The model has extracted essentially everything its labels contain.** The operational consequences are concrete and should stop future sessions repeating the work: more epochs, a wider trunk, a different pos-weight cap, or a fine-tune on the same corpus cannot move these numbers, because none of them add information; the only lever that can is supervision that does not come from these labelers — hand-authored rows (Pile B's pattern) or real usage feedback. It also means **the held-out split has stopped being informative** and the independent probe sets (stage 6b, 7b) are the only instruments that can still detect a regression.

A second measured caution about the labels themselves: the intent head's disagreements are **90–100% one-directional** rather than mutual (labeler A said `Factual_Retrieval` where B said `Open_Exploration` 1,030 times, and the reverse 8 times; B uses `Open_Exploration` 4.1× and `Ideation` 2.4× more often than A overall). That is a *calibration* difference between two models, not evidence that the two labels overlap — so collapsing confused labels would destroy real distinctions to paper over one labeler's bias. Any future taxonomy rework must separate these two causes before merging anything.

**Stage 7c — `eval_di3.py` and `audit_labels.py`, the consumer audits.** Both exist because of a failure mode B1 kept surfacing: a signal can be trained, accurate, stored on every result, and still change nothing. `eval_di3.py` scored DI3 against the head on the rows DI3 intercepted (§2.2). `audit_labels.py` does the same for labels rather than components — it measures how much of an intent profile survives the orchestrator's `len(active_intents)` division, and whether a context signal moves the decision it is wired to. **Neither `evaluate.py` nor `eval_probes.py` can do this job:** both call `load_checkpoint` directly and never run `classify()`, so anything in the *pipeline* around the head is invisible to them. Changes to the pre-classification path are scored end-to-end on the independent probes instead.

**Stage 8 — promote.** Re-runs the gate (rather than trusting a possibly-stale report), then backup + atomic replace of settings.classifier_model_path via src/classifier/promotion.py — **one** implementation, shared with the B4 curated-label fine-tune worker.

### **2.5.1 Training pipeline (v1, historical)**

The v1 classifier was trained offline through a five-stage pipeline. Kept here because the current checkpoint was produced by it, and because the labeling rubric it developed is the basis of the v2 one.

**Stage 1 — Amnesia Method data harvesting.** Personal conversational archives are mined by scripts/classifier/promt_extraction/extract_promts.py, which uses qwen3-coder:30b-a3b-q4_K_M on Ollama to extract user-authored prompts from a raw chat corpus under a *precision-over-recall* contract: chunks of 12000 characters with 1000-character overlap, temperature=0.0, a confidence floor of 0.85, and 21 hard regex filters that reject AI openers ("sure,", "here is", "good catch", …), mid-sentence fragments, and structural markers. The same stage harvests 5 000 prompts each from three public datasets — lmsys/chatbot_arena_conversations, ShareGPT_Vicuna_unfiltered, and allenai/WildChat-1M — filtered to English first-turns. All sources are deduplicated by SHA-256 of the normalised text and shuffled under RANDOM_SEED = 42 by combine_dataset.py.

**Stage 2 — vLLM labelling.** scripts/classifier/promt_labeling/VLLM_label_dataset.py labels the blended corpus with Qwen/Qwen2.5-7B-Instruct-AWQ served on vLLM (port 8001), temperature=0.0, seed=42, CONCURRENT_REQUESTS=20, structured output enforced via instructor.Mode.JSON. The labelling prompt is a decision tree applied in strict order: (i) a *source-aware calibration* — personal sources use a *low* LTM threshold, the three public sources use an *extremely high* threshold that requires an explicit continuation phrase; (ii) six *immunity traps* that short-circuit to Zero_Shot (pasted context, public entities, self-contained hypotheticals, role assignments, quoted pronouns, and a source-specific continuation-phrase allow-list for public datasets); (iii) Real_Time_Search signals (current price, live score, today's news, …); (iv) six Long_Term_Memory signals A–F covering demonstrative references, personal possessives, continuation language, named personal entities, implicit subjects, and questions about the user's own history; (v) default Zero_Shot. The model is required to fill a reasoning field answering four questions (source, immunity, signals, decision) *before* emitting labels, which materially improves label consistency. Intent labels are capped at three.

**Stage 3 — Label vectorisation.** build_training_data.py converts each labelled record into a 25-dimensional multi-hot vector (11 topic + 11 intent + 3 one-hot context-reliance), skipping orphans where either topic or intent is empty.

**Stage 4 — From-scratch training.** train_classifier.py trains all MLP parameters with Adam(lr=1e-3), batch_size=32, epochs=30, a 10 % validation split, and early stopping (PATIENCE=5). The loss is BCEWithLogitsLoss(pos_weight=topic_pos_weight) + BCEWithLogitsLoss(pos_weight=intent_pos_weight) + CrossEntropyLoss(), where the pos_weight for each of the 22 multi-label columns is num_neg / num_pos clamped at pos_weight_cap=15.0 (no weighting on the 3-dim context block). The best checkpoint by validation loss is saved as ice_classifier_v2.pt.

**Stage 5 — Iterative fine-tuning.** fine_tune.py loads a checkpoint, **freezes `fc1`** so only the fc2 head is trainable, and trains for 10 epochs at lr=5e-5 with plain BCEWithLogitsLoss (no pos_weight). Hand-curated corrections in data/curated_fixes.jsonl are pre-encoded, repeated 50×, and interleaved into every training batch via itertools.cycle, weighted 10× in the loss — the human-in-the-loop correction mechanism. The output is ice_classifier_v3_qwen_ft.pt. The active inference path loads ice_classifier_v3_qwen_ft3.pt (set by settings.classifier_model_path).

### **2.6 The temporal joint gate, and what it revealed about style-dependent rules**

`retrieval/timescope.py::detect_timescope` decides whether a parsed time expression means "search that period". Detection is deliberately two-layered, and the layers are not equally sound.

**The parser is regex and that is correct.** `_scan_expressions` matches about twelve date shapes (ISO, `march 2025`, `5th of march`, quarters, `early/mid/late 2025`, seasons, anchored bare years, `two years ago`) and resolves each into a UTC window. This *converts* rather than *guesses*, and a model would be strictly worse: an invented window silently hides every memory outside it, which is why Track T's standing invariant is that **only the deterministic parser may ever set a window** — a sigmoid may gate and may rank, never resolve. Its ceiling is real but belongs elsewhere: 250 of 557 gold-temporal rows ("back when we started", "before the rewrite") match no shape it knows, and that half is T5(b)'s to handle by flattening recency, not the parser's to guess at.

**The gate above it infers intent from typography, and that is a defect.** A resolved expression flips the mode only if the prompt also looks like a recall question: `"?" in text`, else `first_word in _INTERROGATIVES` (a twelve-word list), else `p_ltm ≥ 0.5`. Two of those three arms read surface form. A fourth arm, DI3's reference density, was deleted in D8 after it was found admitting 49 false windows on long pasted documents.

**The measurement that makes this a standing lesson (2026-07-28).** The first-word interrogative test fires on 13–25% of the public corpora — and on **2%** of the user's own writing. The signal is not missing: an interrogative sits in the first eight words of **23%** of their rows. The rule reads *position 0*, and they write `"so what about comparision to the ground truth"`. It discards **21%** of their rows against 10% of the corpus's, i.e. it loses twice as much signal on the actual user as on the data ICE was evaluated against. A rule keyed on punctuation or word order is a bet on writing convention, and every corpus ICE was evaluated on is "people typing at a chatbot" — the bet is hidden, not absent. **The goal is invariance, not personalization:** the maintainer is an existence proof that conventions break, not a target population, and the rule is unstable across the public corpora too (25% / 14% / 13%). ⚠ **The trained head is not automatically the fix** — firing-rate spread across the four sources is 1.5x for `has "?"` against **16.2x for `p_ltm >= 0.5`**. That is confounded by real content differences, and the confound is the lesson: firing-rate-by-source cannot separate different people from different meanings, so it is a smell detector, not a test. The acceptance test holds meaning fixed and varies only form, measuring the **decision-flip rate** across stylistic variants of one prompt — and it applies to the replacement as much as to the rule. Roadmap **G28** owns the sweep and the style-variant probe set; the standing rule is in CLAUDE.md.

### **2.7 Experimental / partial features**

A ConfigurableOrchestrator subclass exists for ablation studies; it does not redefine the classification logic but exposes flags that toggle retrieval legs on and off (bm25, vector, codex, procedural, cluster_restrict, dynamic_budget; the `rag` flag died with the leg, C12, and the `hyde` flag with the rewriter, G36). **The `hyde` flag never worked** — `_on("hyde")` had no caller and the subclass does not override retrieve(), so it toggled nothing for its entire existence (see §6.2).


## **3. Memory Architecture**

ICE maintains **four distinct memory stores**, plus **Memory Slots** (persistent structured working memory), **Context Clusters** (conversation-scoped topical clusters), and a **cold-storage** archive. All stores live in a single PostgreSQL database with the pgvector extension; every vector column is **Vector(1024)** (C17, 2026-07-19 — native width, migration b6e2f9a41c73) because the same process-shared Qwen/Qwen3-Embedding-0.6B embedder (src/memory/embedder.py::get_embedder() — one instance, no truncation) is used across classification, retrieval, clustering, and the workers; the micro-NER still consumes the slice384 MRL prefix of the same encode (A9-gated), and the classifier does too **only while a v1 checkpoint is live** — its v2 path reads the native 1024 and a loaded checkpoint declares which width it wants (B1, §2.1), so the slice retires for this consumer at promotion. store_meta stamps the store's embedding identity — §10.7.

### **3.1 Episodic memory**

The episodic_memory table is the system's primary store of conversational turns. Its schema (every column):

| **Column** | **Type** | **Notes** |
| - | - | - |
| **id** | UUID PK | uuid.uuid4 |
| **conversation_id** | UUID FK → conversations.id |  |
| **cluster_id** | UUID FK → context_clusters.id (nullable) | legacy single-cluster pointer; the M2M link table is authoritative |
| **parent_message_id** | UUID self-FK | Not used. Versions of a chat are conversations (§11.7), not links between messages; the column stays because an export may carry it |
| **batch_id** | UUID | groups a user turn + assistant reply; the join key used by Codex/Procedural workers |
| **session_id** | UUID (nullable, indexed) | C6: one *sitting* — resolved at write time (src/memory/session.py): the previous turn's session is reused while the gap ≤ settings.session_gap_minutes (default 30), else a new one is minted (logged as `session_started`, the C7 trigger seam). NULL on pre-migration rows |
| **is_private** | Boolean default false (indexed) | G16: incognito flag for none-scoped conversations — see §6.10 |
| **timestamp** | DateTime(tz) | utcnow |
| **topic_tags / intent_tags** | ARRAY(Text) | classifier output; Creative_&_Media triggers the decay floor |
| **context_reliance** | Text | classifier label |
| **entropy_score** | Float | C1: facts-per-token density (entity/figure/code/diversity blend) — written by the Post-Flight Evaluator (was NULL-forever until the 2026-07 rework) |
| **lossless_flag** | Boolean (nullable) | NULL = not yet evaluated; True exempts from batch summarisation. It does not gate Codex extraction in v3. |
| **raw_text** | Text | full turn text |
| **summary_text** | Text | grounded post-flight summary (stored ALONGSIDE raw — read time chooses, §6.1a) or compaction summary |
| **summary_coverage** | Float (nullable) | C1: measured must-term retention of summary_text; below 0.7 the summary is never preferred or degraded to; NULL = no/legacy summary |
| **abstract_text** | Text (nullable) | C3: one-line abstract (same LLM call as the summary) — last level of the raw→summary→abstract degradation hierarchy |
| **embedding** | Vector(1024) |  |
| **decay_score** | Float default 1.0 | multiplied each decay cycle |
| **access_count** | Integer default 0 | incremented on retrieval |
| **is_archived / is_bookmarked / decay_immune / inject_raw / is_document** | Boolean | various flags |
| **idempotency_key** | Text UNIQUE | API-layer deduplication |


**Population.** The FastAPI proxy inserts one row per user/assistant turn in store_turn_async (a BackgroundTasks callback that runs after the SSE stream closes). The Post-Flight Evaluator writes lossless_flag, summary_text, inject_raw, and is_document; the Batch Summariser writes separate source-bound batch notes for eligible old turns.

**Querying.** Two retrieval legs read this table (§6.1–6.2): the BM25 leg uses ts_rank over to_tsvector('english', coalesce(raw_text,'')||' '||coalesce(summary_text,'')) with an OR query built from full-query PostgreSQL-normalized lexemes (digits, Unicode and late terms retained), filtered by decay_score \> 0.2 AND is_archived = false, LIMIT 100; the vector leg uses the decay- **and recency-**weighted cosine score (1 - (embedding \<=\> :prompt_embedding)) * COALESCE(decay_score, 1.0) * (1 + 0.25·exp(−age_days/30)) under the same visibility invariant, LIMIT 100 — **C8 (2026-07):** the recency factor sits *inside* the SQL score (candidacy, not just post-fusion rank; a recent turn that misses the top-100 can't be rescued by bonuses), mirrors A11's codex formula, applies to the chunk leg and wide net too, and is skipped for Creative_&_Media (same recent-meta-is-noise rule as the bonuses). After fusion, retrieved turns are *strengthened*: access_count += 1 and decay_score = min(1.0, decay_score + 0.15) — **gated as a whole by `settings.retrieval_strengthen_writes` (default True; G38/Z1, 2026-08-13).** Zeroing `decay_strengthen_amount` stops the score moving but leaves the access_count UPDATE firing, and that write alone reorders equal-scoring candidates on the next query: two identical scoring runs agreed on **26/40** result sets with it on and **40/40** with it off, even though access_count has no reader in the retrieval path. Measurement harnesses must set it False; production leaves it True.**C2/C3 (2026-07): chunk-granular memory.** Chunking covers documents (C2) **and all long turns** (C3, > ~600 words — chapters, big technical answers): post-flight dispatches the chunker for both, and the 2h catch-up heals legacy rows (SQL length proxy). The shared chunker is **heading-aware** (C3: a markdown heading always starts a new chunk — section-level decomposition; no overlap is carried across a section boundary). In the vector leg, non-document parents stay in turn-level search and their chunks compete alongside until packing; only a selected complete source suppresses its redundant excerpts; document parents are excluded entirely. **Documents with chunks use excerpts.** A doc row found by text search injects only its keyword-relevant chunks (≤2, opening chunk as fallback) from the **episodic_chunks** table (chunked by workers/document_chunker.py using the shared chunker src/memory/chunking.py — the A1 sentence/code-aware packer, extracted to serve extraction windows, document chunks, and future C3/C12 alike). The vector leg excludes is_document rows entirely (a whole-doc embedding is semantic mush) and searches **chunk embeddings** instead (_vector_chunks: visibility — decay/archive/privacy/scope — enforced through the parent-turn join; ≤3 chunks per document; provenance points at the parent so strengthening lands on the turn). Legacy pre-C2 docs without chunks remain complete candidates subject to the final token budget until the runtime's 2h catch-up (run_pending_documents) heals them; new documents are chunked by a direct run_chunk_turn call inside the post-flight job (C7; private docs included — chunks inherit visibility via the join).

**v3 source boundaries (2026-09-13).** New chat/API and replay writes store
`source_spans`: ordered user/assistant character ranges over immutable raw text,
plus its SHA256. Document and explicit-note writers record document/user roles.
`memory/source.py` validates hash/ranges/roles; legacy or malformed metadata yields
unknown authorship, never an inference from embedded `Assistant:` strings.
The recent raw-message reader uses valid spans to preserve the actual pair.
Source spans and timestamp provenance survive cold archive/restoration. Additive
migration `c8f0d21a6e39` leaves old rows unannotated; it is not a role backfill.
Sentence-claim and semantic-verification consumers remain in the repair phase.

### **3.2 Codex (semantic) memory**

Since 2026-10-16 ([CODEX_V4](specs/CODEX_V4.md), §4) the conversation codex is a store of
**verified facts**: each a self-contained sentence resting on an exact quote, with speaker,
modality, date, validity and the source turns behind it (`codex_facts`,
`codex_fact_sources`), linked to entities (`codex_fact_entities` → `codex_entities`). It is
written by the same claim pass as turn summaries (`fact_extractor.extract_facts` in the
post-flight chain), reconciled against earlier facts of the same speaker (same / replaces /
both true), and read by the facts leg (§4.3). `codex_events` journals every change.
`codex_entities` / `codex_edges` also hold the code graph and project facts (§12.2).

### **3.3 Procedural memory**

> **⚑ v3 2026-10-15 (audit A10):** extraction asks for ONE answer preference (format, structure, length/detail, step order, tools, language) cited by ≥ 2 messages (`pattern_prompt`, example-free; qualified on 25 real blocks — validation-seeking 16 → 0, personality notes 3 → 0). `trigger_conditions.topic_tags` is now written from the cited turns' tags, so the procedural leg's existing trigger filter scopes patterns to matching topics; before, nothing wrote it and every pattern matched every prompt.

The procedural_memory table stores recurring behavioural patterns (e.g. "the user always asks for tests after code generation"). Its schema:

> **⚑ EXTRACTION IS SESSION-SCOPED SINCE 2026-08-13 (G42).** It previously showed the model ONE turn and asked it to name a *recurring* workflow — an instruction that cannot be satisfied honestly, so it was answered dishonestly: **all 247 stored patterns were evidenced by exactly one turn**, and because one-per-turn generation makes near-duplicates rather than genuine repeats, only 2 ever reached the `reinforcement_count >= 3` promotion gate. v3 now reads only writer-attributed user spans from non-private, non-document turns in one conversation's sitting; unknown-speaker rows abstain. It maps **two or more distinct in-range numbered citations** back to actual batch IDs and stores only those as support. Session length alone cannot activate a pattern. Reinforcement resolves all prior cited batches through warm/cold originals and requires a different session; unknown prior provenance abstains. This verifies the citation *boundary*, not the semantic truth of the habit. Two phrasings of the SAME habit previously scored **0.708** cosine against the 0.85 similarity threshold, so cross-session matching is still uncalibrated.

| **Column** | **Type** | **Notes** |
| - | - | - |
| **id** | UUID PK |  |
| **pattern_name / pattern_description** | Text | name = first 80 chars of description |
| **topic_tags** | ARRAY(Text) |  |
| **trigger_conditions** | JSONB default \{\} | \{"topic_tags":[…], "intent_tags":[…]\} gating set |
| **reinforcement_count** | Integer default 1 | incremented on each repeat |
| **confidence_score** | Float | 0.3 for new patterns, promoted to 0.8 at reinforcement_count ≥ 3 |
| **first_observed / last_observed** | DateTime(tz) |  |
| **is_active** | Boolean | schema default True, but extractors create with False until promoted |
| **source_batch_ids** | ARRAY(UUID) | cited user-turn support and conversation-scoped retrieval key |
| **embedding** | Vector(1024) | of pattern_description |


It is populated only by the Procedural Extractor (§5.1) and queried by the procedural retrieval leg (§5.4). Reflection does not write or reinforce retrievable habits.

### **3.4 Documents (C12, 2026-07-28)**

**A document's content is not stored here.** It is stored as an ordinary conversation whose turns are its sections (`conversations.kind = 'document' | 'transcript'`), which is what gives it scoping, clustering, chunk retrieval, summaries and codex extraction with no new machinery — see §14. These two tables are the *registry*:

- **documents** (id, conversation_id FK CASCADE, filename, file_type, kind, origin, **sha256 UNIQUE**, byte_size, n_sections, page_count, source_path, **source_text**, project_id, **knowledge_shared** + shared_at, status, error, timestamps) — identity, de-duplication (same bytes ⇒ same document, always), citation provenance, and the knowledge-promotion latch (§14.3).
- **document_links** (document_id, conversation_id, **enabled**, first_enabled_at, updated_at; PK on the pair) — one row per conversation that has *ever* enabled the document. `enabled` is a **live toggle**; the row is never deleted on disable, because `first_enabled_at` is the evidence the latch reads.

Exactly one of `source_path` / `source_text` is set: a pasted blob has no file to re-read, and the enqueued ingest job — the path both live adapters take — re-reads its source before replaying. Without `source_text` every blob ingested through REST or MCP failed as *"source file is gone"* (fixed 2026-07-28, migration `7c4d19ab35e2`).

`episodic_memory.promoted_document_id` is a **designed hook with no writer yet**. It points from an in-chat paste to what it became — but the in-chat *split* belongs to Track F, not the backend: the browser's `paste` event knows which characters came from the clipboard, and by the time the proxy sees `messages[-1].content` that fact is destroyed rather than hidden. See the roadmap's C12 entry.

*(These replace v1's rag_documents / rag_chunks. Migration `5fe5ad26480b` drops those: their only writer was a watchdog script nothing started, and their only reader was a globally-unscoped lookup gated on five English nouns.)*

### **3.5 Memory Slots (three tiers since C9, 2026-07-19)**

The memory_slots table is the system's *persistent structured working memory* — slots whose contents are prepended verbatim to every prompt. Schema: id UUID PK, slot_name Text, content Text, token_count Integer, version Integer (bumped on every update), last_updated, updated_by ∈ \{user, agent, reflection, chat_command, mcp_edit, system\}, is_active Boolean, plus the C9 tier columns: **scope_tier ∈ \{global, project, conversation\}** (default global), project_id (FK, project tier only), conversation_id (FK, conversation tier only). Uniqueness is a **NULLS NOT DISTINCT unique index** on (slot_name, scope_tier, project_id, conversation_id) — before C9 the table had *no* name uniqueness at all. Valid names live in ONE per-tier dict, `src/services/slots.py::VALID_SLOTS`:

global: persona · user_preferences · tool_guidelines · project_context · guidance · pending_items · session_patterns  
project: project_context · conventions · pending_items · guidance  
conversation: conversation_focus · pending_items

The service validates names per tier and requires the tier's anchor (a project-tier write without a project_id raises naming the missing attachment); **G14's 300-token cap** (`settings.slot_token_cap`) hard-truncates every write with a `truncated`/`warning` flag in the response. Slots are loaded on every chat request and rendered into the system message under === PERSISTENT CONTEXT === in tier order — global as `[NAME]`, then the attached project's as `[PROJECT · NAME]` (coding conversations inherit them via `scope["project_id"]` — the E1 payoff), then this conversation's as `[CONVERSATION · NAME]` (§7.2). Write paths: direct user update (REST, tier query params), `ice_slots`/`ice_remember` (MCP), batch initialisation (global tier only), and **background writes that apply themselves** (G77, 2026-10-17): reflection writes only the CONVERSATION tier (`conversation_focus`, `pending_items`) of the conversation its evidence came from, and the maintenance agent's stale-slot pass applies only pure line removals. Both go through `slots.write_journaled` — the write and an `applied` `memory_slot_update` row commit together, the row keeps the previous text, and `review.undo` restores it (refused if the slot changed since). **Global slots are written only by the user** (REST, `ice_slots`/`ice_remember`, chat commands); legacy pending proposals still apply on approval, recording the proposer as updated_by (D7).

### **3.6 Context Clusters**

> The same table also holds **topics** (`topic = true`, `conversation_id` NULL), which go across chats: §11.9. This section is about the clusters inside one chat (`topic = false`).

Context Clusters are conversation-scoped, automatically generated topical groupings of episodic turns. The context_clusters table holds id, name (LLM-generated short name), description (structured as DOMAIN: / CONTENT_TYPE: / RECURRING_ENTITIES: / SETTING_OR_CONTEXT: lines), tags (union of member turns' topic_tags), conversation_id FK, created_at / updated_at, and embedding Vector(1024) — the **centroid** of member turn embeddings, renormalised to unit length after every member change. Membership is many-to-many through episodic_cluster_links(episodic_id, cluster_id) with a composite primary key, so a turn may belong to multiple clusters (soft multi-assignment).

The Clustering worker (workers/clustering.py::run_cluster_assignment, runtime-scheduled every 30 minutes + session-gap freshening, bounded to `settings.cluster_max_turns_per_run` = 25 unassigned turns per invocation) assigns each unassigned turn to the best existing cluster — combined score embedding_similarity + 0.08 per shared entity (capped at 0.30) + tag overlap — or to a new cluster when no candidate clears SIMILARITY_THRESHOLD = 0.6. The cluster name/description are regenerated only every NAME_REGEN_INTERVAL = 5 members to avoid naming churn. A separate run_cluster_merge callable (runtime-scheduled every 3 h) merges clusters in the same conversation with centroid similarity above MERGE_SIMILARITY_THRESHOLD = 0.90 (and a raw-similarity floor of 0.82). Full v5 mechanics in §8.5.

### **3.7 Decay and archival mechanics**

Three independent decay workers run every5400seconds (90minutes), with16
cycles/day derived from each job's own cadence. Numeric workers accept `cycles`
and apply `rate ** cycles`, but both dispatch and workers cap this at
`runtime_cycles_cap=96`: one call covers at most six days. Successful replay
dispatch stamps the endpoint, dropping excess gap cycles from its ledger. This
is the current v3 policy, not full calendar catch-up. Eligibility and cold moves
also prevent general equivalence with chronological execution. The offline
[retention planner and native controls](specs/V3_POST_RESEED_REPAIR.md#23k-retention-targets-exposure-amounts-and-chronological-gaps-2026-10-10)
prepare final research scheduling without changing the running producer.

The separate v3 `chronological_maintenance.drain` adapter now executes all ten
native core jobs at exact per-job cadence boundaries, serially in fixed order.
It requires a matching isolated parent/checkpoint lease, restored trace/state/
table fingerprints and unchanged code/settings/job/provenance identity. Research
checkpoint_every_groups defaults1; an explicit1..32 value is frozen in the
version3 adapter identity. Every job still runs at its exact boundary. Completely
observed batches publish native store+trace checkpoints, always at drain end
and before an outage pause. Interruption restores the preceding full checkpoint
and replays the bounded uncommitted suffix. Version3 additionally observes logged
caught exceptions with exact job/attempt context, preserving native logs and
fault policy. Full uncaught job/observer/checkpoint/pause receipts remain private;
unlogged swallowed errors remain unobserved. Final condition/model/clock
qualification and orchestration still belong to the unfinished final runner.
This ideal cadence protocol does not measure production idle/lease/tick latency
and is not retrofitted into the active selected replay or deployed runtime.

The v3 `chronological_sources` contract supplies the new parent's one-history
source/probe timeline. Complete recorded originals remain in source order;
diagnostic occurrences follow their reviewed cutoff before the next source.
Every source and key is bound, while runtime projections contain only the
original turn or question. Simulated replacement clocks retain original dates/
provenance separately and never become authentic calendar evidence. Completed
event-prefix receipts refuse changed source, question or chronology. The explicit
frozen-tuning view validates current-reader adoption and the existing complete
producer audit before projecting its selected history, without rebuilding old
preparation or connecting to the store. This planning seam adds no writer/job/
model and does not complete the native parent or certify retention quality.

The research-only v3 `chronological_replay.run` now connects the native source,
preparation/exposure, recorded-reply importer/post-flight, exact-cadence gap and
read-only diagnostic seams in one new isolated history. Initial cadence anchors
come from actual successful empty-memory job calls. Each complete source/probe
event publishes the native store/state/trace checkpoint; unfinished events restore
the preceding dump while already-published gap groups retain their anchors.
Source roles/hash/ordinal/timestamp and frozen classification are checked even
when the importer internally catches classification errors. Completed resume
retains trace bytes and performs no writer/preparation work. Scorer metadata
joins diagnostic receipts only after question-only preparation; full table
fingerprints must remain unchanged. The execution boundary has focused
qualification; the API has no CLI,
cloud/tuning/final launch and currently runs only the full writer condition.
The four diagnostic arms do not implement whole-mechanism writer ablations.
Supplied source clocks/provenance remain unchanged; replacement aging clocks
refuse execution pending independent storage/session/calendar qualification.

An explicit complete simulated `probe_times` map can now advance a diagnostic
query clock inside its reviewed source prefix, including after the last original.
Source-event contract v2 sorts these observations by time/ID and the parent
drains native due groups before each delayed read. Stored original dates,
provenance, ordinals and session semantics stay unchanged. No-map plans retain
their exact v1 output. A two-source/three-hour native SQL interruption control
verifies six due calls, retained gap anchors, unchanged original dates and an
immutable final cutoff with byte-stable completed resume. This qualifies the
clock/execution seam, not natural retention, cold-crossing quality or decay values.

A second v3 native panel uses actual installed writers, two authored recorded
pairs including a correction, and a67-day simulated quiet query. The unchanged
three decay cadences execute3216 scheduled calls without worker failures; both
originals move cold with roles/dates/ordinals intact and completed resume is
byte-stable. Full/no-Codex diagnostic preparations supply both originals in466
prompt tokens; warm-vector/recent shared-store diagnostics supply none. Five
claim candidates are redundant with the admitted complete originals. This is
bounded default-rate cold reach, not answered correction precision, >40-turn
retention or an independent vector comparison. It does not qualify the other
seven maintenance jobs or select decay values. Final recent-history controls
must not inherit missing warm rows from an aged full-writer store.

The parent explicitly lists stage serializer, parity/checkpoint/snapshot,
historical-clock and recovery helper bytes in its header. Its native digest
already includes these helpers; the list exposes existing coverage rather than
repairing an absent resume guard.

`native_reader_usage` validates the complete native trace and final dump/recovery
binding without restoring or querying a store. Real preflight exposures and
read-only diagnostic preparations are separate channels. Visibility uses the
actual final retrieved-context block and evidence ledger; matching question or
history text does not establish retrieved exposure. `ContextFragment` now carries
exact stored procedure/claim IDs, independent of shared text/source lineage.
Existing replacement/fusion/packing retains them; the research trace records
nonempty IDs and rendered-text versions. Six paired native reads preserve SQL,
wording, score and token/budget outcomes. Source exposure and explicit artifact
frequencies are observations; final block collectors and sampled live inventories
are described below. Complete eligible/lifetime-write inventories and semantic
answer use remain unqualified. Reads confer no truth.

The separately approved remaining retrieved producers now attach actual warm/
cold original and chunk IDs, indexed note composite keys or compatibility root
IDs, and graph row contributors. Linked claims are collected only when their
source sentence actually renders; names and capped timeline lines retain their
real contributing row IDs. Source aliases are not substituted for these keys.
Chunk SQL additionally selects existing primary keys, preserving query count,
predicates/order/limits. Fifteen paired authored native SQL controls,82 existing
candidate checks and six retained-development panels preserve text, scores,
ordinary/tight packing, scopes and trust. Applied bytes match the candidate;
separate applied receipts retain35 baseline tables and all old artifacts. The
eight-transition frozen-reader profile preserves earlier profiles and supports
current-reader no-call planning without replaying old writers. Recent/slot/
bookmark/fold block IDs, stored content versions and live/eligible/lifetime
inventories were separate work at that qualification epoch; rendered contributor
counts are not precision.

The separately approved final-block observer collects actual fitted recent role
messages, native slot tiers, explicitly forwarded bookmark IDs and actual whole
note options. Budget assembly returns only its final iteration's metadata after
replacement/eviction, outside the model messages. Native system character spans
and historical role-message indices/hashes verify final exposure; missing
bookmark/anonymous identities stay unknown. The research wrapper/serializer now
forwards these receipts. Native-only counting separates evidence/block versions,
deduplicates their final-context union and preserves older non-native defaults.
Eleven deployed controls and two paired passive retained-store panels preserve
messages, ledgers and queries. A new13-transition reader profile preserves all
old writer state and guards; no old trace receives retroactive receipts.

A research-only13-table catalog records physical live IDs, logical warm/cold
source identities, stored row-payload hashes and separate non-vector state hashes.
Access/decay/strength changes do not manufacture content revisions. The isolated
serial parent captures before reads (including possible cold restoration) and
after original writers. Sampled live opportunities include zero-read artifacts;
whole-query eligibility and true lifetime write events stay unobserved. A row
hash is neither semantic equivalence nor complete linked-source support. The
passive development catalog matches7805 rows and preserves all35 native tables;
its0.77s single-store cost is not a frozen-run throughput guarantee. The older
mixed generated/original fold correctly fails the current proof-policy gate;
none of its saved source fingerprints changed. Current-writer retention and
content qualification still precede tuning.

New native research parents serialize complete catalogs into immutable,
content-addressed deterministic gzip files under `artifact-catalogs/`, publishing
each durable file before its trace reference. Resume verifies committed files
before new work; reports validate decoded catalog identities, bind used file
receipts and resolve stages with a two-catalog cache. Older inline traces retain
their original interpretation. Sixteen observed catalogs/four distinct states
recount identically using9299 compressed bytes; the actual7805-row catalog decodes
exactly from845618 bytes. Focused native/counter/recovery checks and1329 full smoke/dynamics checks
pass; exact bound code remains unchanged. This reduces serialization/storage duplication, not SQL
capture cost, eligibility gaps, true write-event coverage or model prompt tokens.

The first integration qualifies14 authored controls, actual local-model two-source/
eight-preparation paths and completed byte-stable resume. The subsequent checkpoint
extension pins immutable native evaluation stores at probe cutoffs under bound
event hashes, while ordinary recovery keeps current/prior generations. An actual
SQL restore verifies the earlier complete table state after later ingestion,
refuses a completed resume on that older live store and restores the final state
with trace/evaluation bytes intact. Model/source/writer/read callbacks are unchanged;
final1185 smoke/dynamics checks pass. These mechanism controls do not qualify
answer or retention quality. The completed development producer remains unchanged.

**Fading is off by default (R3 step 3, 2026-12-23; `memory_fading_enabled=False`).** Tested on 240 questions from six
histories of 3 to 12 months: with fading ICE found 3.0 points fewer of the exchanges an answer needs (95% CI 1.0 to 5.4),
7.0 fewer in the first 2,000 tokens (4.0 to 10.3). Lifting memories that were used added nothing over no fading. Off, the
job restores any faded or archived exchange to full strength and moves nothing to cold storage; imports arrive at full
strength; uses are still counted. What follows describes it switched on.

**V3 episodic decay** starts strictly after seven days and reads daily targets:

- `decay_daily_unaccessed=0.95`: non-creative originals with no exposure.
- `decay_daily_accessed=0.98`: non-creative originals with positive lifetime
  access count. This is not time since last read; even a zero score increment
  changes the access class. Read-only observers disable the whole write switch.
- `decay_daily_creative=0.99`: turns tagged `Creative_&_Media`. The0.3 creative
  floor prevents aging alone from crossing current archive/cold thresholds.

Below `decay_archive_threshold=0.1`, warm originals become archived; at or above
it, they unarchive. Ordinary and temporal readers retain bounded access to
positive-score warm archived/probation sources, with no current-only0.2 veto.
Exposure adds `decay_strengthen_amount=0.15` once per distinct selected original,
up to the normalized ceiling1.0; chat defers credit until final eviction.
Below `decay_cold_threshold=0.05`, originals move to cold storage with IDs,
source/representation/clocks/vectors/chunks/cluster lineage preserved by
transactional upsert and warm removal. Warm numeric aging stops at that move:
chronological execution records the first crossing's score/time, unlike an
overshooting endpoint batch. Ordinary and temporal readers search cold sources
under existing caps; final admitted exposure can restore probation under the
shared write switch. Bookmarks/permanent and open temporary immunity skip aging.

**Codex usage decay (CODEX_V4 D7, 2026-10-16)** fades current facts' prompt
usage at `codex_decay_daily=0.99` (`codex_decay.decay_fact_usage`). A fact gains
one usage point each time it reaches the FINAL prompt (or MCP context); usage is a
third of a bounded post-rerank bonus (support two thirds), `codex_fact_strength_bonus`
B = 0.30 (§5.3: the median adjacent rerank-logit gap; inert on the dev corpus — 0/67
selections change). Decay never touches support, confidence or validity;
reads never create corroboration. (The v2/v3 edge retention floor/increment/cap
went with the conversation edges.)

**V3 procedural decay** uses absolute ICE-observation age, not multiplicative
cycles. Active patterns become inactive when `last_observed` is older than
`procedural_stale_days=180` and `reinforcement_count` is below
`procedural_min_reinforcement=3`. Independent recurrence at/above that bound
protects against this time-based retirement. Reads do not refresh observation
or reinforce a habit; patterns are never hard-deleted.

### **3.8 Batch summaries**

The v3 `batch_summaries` table contains a nullable `source_manifest` alongside
its source conversation, legacy positional indices, rendered notes, embedding
and creation time. The worker selects non-private, non-document, non-lossless
turns with no coverage marker, older than the age setting or below decay0.3.
It groups by token budget (minimum5 turns), then composes independent notes from
complete original source groups. NLI-supported compression is allowed; otherwise
the complete attributed source is retained. `batch_summary_max_tokens` defaults
to1200 generated tokens per note. The complete provider request must fit; partial
responses never advance coverage. Embeddings cover every span of long output.
Since2026-09-28, each independently sourced part also has a derived `batch_notes`
row with its own embedding, source-batch IDs, evidence mode and recorded range.
The writer indexes these in the same transaction as the parent and source
coverage stamps; maintenance can index a still-valid older parent without
generating again.

Manifest policy, source identities/fingerprints, note composition and output
hash must match on read. The worker unlinks and removes stale generated caches,
then rebuilds eligible originals. Source loading is bracketed by snapshots and
source rows are locked briefly for the final recheck and atomic coverage write.
Source deletion, privacy changes, output edits or legacy missing manifests cannot
silently leave an authoritative aggregate behind. Original turns are not deleted
by this worker. Own-conversation retrieval ranks whole indexed parts by their
own vectors and returns up to `retrieval_batch_summary_limit` (default3),
crediting only the sources in each selected part. It verifies the complete
parent snapshot and the exact index/manifest match before reading any part.
An unindexed but current parent retains its complete-aggregate fallback until
maintenance backfills it; a stale parent is withheld. A single oversized
original stays available through episodic/chunk retrieval, never shortened
inside a batch note. A validated `source`-mode note with exactly one original
row shares one final-budget slot with that row's complete episodic fragment;
the attributed note is preferred when it fits, otherwise the episodic original
remains. Supported generated notes and partial source excerpts stay separate.
Batch lookup is skipped outside current TimeScope.
Source-current caches survive archival through the shared warm/cold projection;
known-eligible all-cold sources also participate in normal regeneration.


## **4. Codex — verified facts (CODEX_V4, v3 system)**

Spec: [CODEX_V4](specs/CODEX_V4.md). Replaced the v2/v3 knowledge graph on 2026-10-16; the
old section is kept verbatim in [outdated/ICE_Architecture_section4_codex_v2_v3.md](outdated/ICE_Architecture_section4_codex_v2_v3.md).
The **code graph** (E1b, `source='static_analysis'`) and **project facts** (E9) still live in
`codex_entities` / `codex_edges` — §12.2.

### **4.1 The unit is a fact**

A fact is one self-contained sentence written by the background model, resting on an exact
quote of one or two source windows, said by a known speaker, with a date and a validity. The
sentence is what the answering model reads:
`[Fact; user, asserted; 2025-01-15; current] The user said they moved to Lisbon in March.`
Subject / relation / object are kept in the source's own words — no vocabulary, no
canonicaliser — and serve display, filtering and one-hop navigation, never identity.

Tables (migration `c0d4e7f1a2b3`): **codex_facts** (text, text_sha256, speaker, modality ∈
{asserted, shared, suggested, hypothetical, asked}, subject/relation/object, negated,
embedding, confidence = NLI entailment, support_count, decayed usage + last_used_at,
mentioned_at = the source turn's time, valid_from / valid_until, superseded_by, changed_by = the
project decision that says otherwise since (§12.3), flags);
**codex_fact_sources** (every supporting turn: source_batch, episodic_id, conversation_id,
the cited window(s), the quote, recorded_at, verification — no FK cascade from
conversations, so deletion goes through the C10 service); **codex_fact_entities** (fact ↔
entity, role ∈ {subject, object, mention}). `codex_events` journals fact_added,
fact_supported, fact_superseded, fact_expired, fact_restored, entity_merged/unmerged.

### **4.2 Write path — one claim pass for summaries and facts**

`summary_assertion_method = "v4"` (`source_window_facts_v4`): the SUMMARY_CLAIMS_V3 claim
pass with the fact shape `{sources, quote, speaker, modality, subject, relation, object,
text}` under an enforced schema. Pieces ≤ 4,096 tokens, output cap 2.0 × input (ceiling
8,192), quote checked against the cited window, speaker limited to the roles present in the
piece, per-claim NLI ≥ 0.95. A failed piece (cut, aborted or unparseable) is retried once,
then skipped (`summary_piece_retry`, 2026-10-19). A piece starting inside a long message gets
one header line showing how that message began (prompt only). The instruction text is pinned by sha256 in
`tests/smoke/test_codex_v4_claims.py`; changing it means re-qualifying it.

`post_flight.evaluate_turn` → chained stage `fact_extractor.extract_facts`: a turn whose
summary was generated reuses its verified claims (no second call); short turns and documents
get their own claim pass. Private turns are skipped. `facts.write_turn_facts` then applies:

- **post-rules** — assistant/document `shared` → `asserted`; subject == object dropped;
  an object cut mid-token against its source flagged; subject/object absent flagged;
- **entities** — `user`/`assistant` and pronouns by speaker (I/me → the speaker, you → the
  other party); then exact name/alias → `merge_key` → new (same uuid5 ids as before);
  values longer than 6 words / 80 characters stay text on the fact; NuNER mentions in the
  sentence add `mention` links. No trigram tier: a plural (0.885–0.893) and a different
  model's version suffix (0.882) cannot be separated;
- **duplicates and changes (D6)** — exact text of the same speaker merges without a model.
  Otherwise candidates are current facts of the **same speaker** that share a named entity
  or are among the 8 nearest at cosine ≥ 0.80, and the background model answers two
  questions: *same information?* and *can both be true now?* `same` adds the source and
  recounts support; *not compatible* replaces — the old fact gets valid_until and
  superseded_by, never deleted, undone by `restore_fact`. A fact labelled asked /
  suggested / hypothetical never replaces or is replaced; an older observation never
  replaces a newer one; a failed call is both_true.

  A turn with no text (an empty prompt with an empty reply, as LongMemEval-S has) writes no
  facts and calls no model; it logs `facts_skipped_empty_turn` and commits its key
  (`fact_extractor._claim_record`, 2026-11-21). Before, it raised `missing_source_windows`
  and rolled the whole post-flight back.

### **4.3 Read path — the facts leg**

`HybridRetrievalOrchestrator._facts_leg` fills the `codex` slot: keyword (tsvector),
meaning (fact embedding) and entity channels (micro-NER matches ∪ the store's own entity
names found whole-word in the question), internal RRF, then the shared fusion / rerank /
budget. A fact is visible when **any** of its sources passes the request's scope, exclusion,
cluster, privacy and time filters. Current facts only, unless an as-of / range timescope
asks for the state then; a current fact that replaced another renders one predecessor
clause (`earlier: … — until …`). Fact fragments carry no conversation_id (the
per-conversation turn cap does not apply), `origin_fact_ids`, and the episodic row ids of
their visible sources. Final assembly (`prompt_budget`) skips a fact whose every source turn
is already in the prompt (a complete retrieved original or a recent-window turn), recomputed
after every eviction. Episodic rows the final recent window shows are not retrieved at all
(2026-10-19, `memory_preparation._shown_recent_rows` → `retrieve(exclude_rows=…)`, dropped after
fusion on the main and wide-net paths): 13.8% of evidence tokens on history B turns 101–150
re-showed recent turns. It applies only when the evidence-free prompt plus the whole retrieval
budget fits, because the recent window is evicted before evidence on overflow; otherwise
nothing is excluded and `recent_rows_not_excluded` warns. Consequence: a turn counts as accessed
(strengthened, slower decay class) only when it is recalled from beyond the recent window. A derived code-graph entity named in a project conversation renders
its pointer payload (`_code_graph_anchors`).

**Strength (D7):** after the reranker, `B × (⅔·min(1,(support−1)/3) + ⅓·min(1,usage/5))`
is added to a fact's rerank score; usage = prompt exposures (`record_graph_access`),
decayed daily by `decay_codex`. `codex_fact_strength_bonus` (B) = 0.30, measured §5.3 (2026-10-17); inert on the dev corpus — 0/67 selections change at any B ≤ 2.0, because only 4 of 1,438 facts had a second source and replays record no usage.

### **4.4 Lifecycle**

Conversation deletion and `/forget` (C10): the deleted turns' quotes are removed; a fact
left with no source is expired and journaled; a corroborated fact keeps going with its
support recounted; an entity with no live fact or edge is expired. The entity view
(`ice_why`, `ice_graph view`) lists an entity's current facts and replaced facts; no
model-written entity notes are generated for conversation entities (user-written
descriptions stay). Entity duplicates: exact / `merge_key` merge at Tier 0; embedding
near-matches go to the maintenance agent's model check, which **applies** the merge itself
and writes an audit row (`review_queue` status `applied`); `codex_ops.unmerge_entities`
reverses it exactly, fact links included.

### **4.5 Measured (development data, v3; not scores of record)**

Write prompt: 41 real pieces, maintainer blind grades — relationships gemma 14/16 vs
NuExtract3 9/16; fact sentences right 2/10 → 9/12 after `shared`; 0 false admissions on 33
source-varied controls; label ~85–90%. Reconciliation: 99 real same-speaker pairs + 12
planted — 88/99, false replaces 2/94 after the label rule. Question names: reaching a gold
turn's facts on 29/67 questions vs 15 for the micro-NER alone. Known limits: a document
pasted with no framing anywhere is written as `asserted`; pasted logs give one fact per
line; personal chats yield fewer facts than before `shared` (B pieces 62 → 41).

## **5. Procedural Memory**

Procedural memory captures recurring behavioural patterns ("the user always X after Y") that, once crystallised, can be surfaced to gate or enrich future generation. Its lifecycle is detection → reinforcement → promotion → decay.

**v3 read/evidence separation (2026-09-13).** Graph retrieval no longer changes
edge strength or promotes pending assertions. Repeated questions do not provide
new evidence. The four graph read-promotion settings were removed. Episodic
access/decay strengthening remains selected-item popularity, deduplicated by row
ID and applied in one atomic update. `retrieval_strengthen_writes=False` also
prevents cold restoration. Selected items can still be trimmed by the final
prompt ledger; these counters must not be called final-prompt or answer usage.

### **5.1 Pattern extraction**

The Procedural Extractor (workers/procedural_extractor.py::extract_procedural, plain callable since C7 — invoked inside post-flight on non-private turns) waits for at least three user-authored prompts in a sitting and re-extracts as it grows in five-turn buckets. It sends numbered, writer-attributed user prompts to the background model (temperature=0.0, configured output512, timeout=bg_timeout(512)). Complete `NONE` records a negative bucket; incomplete/malformed output remains retryable. At least two distinct numbered citations must also pass the complete-user-source semantic checker (§8.4). Only positively supported IDs count. An accepted candidate is embedded and compared with existing patterns **inside the same project identity**:

- **Match.** Cosine nominates five candidates; exact identity or complete mutual pinned NLI entailment authorizes equivalence. Opposite/narrower/unknown procedures remain separate. Prior exact source proofs must still qualify. Resolve cited batches to their sittings through warm/cold originals; a new sitting reinforces and refreshes `last_observed`, the same sitting or unresolved support does neither. Activate at three independent sittings or ten positively supported distinct turns, with confidence0.8. The historical0.85 cosine threshold is inert.

- **No match.** Insert a new pattern with only the cited batch IDs. It is pending at confidence 0.3 unless it already cites at least `procedural_min_cited_turns` (default 10) distinct turns, in which case it is active at 0.8.

Reflection is not a second writer of `procedural_memory`.

### **5.2 Trigger-condition gating for retrieval**

Even active patterns are filtered by topic/intent triggers when present; reserved source/equivalence proof metadata is not a trigger. SQL checks project, source and trigger eligibility before its similarity candidate cap, with the same Python guards retained. The old three-intent whitelist is gone. Source-proof revalidation labels supplied text as explicit instruction, observed behavior or unverified stored procedure; it does not silently upgrade legacy candidates.

### **5.3 Decay and confidence promotion**

workers/procedural_decay.py::decay_procedural_patterns (runtime-scheduled every1.5h; uniform `cycles` is a no-op) deactivates active rows with ICE `last_observed` older than180 days and reinforcement below3. Three independent sittings grant the time-decay exemption; ten citations in one sitting do not. Confidence promotion stays in the qualified extractor. Patterns are never hard-deleted. One SQL statement reports active population, stale recurrence-protected and actually retired rows, cutoff and policy. Replay's worker-result receipt and report distinguish observed outcomes from older uninstrumented calls. These operation clocks are not source-event dates.

**v3 source-time presentation, 2026-10-09.** Procedures carry compact eligible original-source calendar ranges, unknown-calendar counts and separately identified verified conversation-order spans (at most two plus omitted-sequence count). Warm/cold source originals participate; cross-conversation ordinals never imply a chronology. The ICE first/last observation interval is separately labeled. Prefixes count toward normal retrieval tokens. Existing explicit source-record windows retain the legacy observation-clock selection; unresolved/event dates do not use that clock. Neither rendering nor a read changes recurrence, source hashes or observation timestamps.

Temporal empty-window notes now report that no episodic source records were selected, not that all memory is absent. They append only if a whole note fits remaining retrieval capacity; optional nearby-era detail may be omitted, useful selected evidence is never evicted for the note. This repairs a measured127/100-token overflow after date-prefix integration.

### **5.4 Retrieval (widened by C9, 2026-07-19)**

The procedural retrieval leg (_procedural_lookup) **always runs when procedures are switched on** (off since the Z3 freeze, `procedural_memory_enabled=False`) — C9 deleted the old hard intent gate ({Strategic_Planning, Generation, Open_Exploration}), which is why nobody ever *felt* procedural memory. Precision now comes from three surviving signals: the vector cosine top-5 over procedural_memory WHERE embedding IS NOT NULL AND is_active = true **AND confidence_score ≥ settings.procedural_min_conf** (0.3 — the floor that replaced the whitelist; Z1 re-tunes it), the conversation-scope gate (patterns whose source_batch_ids intersect the conversation's batch set; project-scoped patterns are invisible outside their project and batch-exempt inside it — E1), and the trigger-condition gate (§5.2). Returns up to five ContextFragments of type procedural, scored by raw cosine similarity. **Root-cause note (found while widening):** the leg had been *fully dead*, not just gated — its embedding bind lacked the PgVector type, so every execution raised `vector <=> double precision[]`, rolled back, and returned `[]`; the whitelist hid the crash. Fixed with the same `bindparams(type_=PgVector)` idiom the episodic legs use (the identical latent bug in the RAG leg was fixed in passing — that leg has since been deleted, C12). Exp2's "+0.02 contribution" number therefore measured a leg that never returned anything; FINAL re-measures the working leg.


## **6. Hybrid Retrieval Orchestrator**

The HybridRetrievalOrchestrator (retrieval/orchestrator.py) is the core of the pre-flight phase. It runs its retrieval legs (six always-on — the codex one is the facts leg since CODEX_V4 — and the time-scoped cold leg, §6.11; the timeline leg was deleted with the edge codex), fuses their outputs with weighted Reciprocal Rank Fusion, applies a battery of post-fusion transforms, and returns a token-budgeted list of ContextFragments to the Prompt Assembler. Since Track T (2026-07) every leg is additionally **TimeScope-aware**: a temporal query (§6.11) carries its independent date axis, archived-row visibility and recency policy; only source_record permits recording-time windows — one query text per leg, never a timescoped twin.

The orchestrator's `retrieve()` is now only *called* when the single memory-retrieval decision (§2.4, B2) says so — main.py sets context_reliance = Long_Term_Memory in that case. The old belt-and-suspenders overrides inside `retrieve()` (Zero_Shot+conversation_id ⇒ LTM, Creative ⇒ LTM), which silently re-forced retrieval regardless of that decision, have been removed; the Zero_Shot / Real_Time_Search early-return guards remain purely defensive. So retrieval no longer fires for almost every turn — it fires when the classifier-trusting posterior crosses threshold, which for a genuinely self-contained prompt in a short conversation can be *not at all*.

### **6.1 The retrieval legs**

10. **BM25 (full-text)** — _bm25_episodic. Postgres ts_rank over to_tsvector('english', coalesce(raw_text,'')||' '||coalesce(summary_text,'')) against an OR query of all full-query lexemes from the same PostgreSQL `english` normalization; lexemes are quoted before casting, so punctuation cannot become query syntax. The historical BM25 name denotes `ts_rank`, not BM25 scoring. Hard filters decay_score \> 0.2 AND is_archived = false *under current mode* (under a TimeScope window a timestamp predicate applies and both filters relax — §6.11), optional conversation_id and cluster_ids scope. LIMIT 100, ordered by ts_rank DESC.

11. **Vector** — _vector_episodic. pgvector cosine distance **with decay weighting**: (1 - (embedding \<=\> :prompt_embedding)) * COALESCE(decay_score, 1.0), times the C8 in-score recency factor (origin-parameterized since T3 — §6.11). Same visibility invariant (current-mode filters relax under a window, like BM25), LIMIT 100. The decay multiplier is what distinguishes this leg from a pure semantic search: a high-similarity but decayed turn is down-ranked. **What the question is compared with** (`retrieval_meaning_unit`): `message` is the vector of the user's message alone, as in the paper, so nothing the assistant said can be found by meaning; `pieces` is every piece of two or three sentences of the whole exchange (`episodic_pieces`, `memory/pieces.py`), and the exchange is as near as its nearest piece. The default is `message`: on 120 questions of six public people, pieces found 4.7 points less in the first 8,000 tokens. An exchange with no pieces yet is compared by the user's message. With `pieces`, the chunk search covers pasted documents only.

12. **Codex facts (CODEX_V4, 2026-10-16)** — `_facts_leg`. Verified fact sentences by keyword, meaning and named-entity channels, fused by RRF inside the leg; visible through ANY visible source turn; current facts only, as-of = stated by the window end and valid then, range = stated in the range. Full description: §4.3 (read side). The v2/v3 `_codex_graph` traversal, `_codex_claims` sentence leg and enumeration were deleted (design in `docs/outdated/ICE_Architecture_section4_codex_v2_v3.md`).

13. **Procedural** — _procedural_lookup (§5.4). Always runs since C9: vector top-5 with the confidence floor, conversation-scope and trigger-condition gates (the intent whitelist is gone). **C6/G29 (2026-07-28):** its scope gate resolves through the shared `_codex_scope_sets` (batch half kept as `_scope_batch_ids` since CODEX_V4), so all four A5 scope forms work — a hand-rolled copy read `scope["conversation_id"]` only, so under *project or manual* scope (ids in `conversation_ids`, no single id) it resolved no batch set at all and every project-less pattern in the store reached the conversation. That copy escaped the G29 sweep because it resolves a batch *set* instead of emitting SQL.

14. **~~RAG~~ — DELETED by C12 (2026-07-28).** `_rag_lookup` was triple-gated: `context_reliance == "Long_Term_Memory"` AND `intent_tags ∩ {Factual_Retrieval, Analysis_&_Summarization} ≠ ∅` AND **the prompt containing one of `["document", "pdf", "reference", "manual", "guide"]`** — an inline five-noun list, so "what does the spec say" never fired it. It then read `rag_chunks` **globally, with no scope filter of any kind** (the same leak class G29 found in three other legs), and its only writer was a `watchdog` script nothing had started since C7 deleted Celery. Document content is now ordinary episodic memory in its own conversation (§14), retrieved by legs 1–3 and 5–13 like anything else, so **no lexical trigger remains to be style-dependent** (G28). The leg name, its 1.0 base weight and the ablation flag are gone with it.

15. **Batch summaries** — `_batch_summary_lookup` has two halves. The first ranks the active conversation's independently indexed batch parts by their own vectors; the second searches indexed original-source conversation notes (§8.13) across other conversations. Both require the complete parent snapshot, privacy and resolved source scope before a part can be read, and each part credits only its own source batches and carries its recorded range. Snapshot-valid roots not yet indexed retain the complete-aggregate read until maintenance backfills them. Both halves share source_type `batch_summary` and are skipped outside current TimeScope; cross reads are also skipped under incognito.

16. **Cold storage (T3 — time-scoped queries only)** — _cold_lookup. Fires only when the TimeScope carries a window (as_of / range, or evolution *with* a window); never under current mode and never from the wide net. **Since C16 (2026-07-29) it ranks by MEANING**: `cold_storage.embedding` carries the episodic vector across at archive time, so the leg orders by distance and the ILIKE patterns are a fallback for pre-migration rows only — this was the last purely lexical query in retrieval, and the one leg coverage could not reach. Windowed timestamp scan of cold_storage with up to six ILIKE patterns built from prompt keywords + grounded expansion terms (a keyword-less "what was I thinking about in march" browse is allowed — the window itself bounds it), conversation/privacy scoping through the **shared `_conv_scope_filter`** like the live legs (G29, 2026-07-28 — it hand-rolled `if conv_id` until then, so a *project*-scoped query, whose ids live in `scope["conversation_ids"]` with conv_id None, searched the entire global cold store), LIMIT timescope_cold_limit (5). Fragments are episodic-typed (they share the episodic budget lane), date-stamped, base score 0.6. A cold hit that survives the token budget is **resurrected on probation** (§6.11).

17. **~~Timeline (T4)~~ — DELETED with the edge codex (CODEX_V4, 2026-10-16).** A current fact renders its newest visible replaced predecessor inline ("(earlier: … — until …)"), and `graph.entity_timeline` lists an entity's replaced facts. The `timeline` leg weight below is inert (no producer), kept as an inert seam (decided 2026-10-17).

### **6.2 Query rewriting: grounded expansion in production, HyDE rejected**

**Retrieval calls no model at all.** A `_hyde_rewrite` method used to sit in the orchestrator, asking the background model to restate the prompt as a dense search query before the lexical leg ran (query *reformulation*, never actual HyDE — it did not fabricate a hypothetical answer document). The post-paper review (roadmap P0.1) rejected shipping the real thing: it would invent specifics about the user's *private* history with a small model, and hallucinated specifics corrupt the noise-sensitive BM25 leg. Production uses **grounded query expansion (A4)** instead: the BM25 search prompt is expanded with the canonical names + aliases of the entities the codex leg actually matched (§4.8) — expansion terms come from the graph, not a generator.

**⚠ The method was DELETED in G36 (2026-08-09), and the reason matters beyond the deletion.** It was unreachable by every path, and had been since before `v2-paper-eval`: the call site was commented out, nothing set `_force_hyde`, and the ConfigurableOrchestrator's `hyde` flag was never read by anything (`_on("hyde")` had no caller; the subclass does not override `retrieve()`). **So Experiment 1's `full_ice_no_hyde` arm was the same configuration as `full_ice`** — its runner disabled HyDE by stubbing a method nothing invoked — and the reported "HyDE has minimal impact (possibly because the background model is weak)" has the wrong cause: it never ran. This is the same shadow-subclass drift G19 found in `recency_boost`, which retro-tainted two Experiment 3 arms the same way. `self.bg_client` went with it (one OpenAI client built per retrieving request, for this single consumer). The paper's Experiment 1 table is corrected at FINAL, not retro-edited; `experiments/` stays frozen.

### **6.3 Dynamic leg weighting**

After the legs run, retrieve() blends a per-leg alpha map. Base weights are \{"bm25": 0.8, "vector": 1.0, "codex": 0.5, "procedural": 0.2, "timeline": 0.6\} (the "rag" entry died with the leg, C12; "timeline" is inert since CODEX_V4 — no producer). Five **intent profiles** override the four non-timeline legs:

| **Profile (active intents)** | **vector** | **bm25** | **codex** | **procedural** |
| - | - | - | - | - |
| **Factual_Retrieval, Utility_Formatting** | 1.2 | 0.8 | 0.1 | 0.1 |
| **Troubleshooting, Strategic_Planning** | 1.0 | 0.8 | 0.3 | 1.2 |
| **Generation, Ideation, Open_Exploration** | 0.6 | 0.6 | 1.2 | 0.1 |
| **Emotional_Processing, Analysis_&_Summarization, Decision_Making** | 1.1 | 0.6 | 0.9 | 0.0 |
| **Casual_Banter, Null_Noise** | 0.5 | 0.2 | 0.0 | 0.0 |


For each active intent, profile_weights[leg] / num_active is added to blend_weights[leg]; unknown intents fall back to base_weights / num_active. Two **cumulative topic overrides** then apply: Creative_&_Media ⇒ codex += 0.3; Software_&_Tech ⇒ procedural += 0.4. The **timeline weight is then pinned to its base 0.6 regardless of profile** (T4 — its firing condition, history_exists on a matched anchor, is the gate; intent is not). Every weight is floored at 0.0. The ConfigurableOrchestrator does **not** redefine these tables — it only toggles legs on/off; the blend still runs unmodified, so an empty leg simply contributes nothing to fusion.

### **6.4 Reciprocal Rank Fusion (RRF)**

_apply_rrf(legs, alpha_map, k=60) sorts each leg's fragments by native score, then accumulates per-fragment RRF scores keyed on the SHA-256 of frag.text:

*score_RRF(f) = Σ_ℓ ∈ legs α_ℓ / (k + rank_ℓ(f)),  k = 60*

where α_ℓ is the blended weight (defaulting to 1.0 for unknown legs) and rank_ℓ(f) starts at 1. Fragments are deduplicated *during* fusion — the first occurrence is registered and subsequent occurrences add to its RRF score. Output is sorted by RRF score descending.


**v3 relevance stage (2026-09-12).** After fusion/bonuses and before conversation
caps and provenance collapse, both normal and wide-net retrieval run
`retrieval/reranker.py`. Its bounded pool nominates the highest fused candidate
of each source family, then fills original fusion order up to64. A small cap
keeps fusion-priority nominees; this grants scoring opportunity, not final
source-type quotas. Method and available/pool family counts are logged. A batch the card
has no room for is split in two and tried again (WARNING `retrieval_rerank_batch_split`). It
scores those candidates and each eligible rendered
alternative using the pinned local Qwen3-Reranker-0.6B. It reads in two steps: how a candidate begins and
its `retrieval_rerank_pieces` (3) nearest pieces, wherever that at least halves the text, then the best
`retrieval_rerank_whole_top` (48) of those whole, whose score replaces the first; one not read whole stays below all
that were. A section is judged by its own pieces, a summary by its exchange's. Same evidence found as reading every
candidate whole, from 113,000 tokens a question in place of 229,000 (six public people, 120 questions). The
memory rescue's bar sees only texts read whole, and the model answering is always given the exchange itself. Scores are yes/no logit
differences, **not factual confidence**. Ordering is ON by default; the optional
rejection floor remains unset pending content/answer calibration. A
successful rerank bypasses geometric coverage selection and source-type budget
quotas, packing in relevance order and considering each alternative's own score.
Oversized fragments do not stop smaller later evidence. **Since 2026-10-15 (audit
A4)** a candidate over `retrieval_rerank_max_tokens` is scored by its best
overlapping window (every window read) instead of staying unscored and ranking
after all scored ones (111 such pairs in the development replay). Exact source identities
survive replacements. The stage cannot recover facts absent from its bounded
candidate pool, and unset rejection can still admit irrelevant content with room
in the budget.

**v3 relevance admission qualification, 2026-10-12:** five paired native reads
at exact authored first/older/corrected/historical/quiet cutoffs compare the
existing `None` floor with diagnostic -5. Generated candidates/entities/gates and
all required original user units remain unchanged; full prompts save up to 2619
tokens, including removal of three irrelevant behavioral procedure fragments.
This is local applicability, not corpus answer improvement. A historical
zero-floor counterexample would remove required content, and parent-ID losses
can also reflect unrelated or redundant sources. The research ledger therefore
marks the existing floor as a pending relevance stage with a named qualification
dependency and no invented ranges. Runtime defaults, trust/activation and model
identities stay unchanged. [Evidence and limits](PROVENANCE.md#2026-10-12--v3-chronological-windowcorrection-and-relevance-admission).

The model loads from local cache only, serializes access, leaves pairs beyond
4096 template-inclusive tokens unscored with a warning, retaining complete fallback evidence while scoring fitting pairs, computes only
last-token logits without KV caching, and offloads weights to CPU between calls.
Load/score failures warn on every call and preserve the original fusion fallback;
failed loads have a 60-second retry cooldown. No remote inference. The old
coverage and two-phase budget below describe disabled/degraded fallback behavior.

### **6.5 Post-fusion processing**

After RRF, the pipeline runs five sequential transforms:

16. **`_apply_bonuses`** (additive, applied as a multiplier score * (1 + bonus)):

- **Keyword boost** +1.0 if any prompt keyword (or its singular form via kw.rstrip('s')) appears in text.lower().

- **Length bonuses** (mutually exclusive): +1.5 if word_count \> 800, +0.5 if \> 400, -0.7 if \< 80.

- **Recency boost** (episodic only, **skipped** for Creative_&_Media turns — recent meta turns are noise for creative work — and skipped under any non-current TimeScope mode, since it points at *now*): +1.0 if the fragment's source turn is in the top-10 % most-recent of its conversation (recency_pct \< 0.10), +0.5 if top-30 %; requires total \> 20 turns.

- **Soft meta-discussion downweight** -0.45 (classifier-driven, not string matching): fires only when wants_narrative_fact (the intent set intersects NARRATIVE_FACT_INTENTS = \{Factual_Retrieval, Decision_Making\}) and the source turn's stored intent_tags intersect META_LEANING_INTENTS = \{Analysis_&_Summarization\}.

- **Clamp** bonus ∈ [`settings.retrieval_min_total_bonus`, `settings.retrieval_max_total_bonus_multiplier`] = [-0.9, 4.0] (effective multiplier range [0.1×, 5.0×]).

17. **Pre-RRF adjustments** in _rows_to_fragments (episodic rows only, applied before RRF so they influence per-leg ranking): bookmark ×1.5, complete representations without word-prefix caps, and the **T1 date stamp** — every fragment (and its degrade/abstract forms) is prefixed [YYYY-MM-DD] from the turn's timestamp. *(The time/turn-recency additive tiebreakers previously described here were dormant dead code — no leg SELECT carried `timestamp` since pre-experiment commit 616d770 — and were removed by T1 rather than silently awakened when the column returned for date-stamping.)*

18. **Sort** by score descending.

19. **`_session_diversify`** (max_per_conversation = 3): applies only to candidates that fit during final packing; the active conversation is uncapped; foreign conversations are capped at 3 each; fragments with no conversation_id (Codex, procedural) are always kept.

20. **`_deduplicate`**: SHA-256 of text, first occurrence wins (defensive second pass after RRF).

21. **`_enforce_token_budget`** (A10, fusion fallback): two-phase packing against self.max_retrieval_tokens. Phase 1 — **leg-diversity guarantee**: the highest-scoring fragment of each leg (best_per_leg[source_type]) is added first, sorted by score, while it fits. Phase 2 — **round-robin-with-slack across legs** (replaces the old flat greedy fill): each round every leg contributes its next-best fragment (highest-scoring leg first), so a fragment-rich leg (episodic emits dozens) no longer soaks the entire remainder while codex/procedural emit few — yet when other legs are sparse, exhausted legs drop out and their share flows to the rest, so the budget still fills fully. This works with the A10 codex change below (the codex leg now emits *multiple* fragments — one per anchor entity — so it has more than one fragment to contribute per round, fixing its structural under-representation).

**V3 control correction,2026-10-10:** the existing
`retrieval_leg_guarantee_enabled` flag now controls both fallback phases above;
its previous false value had no effect. Default true retains the current
strategy. False fills by descending fused score through the same admission,
representation, source-deduplication and session/cap guards. Successful reranking
keeps its relevance order with either value, never re-sorts by fused scores.
Main and wide-net callers share this seam; the token/leg-share log reports
`fusion_family_diversity`, `fusion_relevance` or `reranked_relevance`. This makes
the control testable without a default/policy retirement or measured answer win.

22. **`_strengthen_retrieved`**: for each episodic fragment, access_count += 1 and decay_score = min(1.0, decay_score + 0.15) — retrieval acts as a partial reversal of decay.

### **6.6 Cluster-scoped retrieval**

> **⚑ v3 2026-10-15 (audit A12): automatic cluster scoping is OFF** (`retrieval_auto_cluster_scope=False`). It was inert under the old mega-cluster; once clusters were meaningful (raw floor 0.55) it scoped out 19/108 gold turns of the reviewed questions. An explicit, user-chosen cluster scope still applies.

Before the legs run, _relevant_cluster_ids(prompt_embedding, classification, conversation_id, top_k=10, scope) identifies the relevant clusters: it pulls the top-30 clusters by centroid cosine similarity and re-scores each as **combined = sim + 0.3 × tag_overlap** (the count of overlapping topic tags). If the best combined score is below 0.50 it returns [] and the orchestrator falls back to global search. Otherwise it returns an **adaptive band** — every cluster scoring within 80 % of the best, capped at top_k — rather than a flat top-10: a single dominant cluster scopes tightly, several comparably-relevant clusters all stay in, and weak tails drop out instead of padding the scope to a fixed count. **C5 deleted the third term:** scoring used to add `0.15 × name_sim` against a *freshly embedded* name + description per row, costing up to 30 model forward passes on the synchronous hot path for a signal the centroid already encodes. **Scope (G29, 2026-07-28):** the cluster query resolves its conversation filter through the shared `_conv_scope_filter`, so a project-scoped request ranks only that project's clusters — it previously hand-rolled `if conversation_id`, which under project scope (conv_id None, ids in `scope["conversation_ids"]`) emitted no filter and ranked every cluster in the store. The scoped cluster IDs are injected into scope["cluster_ids"], and both episodic legs apply a filter that admits any turn linked to one of the scoped clusters **or** any turn with no cluster links yet (so unassigned turns stay retrievable). The ConfigurableOrchestrator can disable this with cluster_restrict=False.

### **6.7 Context budget and the coverage stop (C16, 2026-07-29)**

**The prompt is now MEASURED, in one unit, against the window the server actually allocated.** Before C16 five things independently decided how much context there was and none knew about the others: `derive_total_budget`, the recent-fraction ladder, `growth_cap`, a hardcoded 10-turn window limit, and the model server's own `num_ctx` — which ICE did not set until v3 G32(b). The effective budget was whichever hardcoded ladder happened to be smallest.

**Counting.** `src/memory/tokens.py` is the one answer to "how many tokens is this", using the embedder's own tokenizer (already loaded in-process). It replaced **four incompatible formulas across 21 sites** — closing G29's largest duplication cluster. Measured error of what it replaced: `words × 1.33` **overcounts plain prose by 20%** and **undercounts ICE's own `[date] User:/Assistant:` stamped format by 1.68×**, fenced Python by 1.9×, identifier-dense text by 13.9×. `estimate()` (chars/4) survives for the write path at volume and never enforces a budget. `token_count_safety_margin` covers the embedder-vs-generation-model vocabulary gap and is **calibrated from live traffic**: local native turns return `prompt_eval_count` in the terminal chunk; externally configured OpenAI-compatible turns request `stream_options.include_usage`. ICE logs the prediction against the server count when available.

**The window.** `model_registry/runtime_probe.py` reads `/api/ps` (the live runner's allocation) then `/api/show` (the GGUF ceiling) and logs `{registry, runtime_ps, gguf_max, budget_derived}` on every request, warning when the budget exceeds any visible ceiling. This is not theoretical: `tinyllama` is registered at 8,192, serves 2,048, and `derive_total_budget`'s **minimum guardrail** handed it 4,000 — a "minimum" that guarantees an overflow on any model smaller than itself. Reality now outranks the floor, and `context_generation_reserve` (2,048) comes off the top because nothing reserved room for the answer at all.

**⚠ Silent truncation was real and measured before G32(b).** An oversized prompt to `tinyllama` logged `predicted=2909 / actual=2047` — the server cut the prompt to the model's window. Truncation keeps the **newest** messages, so retrieved memory can be destroyed first. **v3 G32(b), 2026-09-24:** local foreground generation now posts to native `/api/chat`, and `ollama_send_num_ctx` defaults on. `fit` asks for the guarded prompt plus generation reserve; `max` asks for the capped known serving window. Native NDJSON is translated to client SSE; thinking remains separate from answer content; only a completed nonempty generation enters post-flight memory. External configured models retain OpenAI-compatible SSE without Ollama-native options. The earlier `/v1` shim discarded `options`, making the previous setting inert. This repair does not make the model's architectural ceiling larger: the measured 0.30.7 behavior truncated `tinyllama` at 2,048 even natively, with HTTP 200 and `done_reason: "stop"`. Reconcile predicted-vs-actual token counts and treat an over-ceiling model as a serving limitation, not proof that every native reply contained the whole prompt.

**The ledger.** `api/context_ledger.py` accounts every block — system prompt, slots, session-start, constraints, summary, bookmarks, recent turns, evidence, the user's message, chat-template overhead — in real tokens. `OVERHEAD_RESERVE = 1_800` was fiction: `VALID_SLOTS` permits 13 slots × 300 tokens (3,900 alone), the project session-start block has no cap and embeds a raw git diffstat, and the user's own message was never counted. **The question now subtracts from the memory budget, with a floor** (`context_budget_floor`) — on the turn where someone pastes 10,000 words ICE used to add its full allowance on top. Under pressure blocks are evicted **static before evidence**; **E8 constraints are exempt entirely** (user decision, 2026-07-29 — they are static in shape but they are *user preferences*, and losing one is the failure that feature exists to prevent).

**v3 repair, 2026-09-19.** The earlier ledger description overstated its
consumer: static blocks were inside the protected system message, so only recent
turns and evidence could actually be evicted. `assemble_prompt` now reports
structured incremental costs, including envelopes and the evidence acknowledgement.
`assemble_budgeted_prompt` reassembles and remeasures after optional-block removal;
all six optional blocks are reachable, with static blocks first. Required project
constraints are fetched separately on every request, including within a sitting.
Known required overflow returns HTTP400 before generation/graph usage; unknown
capacity warns that fit is unmeasured. Generation reserve is not silently halved.
Counts and graph usage describe final survivors. These remain ICE tokenizer counts
with a margin, not guaranteed exact counts for every future cloud tokenizer.
Bookmarks use complete source-supported turn representations and source timestamps,
never unchecked summaries or500-word prefixes; whole-block budget eviction applies.


**The recent-turns window is bounded by the SITTING, not by a count.** It is *continuity*, not evidence, so it is never relevance-filtered — but its natural edge is the session (C6's `session_id`, written by all three ingest paths and indexed since C6; **this is its first reader in retrieval**). A new sitting brings **one bridge turn** from the previous one, because a 30-minute clock gap is not a meaning boundary. Three bugs died with the rewrite: selection ran **oldest-first with a `break`**, so one fat old turn discarded every newer turn *including the one just sent*; `max_count=10` was hardcoded and no caller ever overrode it; and the query had **none** of the filters every retrieval leg has (private, `is_document`, promoted pastes, non-chat conversations) — so a >2,000-word turn the vector leg excludes *for being too big* walked straight in. A turn over `recent_window_max_turn_frac` of the window degrades through C1/C3's summary→abstract chain instead of being cut mid-sentence.

**The coverage stop — "is this enough?", asked of the question.** `retrieval/coverage.py` replaces fill-to-cap. The question is a vector, every candidate is a vector; take the candidate covering most of what the question still needs, **subtract what it covered**, repeat, and stop when nothing left adds anything or the cumulative-coverage curve bends. Three properties follow without special cases: redundancy is caught **without words** (a restatement points along the direction just subtracted, so the same fact phrased differently is still caught); the mature-store case resolves correctly (59 restatements collapse; 59 turns covering different aspects are all kept — the distinction that actually matters); and the eight legs become comparable under one geometry, so RRF returns to producing candidates rather than ranking across legs it cannot compare. Vectors are **fetched, never encoded at request time**. Two arms guard it: a **set-level floor** (coverage measures *direction*, never *quality*, so it alone cannot say "there is nothing here") and a **knee on the coverage curve** with a prominence gate, because a knee detector on a flat curve is a random truncator. Rejected on the way, and recorded so it is not re-proposed: a per-fragment score floor (inert by construction — raw RRF spans ~1.3× from rank 1 to 20) and a **word-overlap novelty check** (a bet on writing convention, which the standing rule forbids). `_collapse_provenance` runs first and is the only arm that provably cannot lose information: a chunk and its parent turn share `source_batch_id`, and `_deduplicate` could never catch that because it hashes exact strings and a chunk is a substring.

**`growth_cap` still stands, raised (Z2 F25, 2026-11-02).** A new chat now starts at **8,000** memory tokens (was 2,000) and the brackets are continuous (the old ladder stepped back at turn 30). In Z2 it bound on B's checkpoints under 500 turns (71 of 208 asks) and on all of C's (325 turns) — Z2's budgets equal the old cap there, so R7 measures the raised one — and every cross-chat read (LongMemEval, a new chat asking about old ones) ran at 2,000; refilling S12's saved ranked lists put all answer turns in front of the model on 17 of the 33 wrong answers instead of 5. In the same change the **three-pieces-per-other-chat** diversity limit (`retrieval_max_per_conversation`) went to no limit by default (code kept): in a new chat every memory is another chat's. Coverage and the set floor still ship **off**; removing the cap outright stays tied to them. Leftover budget remains **intentionally unused** — the lever that keeps ICE cheaper than a vector-only baseline. ⚠ **That lever is not currently winning:** Exp 2's "−25% tokens" is one pathological conversation; excluding it, ICE costs **+6.6% more** for +0.01 score, and the ruler used for that comparison favoured ICE (see §6.7's counting note). Z2 decides whether that is fixed or restated.

**`leg` on every fragment — attribution, never entitlement.** Eight retrieval mechanisms report as five `source_type`s, so no experiment could say whether BM25, vector search or chunk retrieval did the episodic work. Fragments now carry the specific leg *alongside* the rollup. ⚠ The leg-diversity guarantee still keys on `source_type` **on purpose**: re-keying it on `leg` would hand cold storage and the wide net guaranteed slots they do not have, as a side effect of a measurement change. Conditional legs stay bounded by their own firing conditions.

**The recent-window fraction and its ladder** (0.3 <10 turns, 0.2 <50/<200, 0.15 else; density and intent/topic shifts; clamped to [0.05, 0.85]) still computes `recent_budget`, and the ConfigurableOrchestrator with `dynamic_budget=False` still reverts to fixed 8000/4000 for ablations.

**G29 (v3, 2026-09-23):** `memory/recent_window.py` is the single settings-backed base ladder and overhead estimate. B2 uses it for the pre-retrieval memory-pressure prior and the C4 summary job uses it for its model-agnostic row-creation gate. Retrieval starts from that same base but still applies turn-density and classifier-label adjustments before assigning its actual recent budget. A settings sweep now reaches each reader; the base estimate is deliberately not a claim that it always equals the request-adjusted retrieval allocation.

### **6.8 Wide-net fallback**

**C15 (2026-07):** retrieve() short-circuits to _wide_net_fallback when **both per-head confidences are weak** — _head_confidences splits the topic and intent maxima out of raw_probs (the old trigger used max over all 25 probs, which whichever peaked head dominated; DI3 fast-path results fall back to their explicitly-set max_confidence) — a full warm vector scan plus a bounded cold leg fused with RRF (α = 1.0 for each fallback leg), post-processed identically, and truncated to a **dynamic ceiling of max(1 500, 0.3 × max_retrieval_tokens)** (was hardcoded 2 000) — still much tighter than the normal budget, to keep the response focused when the system is genuinely unsure what the user wants. **Scope honored (C6/G16, 2026-07):** the wide net widens *ranking*, not *visibility* — previously it ignored scope entirely (searched every conversation, called _codex_graph unscoped, always included RAG), which leaked project- and incognito-scoped memory exactly when the classifier was least sure. Now it applies the same rules as the normal legs: a scope conversation_id restricts the scan, global scans exclude is_private rows, _codex_graph receives the scope (and since C12 there is no RAG leg left to skip). **The cluster filter was still missing until C6/G29 (2026-07-28)** — it built every sibling filter and had *no* cluster predicate, so a cluster-scoped conversation that tripped the wide net saw every cluster in the store: widened *visibility*, which the paragraph above says is exactly what it must not do. It now carries the same predicate (and the C6 exclusion filters) as the other three episodic legs. **TimeScope honored too (T3):** the wide net applies the same window / archived-visibility / decay-floor rules and re-anchored recency as the normal legs; it offers the same bounded query-relevant cold leg as normal retrieval, with restoration deferred until admitted exposure.

### **6.10 Privacy & scope semantics (G16 incognito, C6 scope resolution)**

**One resolver, both request paths (C6, 2026-07-28).** `services/scoping.py::resolve_retrieval_scope(db, conv)` is the single place a conversation row becomes a retrieval scope dict. Both `chat_completions` and `retrieval_svc.context_for` (the MCP `ice_context` pull) call it. They used to build the dict separately and the copies had **drifted**: the service path reproduced only the *project* arm, so an `ice_context` pull inside an incognito conversation missed the isolation flags and ran the RAG and procedural legs against global memory (the RAG leg has since been deleted, C12; the procedural half of that bug was real and is fixed).

**G29 explicit-pull parity (2026-09-23).** The caller's conversation ID is an
identity for classifier history, B2 pressure, own summaries and recency; it is
not automatically a conversation filter. An `auto` conversation resolves to an
open non-private scope in both chat and `ice_context`. Previously the pull kept
the caller's ID inside `scope`, so it searched only that conversation. None,
manual and project modes still resolve their intended closed scopes, and an
unknown conversation ID remains closed. `conversation_pressure` supplies the
same warm-turn count/approximate token pressure to chat and explicit pulls;
`/search` passes its conversation ID through this seam. The explicit pull
continues to orchestrate even when B2 reports `retrieve=false`.

**The vocabulary is closed.** `scoping.VALID_SCOPE_TYPES = (none, auto, project, manual, chat, all)`, enforced by `set_scope` at every surface (REST, MCP, `/scope`). Before C6 any string was stored verbatim and every unrecognised one retrieved exactly like `auto` — a scope that silently means something else is a privacy surface, not a convenience.

**What a person chooses (`services/chat_memory.py`, `GET/PUT /chats/{id}/memory`, 2026-12-23).** `uses`: everything, project, chosen, this_chat, private; stored as `all` (or `auto` outside a project), `auto`, `manual`, `chat`, `none`. Only what is sent changes; a choice may come before the chat's first message, which makes the chat. `other_chats_now` counts the chats it can use at that moment. A new chat starts as the setting `new_chats_use` says.

- **`look_in`** (chat request, `/memory/recall`): chats named for one message. Scope = this chat and those, replacing every other rule for that message, and the memory decision is not asked. A private chat cannot be named.
- **Kept apart** (`scoping.kept_apart`): `conversations.used_elsewhere = false` (migration `b7d2f4a96c13`), or a project whose `settings.kept_apart` is true. Taken out of every open or project scope, of pulls that name no chat, and of recent turns; a chat picked by hand is read even so.
- **Projects without a folder** group chats only: no code map, not polled. `DELETE /projects/{p}` keeps the chats and the folder; tasks, decisions, notes, code map and ICE's own commit hook go.
- **Subjects** are clusters inside one chat (`GET /chats/subjects`) or topics across chats (`/topics`, §11.9). Picked by hand they are the whole scope, together with the chat itself (`cluster_own`, since 2026-12-26): an exchange not yet sorted no longer comes along. When clusters merge, the choice follows (`rebase_cold_members`).
- **Private means private:** the person's global notes no longer enter a private chat; only the chat's own do.

**Precedence, most explicit first:**

- **none (incognito, "store private + read nothing")** — the turn is stored with `is_private = TRUE` and the scope carries `{conversation_id, isolated, incognito}`: episodic legs search only the conversation itself (an explicitly conv-scoped query is the *only* door to private rows), codex resolves the A5 `isolated` empty set, and the user-global procedural leg is skipped. Exclusions are moot here — it already reads only itself.
- **manual (C6)** — the user chose the scope, and that choice **wins over the automatic picker**. A **closed** conversation set: this conversation + `included_conversation_ids`, nothing else. An explicitly chosen cluster set is marked `cluster_ids_explicit`, which stops the orchestrator's `_relevant_cluster_ids` from overwriting it (before C6 it overwrote unconditionally, so a hand-picked set only survived when the automatic picker happened to return nothing — the user's choice was effectively a fallback for the machine's). A *manual* conversation that is also project-attached keeps its `project_id` — the code graph and project conventions are not conversations, and detaching is a separate act — but the project no longer chooses its conversation set.
- **project attachment (E1/D11)** — the project's conversations' batch set ∪ its code-graph allowance.
- **chat** — this conversation alone, also in a project (+ its enabled documents). `project` on an unattached conversation, its old name, is the same.
- **all** — as `auto`, also in a project, whose notes, limits and code still come along.
- **auto** — global retrieval, but the episodic legs carry an `is_private = FALSE` visibility invariant so incognito turns are never surfaced.

**Exclusion — "keep this memory, stop retrieving it" (C6).** The middle ground that never existed between C6's add-to-scope and C10's delete-forever: an abandoned project you may return to should stop surfacing without being destroyed. Three `ARRAY(UUID)` columns on `conversations` (`included_conversation_ids`, `excluded_conversation_ids`, `excluded_cluster_ids`; migration `a1f6b8d94c22`), honored in **every** scope mode so an exclusion carries no hidden precondition. Two mechanisms, because one cannot cover both cases:

- **Episodic legs** take a negative filter (`_exclusion_filters` → `conversation_id <> ALL(:ids)` plus a `NOT EXISTS` over `episodic_cluster_links`), applied to BM25 (both queries), vector, chunks, cold (conversation arm only — cold rows have no cluster links), the wide net, and the empty-window era probe.
- **Codex and procedural** take a **deny set** (`_resolve_exclusion_sets` → `_denied_batch_ids` / `_denied_entity_ids`), because an allow-list cannot express "everything except X" under `auto`, where the graph is deliberately unscoped (`allowed = None` = everything). Granularity is the batch, since every non-episodic store records provenance as a batch. An **entity** is denied only when *every* `codex_event` evidencing it comes from an excluded conversation (NULL `batch_source` counts as outside evidence — unproven provenance keeps an entity visible rather than hiding memory the user never excluded); a **procedural pattern** only when *all* its source batches are. Partial overlap survives: a habit seen in ten conversations is still evidenced by the nine you did not exclude.

**Documents are opt-in on top of all of this (C12, 2026-07-28).** `_apply_document_visibility` runs at the end of the resolver (never under `none`, which refuses documents outright) and expresses document visibility in exactly the vocabulary above — enabled document conversations are *added* to a closed `conversation_ids` set, and un-enabled ones are *added* to `exclude_conversation_ids` under `auto`. It also sets **`exclude_knowledge_conversation_ids`**, the deny-set source `_resolve_exclusion_sets` prefers when present (absent ⇒ it falls back to the text exclusion, so every C6-only path is byte-identical): the two diverge only for a document whose knowledge has been *promoted*, which stays out of the text and stays in the graph. See §14.2/§14.3.

**⚠ A scope that resolves to NOTHING means nothing, not everything (G37, 2026-08-09).** `_codex_scope_sets` used to end with `if pid is None and not batch_ids: return None, None` — UNSCOPED. A conversation has no stored turns *before its first turn*, so the codex leg served the whole store on turn one of every manually-scoped conversation; exclusions reached the same branch by emptying a closed set. The deny sets held throughout (forbidden material never came back), but the closed set stopped being closed. This is the rule C6 wrote for `_conv_scope_filter` — "an empty set must match nothing" — arriving at the codex and procedural legs, and it is the same fix the `pid` test above applied to project attachments long ago. **The discriminator is key PRESENCE, not truthiness:** a scope that names no conversations at all (cluster-only, timescope-only, exclusion-only, `auto`) restricts nothing and stays unscoped, which is what keeps ordinary traffic working — `_apply_document_visibility` only *extends* an existing `conversation_ids` and never introduces the key under `auto`.

**⚠ A resolver that FAILS must not widen (G36, 2026-08-09).** Both codex-side resolvers used to fail open. `_codex_scope_sets` returned `(None, None)` on any exception — and `None` there means UNSCOPED, not "no scope", so failing to resolve the scope the caller asked for handed the leg the whole graph. `_resolve_exclusion_sets` was the mirror: it cleared the deny sets, and the graph then served precisely the conversations the user had excluded. Neither said a word. Both now **fail closed** — empty sets, the same value the `isolated` branch returns, so every downstream admission point handles it unchanged — and both emit `retrieval_leg_failed`. Neither is reachable without a scope (the no-scope and no-exclusions cases return earlier), so `auto` traffic is untouched. Pinned two-sided in `tests/test_retrieval_failopen.py`.

**Write-side (unchanged).** Private turns keep their per-turn post-flight evaluation but **never feed the shared stores**: post_flight skips codex/procedural extraction, and clustering, batch summarisation, and reflection all exclude `is_private` rows. Changing a conversation's scope through PUT /user-control/conversations/{id}/scope propagates the flag to its episodic rows in both directions (none→other clears it, other→none sets it). Every id-set parameter on `set_scope` is `None` = leave unchanged, `[]` = clear (C6 — `cluster_ids` used to *wipe* on `None`, which is the only reason `/scope` re-sent the current value on every call).

**`custom_filter` is gone (C6).** It was v1's definition of `manual` scope — a user-authored SQL `WHERE` fragment appended to every episodic query, with an allowlist validator that was never written. It was never read by retrieval, and it contradicts the `manual` above. Dropped in `a1f6b8d94c22`; see CLEANUP.md.

### **6.9 Feature Toggling for Ablation Studies**

Every retrieval leg and post‑processing step can be independently enabled or disabled through a ConfigurableOrchestrator (a subclass of HybridRetrievalOrchestrator). An overrides dictionary—keyed by leg name ("bm25", "vector", "codex", "procedural", "batch_summary", etc. — "rag" was removed with the leg, C12) and post‑processing step ("rrf", "cluster_restrict", "session_diversify", "dynamic_budget", "keyword_boost", "recency_boost", "timescope")—controls whether each component participates in retrieval. The `timescope` flag (T2/T3) sets `timescope_allowed = False`, forcing every request to CURRENT mode — all temporal branches collapse to pre-Track-T behavior (the FINAL experiments' temporal ablation seam). Setting a key to False causes the corresponding leg to return an empty list or the corresponding transform to be skipped. This mechanism is used by the ablation experiments reported in the evaluation section, where features are added cumulatively from a bare vector‑only baseline to the full ICE stack, measuring the incremental contribution of each architectural addition.

**⚠ Two of these flags have been found to toggle nothing, and both corrupted a published ablation arm.** `recency_boost` rebound its own module's copy of the constants while the parent scored from the parent's (G19, 2026-08-08 — Experiment 3's `add_keyword_boost` and `full_ice` were therefore the same configuration). `hyde` was never read at all: `_on("hyde")` had no caller and this class does not override `retrieve()`, so Experiment 1's `full_ice_no_hyde` was the same configuration as `full_ice` (G36, 2026-08-09 — the flag and the method are now deleted). **The shape is the subclass mirroring parent internals, and only a run can see it — an import check cannot.** `tests/smoke/test_ablation_flags.py` pins the two known instances; G19 owns folding the mirroring away entirely, which is the real fix.


### **6.11 Time-scoped retrieval & idea evolution (Track T: T1–T4, 2026-07)**

Storage always recorded time on three layers (episodic `timestamp`, bi-temporal codex edges, the event journal), but retrieval read none of them — every query answered "now." Track T makes the stores answerable *at* a time (T1–T3) and serves how ideas *changed* over time (T4). Spec: docs/specs/T_temporal.md. The journal already gives git's semantics; Track T built only the porcelain — valid_at(T) filtering is `checkout` (T3), the timeline builder is `log` and entity_diff is `diff` (T4).

**v3 source-credit repair (2026-09-29) — superseded by CODEX_V4:** ~~timeline retrieval resolved a surviving, non-private original for each displayed edge under the current scope~~; the timeline leg is gone, and a fact's predecessor clause obeys the fact leg's own visibility query.

- **T1 — date/time grounding (v3, 2026-09-13).** `memory/time_format.py` normalizes known zones to UTC with second precision and labels unknown zones. The system prompt supplies a current UTC datetime. Episodic alternatives, chunks and recent history carry source-recorded timestamps; synthetic imports say source time unknown. Codex explicit fact lines batch-resolve source times independently of learned/recorded-validity time. Timeline ranges are labeled recorded validity and use full datetime precision. Summary labels identify creation/update times and count toward budgets. Cold timestamp provenance is preserved when available; legacy missing provenance stays unknown. Linked graph claims carry source timestamps. These timestamps do not assert real event dates or repair out-of-order validity inference.

**v3 query-date axis (2026-10-09).** `TimeScope.axis` separates
`source_record`, `event` and `unknown`. Deterministic detection resolves a
calendar expression with axis unknown; it cannot classify its semantic role.
Explicit constructors and legacy serialized scopes retain source_record behavior.
Only that axis permits recording-time/knowledge-validity windows, target-date
recency, timeline cropping, procedural-observation overlap and empty-source-window
claims. Event/unknown axes retain the requested dates as question conditions and
source date labels while searching meaning across recording dates, within the
existing candidate/prompt caps. Non-current historical/archived visibility stays.
Unknown-axis cold retrieval is still candidate-capped; graph navigation remains
live, with originals/history separate. No model call, extra resident weights,
event-date extraction or validity migration is introduced. Chat/replay receipts
include the axis. The source-clock mechanics below apply only to that explicit
axis; current defaults are unchanged. Warm/cold/final-preparation controls recover
retrospective evidence, not independent temporal answer accuracy. See
`V3_POST_RESEED_REPAIR.md` §2.1f.

- **T2 — TimeScope detection** (`retrieval/timescope.py`, pure, \<1 ms, LLM-free). `detect_timescope` scans a code-stripped prompt against an expression grammar (absolute dates/months/quarters/halves/seasons/years, relatives like "two years ago"/"last summer", open ranges since/before/between, number-words) plus evolution cues ("how did X evolve", "originally", "over time"). **Joint gate** (A4's lesson): a resolvable expression alone never flips the mode — it must co-occur with a recall-shaped prompt (question mark / interrogative opener / p_ltm ≥ 0.5). Four modes: `current` (default; no date window), `as_of` (point-in-time window), `range` (flat window), `evolution` (history request, window optional). Guards: future windows → current; vague pasts ("a while back") are never resolved into invented windows; windows are padded per granularity (settings `timescope_pad_*`) and clamped to now. The result travels as `scope["timescope"]` (D1 — zero signature churn); main.py logs `timescope_detected`; a non-current mode adds `ltm_bump_timescope` (+3.0 log-odds) to the B2 memory decision — a decisive bump, never a hard override. Kill switch: `timescope_enabled` forces current date semantics; cold availability has its separate ablation.

- **T3 — time-scoped reads.** Under `as_of`/`range`, every episodic leg gains `timestamp >= t0 AND timestamp < t1`; the `is_archived = false` filter and the 0.2 decay floor drop under any non-current mode (D10: "archived" means not-relevant-to-*now* — exactly what a time query is not asking). **Mode-aware recency (D9):** the C8 in-score factor becomes `EXP(-ABS(timestamp - center)/τ)` with a movable origin — current: center=now (numerically identical to the old formula for past rows); as_of: center=window midpoint, boost applies even to creative (target-proximity, not freshness), τ widens with the window; range/evolution: flat. A11's codex edge-recency re-anchors to |T − valid_from| the same way. **Codex valid_at(T) (D4):** the four `valid_until IS NULL` read sites became `_edge_valid_filters()` — under a window, `valid_from <= T AND (valid_until IS NULL OR valid_until > T)` with T = window end ("state as of then" = everything established *by* then); evolution mode deliberately navigates the *current* graph (D5 — dead-edge walking makes incoherent neighborhoods; history is T4's timeline builder). Procedural patterns filter on observation-span overlap; post-fusion now-bonuses are gated off. **Cold second chance (D-U1, user decision):** cold hits that survive the budget are resurrected into episodic_memory at their ORIGINAL timestamp with decay = `timescope_probation_score` (0.12, just above the 0.1 archive line) — unengaged, decay re-archives them within days; engaged, write-on-read strengthening saves them; never restored at full strength. Legacy cold rows (NULL conversation_id, pre-migration) are cite-only. **Honest emptiness:** a windowed query with no episodic matches appends a `[Memory note]` naming the window (and the nearest eras from an unwindowed probe) — never silently widens. The probe drops the **window**, never the **scope**: it runs through `_conv_scope_filter` like every other episodic read (G29, 2026-07-28 — it hand-rolled `if conv_id` until then, so a project-scoped question was told about other projects' eras). **Decay fixes (D11/D12):** the archived-freeze bug is fixed (archived rows kept `is_archived = FALSE` filters on the decay UPDATEs, freezing them at ~0.1 forever — cold storage was unreachable); archived rows now keep decaying, a symmetric un-archive clause restores strengthen-driven recoveries, and the cold move carries conversation_id/is_private/batch_id (migration e5b8c2d4a917, which also added the timestamp and (source,valid) indexes).

- **T4 — evolution surfacing, over facts since CODEX_V4 (2026-10-16)** (`retrieval/evolution.py` — DB-reading, no LLM, no REST endpoints by design). **History is replacement, never deletion:** an entity's history is its REPLACED facts (`superseded_by` set by D6), each naming its successor; a fact expired by `/forget` or conversation deletion is never history, and a fact whose sources were all deleted is never shown anywhere (`facts.has_source`). Functions: `entity_diff(db, entity, t0, t1)` → `{added, expired, retracted}` (facts first stated in the window; facts that stopped being current in it, with the replacing sentence; `retracted` stays in the shape and is empty — negation lives in the sentence), and `log_description_update(...)` — the **D13 never-overwrite journal** for the one mutable entity field. `services/graph.entity_timeline` lists replaced facts (`facts.entity_facts(current=False)`). **In retrieval** there is no timeline fragment any more: a current fact renders its newest visible replaced predecessor inline (§4.3). Evolution mode still **era-stratifies the vector leg** (_stratify_by_era): the candidate pool widens to LIMIT 300 (no window, flat recency), is sorted by timestamp, cut into evolution_era_buckets (4) equal-count buckets, and each bucket keeps its top evolution_per_era (3) by score. (The v2/v3 edge timeline — `history_exists`, `build_entity_timeline`, the 0.9× timeline leg — is described in `docs/outdated/ICE_Architecture_section4_codex_v2_v3.md`.)

**V3 archival and probation reach, 2026-10-09.** Warm original readers also remove the current-only archive exclusion and 0.2 hard decay floor: the former floor made a newly restored 0.12 probation source disappear on its next ordinary query. BM25/vector/chunks/wide-net keep their candidate caps, positive-score requirement, decay-dependent ranking, source/recording-date constraints and global reranker. Graph validity/confidence and all decay/activation/retirement/reinforcement policies are unchanged. Archival changes priority and storage rather than source truth. Warm-vector controls remain physical-warm only, now including archived/probation rows.

**V3 undated cold recall, 2026-10-09.** The dated-only cold restriction above is
superseded: ordinary and undated-evolution memory searches offer query-relevant
cold originals under `timescope_cold_limit` (5), in both normal and wide-net
paths. A vector or lexical terms are required without an explicit source-clock
window. Lexical-only search cannot admit unrelated rows merely because they
have a stored vector. Shared scopes/privacy, original dates/representations,
global reranking and the episodic packing lane apply; no guaranteed cold slots.
Explicit source-record windows remain strict. A `cold` ablation omits the leg;
turning off temporal parsing alone leaves ordinary cold recall available.
Warm-vector/recent-only campaign controls explicitly disable the method.
Production preparation credits only evidence surviving final assembly; direct
normal/wide retrieval may credit its selected survivors when exposure is not
deferred. Write-off reads cannot restore rows, and exposure never corroborates
a graph assertion. The subsequent warm-eligibility revision above addresses probation reach;
full scheduled lifecycle/retention and answer utility remain unqualified.

### **6.12 When a leg fails (G36, 2026-08-09)**

Thirty-one `except` handlers guard the retrieval path, and twenty-two of them caught, rolled back and returned `[]` **in silence**. A leg whose SQL had been broken by a schema change or a bad bind therefore reported *"no memory found"*, and nothing anywhere disagreed — invisible on an empty store, and indistinguishable from "memory didn't have it" on a populated one. This is not hypothetical: `_procedural_lookup` sat dead exactly that way from the psycopg3 move (`vector <=> double precision[]`) until C9 removed the intent whitelist that was hiding it.

All of them now go through **one helper, `_leg_degraded(leg, err)`**, emitting **one event — `retrieval_leg_failed` — with the leg as a field** (`bm25.fallback`, `codex.reinforce`, `scope.exclusions`, …). The nine handlers that already logged were folded in too: "did any leg fail on this request?" is not a question thirty-one separate event names can answer. It logs on **every** swallow rather than first-occurrence-only, because the rate is the signal; the measured baseline before it shipped was **zero across 476 checks in fifteen seeded suites**, so a line means something. The one aggregate is `coverage.vector_parse[n/total]`, where an unparseable vector is a shape problem that would hit every row.

**The rollback is conditional, and that is the substance of the change.** After a *database* error Postgres refuses every later statement in the transaction, so rolling back is mandatory — without it one broken leg takes the remaining legs *and* the post-flight write on the same request session with it. After a *Python* error the transaction is intact, and rolling back anyway expires the whole identity map of a session `main.py` keeps using for the rest of the request. So the helper rolls back for `SQLAlchemyError` and leaves the transaction alone otherwise: strictly narrower than the previous unconditional rollback, never wider.

## **7. Prompt Assembly**

The Prompt Assembler (api/prompt_assembler.py) concatenates the retrieved fragments with persistent memory slots, recent turns, and the live user message into a list of chat-completion messages. Its ordering is deliberately **stable-prefix** to maximise KV-cache reuse across consecutive turns.

### **7.1 Stable-prefix ordering**

assemble_prompt returns messages in this exact order:

23. **System message** — a fixed ~180-word instruction block opening with `Current date and time (UTC): <ISO datetime>` (T1 — the anchor that makes fragment date stamps resolvable), then role of history vs the live question, step-by-step reasoning, fact-change tracking, the fragment-dating explanation ([YYYY-MM-DD] prefixes, `(since YYYY-MM)` facts, [Timeline: …] history blocks — live since T4), and specificity (plus, with `memory_use_instruction="relevance"`, on since 2026-12-23 and off in the evaluated system, one sentence: use memory only where it bears on the message, and say a thing was not discussed rather than guess. In the paper's parts test it changed accuracy by +0.3 points [-3.5, +4.2]; with the answer truly absent, Qwen3.6-35B made one up in 4 of 19 questions instead of 9) — with an inline === PERSISTENT CONTEXT === block rendering the active slots in tier order (C9 D6: global [SLOT_NAME], then the attached project's [PROJECT · NAME], then this conversation's [CONVERSATION · NAME]), then === PROJECT SESSION START === when the turn opens a coding sitting (E4), then === CONVERSATION SUMMARY === (only with `conversation_notes_enabled`, off since the Z3 freeze) when the conversation has outgrown the sliding window (C4 D3a — the evolving summary from §8.13, stamped "(as of N turns ago)" when the burst is behind). (The date prefix changes at most once a day, so the stable-prefix KV-cache property survives.)

24. **Recent turns** — alternating user/assistant pairs from get_recent_turns(db, conv_id, max_tokens=max_recent_tokens, max_count=10).

25. **Retrieved-context block** — a single user message with header === RETRIEVED CONTEXT === (optionally (clusters: Cluster A, Cluster B, …) when scope["cluster_ids"] is populated), then "\\n\\n".join(f.text for f in retrieved_fragments).

26. **Acknowledgment** — a single assistant message: "Understood — I have the background context. What would you like to know?" — a deliberate boundary marker so the model treats the *final* user message as the live question rather than another history turn.

27. **Live user question** — the actual prompt to answer.

Because the system message, slots, and most of the recent-turns prefix change slowly (only the recent window slides), most of the prefix K/V tensors are reusable across consecutive requests.

### **7.2 Per-component rendering**

- **System message + slots** — only slots with is_active AND content are rendered; tier filtering happens here (project slots only when scope["project_id"] matches, conversation slots only for this conversation — a foreign project's slots never render); no per-slot token cap inside assemble_prompt (G14's 300-token cap is enforced at write time in the slots service, §3.5). The C4 block is computed only when `total_tokens > recent_window_tokens`; it selects complete relevant independent notes against the current question within `conversation_note_prompt_tokens` (650 by default), then the final assembler still checks the whole prompt budget. On overflow it removes the least relevant whole note and reassembles before dropping the block. A too-large complete-source note is omitted rather than cut. Existing valid roots without an index temporarily fall back to the complete aggregate.

- **Recent turns** — per-turn word caps are dynamic: 80 words when max_tokens ≤ 1000, 150 when ≤ 3000, else min(500, max(100, max_tokens // max(1, len(turns)) // 2)). Each turn is split into user/assistant parts by parsing the literal "User: " / "\\n\\nAssistant: " markers in raw_text; parts exceeding the cap are trimmed with _trim_words (appends …). Greedy fill until tokens_used + next_pair_tokens \> max_tokens.

- **Retrieved-context block** — fragments are passed in already budgeted by the orchestrator's _enforce_token_budget; the assembler just joins them with \\n\\n.

### **7.3 Emotional / creative bypass**

There is no separate emotional/creative branch inside assemble_prompt. The bypass is **upstream**, in the classification and retrieval layers: creative turns force Long_Term_Memory (§2.4), skip the recency boost (§6.5), and add +0.3 to the Codex leg weight (§6.3); emotional turns shift the token-budget fraction toward the recent window (§6.7). The assembler renders whatever the orchestrator decided.

### **7.4 Token budget enforcement during assembly**

ICE v3 uses two budget layers. The orchestrator first selects fragments under
`max_retrieval_tokens` (§6.5). Shared `prompt_budget.assemble_budgeted_prompt`
then builds the actual messages and accounts for every block with `ContextLedger`,
using the serving window, configured generation reserve and tokenizer safety
margin. Conversation notes have whole-note alternatives. After each replacement
or eviction, assembly rebuilds the visible evidence and its artifact ledger.
The former fixed4096 word-count loop described here is no longer current code.

The default optional-block eviction order is session-start context, slots,
bookmarks, conversation summary, recent turns, then retrieved evidence. User
constraints, the current question and essential system instruction remain.
If removing all optional blocks cannot make the prompt fit, the final ledger
still reports the overflow; an unknown serving window warns that fit is unmeasured.

The approved source-covered graph repair collects complete original role units,
actual original IDs and rendered entity names while building graph quotations.
It binds coverage to the exact graph-body hash. Final assembly omits that graph
fragment only when every required unit occurs in a retained complete original
from the same row. Unique names/notes/types/dates, legacy relations and incomplete
coverage retain the graph. This decision is recomputed on each rebuild, so note
replacement or source eviction cannot leave stale suppression. Retrieval ranking,
trust and stored facts are unchanged.18 permanent controls and three actual
installed-component reads qualify this packing step; the two graph-producing
prompts save181/280 tokens with identical complete originals. These authored
checks do not establish representative answer-quality or component-value gains.


## **8. Background Maintenance Runtime**

**Reworked 2026-07-11 (roadmap C7): Celery + Redis are gone.** ICE's long-term-memory consolidation runs **in-process** inside the core app: `src/workers/runtime.py` defines a `MaintenanceRuntime` (one asyncio tick task, ~60 s + 0–15 s jitter) started by `src/api/core.py::create_core()` from the FastAPI lifespan — the same HTTP-free factory E7's headless `ice-mcp` boot calls (§11.3; `create_core` is lease-checked both directions since E7). Postgres is the only external service left. The workers themselves are now **plain callables** (the `@app.task` wrappers and per-task `self.retry` scaffolding were deleted; names and signatures kept — D1's maintenance agent and the FINAL harness are built against them), executed via `asyncio.to_thread` under two lane semaphores: **gpu(1)** for registered model-using jobs and **cpu(2)** for the remaining jobs. Both clustering jobs and long-turn chunk catch-up use the GPU lane since2026-09-27; this lane is not a global residency budget for request-time models.

**v3 background output contract, 2026-09-20.** Foreground `model_used` is
provenance rather than a model override in turn summarization and procedural
extraction. Both use the configured background factory; its unpinned fallback
still warns. `completion_text.complete_text` requires nonempty text and explicit
`finish_reason=stop` for turn, rolling, batch and procedural generation. A partial
response cannot advance batch coverage or a rolling checkpoint. Turn-summary
failure logs and retains raw; runtime `JobYielded` propagates rather than being
recorded as completed summarization. Its timeout follows the configured output
budget. This is output integrity, not semantic qualification of rolling summaries.

### **8.1 Runtime infrastructure: triggers, ledger, idle gating**

**Three trigger classes replace beat:** (a) **event** — `runtime.enqueue(job_name, **kwargs)`: turn stored → the post-flight chain; (b) **overdue** — each tick, if the app is idle, the runtime compares the `maintenance_ledger` table against `settings.maintenance_intervals` and runs anything overdue, longest-overdue first (this is what keeps an always-open app maintained *and* what catches up after downtime); (c) **work-unit** — `notify_work_unit(kind, **ctx)` with `"session_gap"` wired (fired from `store_turn_async` when `resolve_session_id` opens a new sitting: enqueues per-conversation cluster freshening and an immediate overdue pass) and — since the E-coding core (2026-07-18) — `"commit"`: `create_core()` registers `reconciler.make_commit_handler` via `register_work_unit_handler` (the C7-reserved seam, zero runtime changes), which enqueues the `project_reconcile` cpu-lane job (§12.3). `"task_done"` remains reserved.

**Schedule state is the `maintenance_ledger` table** (job_name PK, last_started, last_finished, last_status, last_error, runs) — it survives restarts, feeds the overdue computation, doubles as an optimistic **claim lease** (an `UPDATE … WHERE last_started < now − 2×interval` lock, so an accidental second app instance can't double-run decay), and is the surface Track D's maintenance agent runs from (§8.9). A job that crashed mid-run (started without finished) becomes overdue again after 2× its interval. Failures retry with exponential backoff (30 s / 120 s / 480 s), then `last_status='error'`; job errors never kill the tick. **Yielding to a returning user (G4a, 2026-08-03).** Starting a job was always well gated; *continuing* was not — once a job entered `asyncio.to_thread` nothing could interrupt it, so a returning user queued behind it inside Ollama and paid the wait on their first token. Python cannot interrupt a running thread, so cancellation is **cooperative**: `yield_if_user_active()` is called at boundaries where abandoning is cheap and leaves no half-written state — `extract_triplets` per chunk, `batch_summarize` and `run_conversation_summaries` per conversation — and raises `JobYielded` when `runtime.should_yield()` is true (a generation in flight, or any activity within `settings.job_yield_grace_seconds`, default 10). That window is deliberately far tighter than the 90 s of silence required to *start* a job: starting early is merely premature, continuing while someone waits is latency they feel. **A yield is not a failure** — `JobYielded` is its own type so it cannot be swallowed by a caller's `except Exception`, and the runtime requeues the job with its attempt count untouched (ledger `last_status='yielded'`), because otherwise a chatty afternoon would exhaust the backoff and disable the job. With no runtime (scripts, tests) it is a no-op. ⚠ The idle signal still only sees traffic through the ICE proxy (`generation_started()` at `api/main.py`), so a request sent straight to Ollama leaves ICE believing the machine is idle. Every run emits `maintenance_job_started/finished` structlog events (the F5 telemetry source).

**Runtime lease & standby (E7, 2026-07-16).** A `runtime_lease` pseudo-row in the same ledger (same pattern as the `session_end_burst` stamp) marks which *process* owns maintenance: the owning runtime stamps it on start and every tick, and releases it (`last_started = NULL`) on clean stop. `create_core(start_runtime: bool | None = None)` is lease-checked by default: a fresh foreign lease (< 180 s ≈ 3 ticks) means another process — the app or an `ice-mcp` session — owns maintenance, so this core's runtime starts in **standby**: its event jobs (this process's own post-flight chains, bookmark extractions) still run, but periodic/overdue dispatch, the session-end burst, and lease stamping stay with the owner; when the owner exits and its lease goes stale, the standby **promotes itself** on the next tick (`maintenance_runtime_promoted`). Cross-process event duplication is already safe (idempotency keys + the per-job claim lease above); what the lease serializes is the *dispatcher* — at most one process runs the periodic maintenance schedule. `start_runtime=True` force-owns (recovery), `False` starts no runtime at all (tests, pure-read tools).

Cadences (`settings.maintenance_intervals`, seconds — the old beat schedule carried over, G9-aligned): cluster_assignment 1 800 · cluster_merge 10 800 · chunk_pending_documents 7 200 · write_pending_pieces 600 (exchanges saved before pieces existed, or whose own write failed) · topics 1 800 (§11.9; three minutes at a time, the rest is queued again) · decay_episodic/codex/procedural 5 400 · reflection 7 200 · batch_summarize 7 200 (switched off since the Z3 freeze: `runtime.job_switched_off`) · **conversation_summary 7 200 (switched off since the Z3 freeze) (C4, 2026-07-19 — the evolving whole-conversation summaries, §8.13; also a session-end-burst member; idempotent per covers_through so cadence passes on quiet conversations are no-ops)** · ~~compaction~~ (deleted with CODEX_V4, D11.2) · **maintenance_agent 43 200 (D1, 2026-07-17 — replaced sentinel_monitor's 1 800 entry; gpu lane, also rides the session-end burst)** · **ingest_folder 900 (C12, 2026-07-28 — the watch-folder scan that replaced the never-started drop-zone observer, §8.12)** · **project_poll 600 (E3, 2026-07-18 — the reconcile-on-commit fallback: checks registered projects for hook marker files + HEAD drift; the hook is the design, this is the ≤10-min lag path, §12.3)**. **Fine-tuning has no cadence** — it is consent-gated (D6/H5, §8.8): enough curated labels + a session end → runs only when `settings.auto_finetune` (default False), else one pending review-queue proposal.

**Decay catch-up is closed-form:** the decay callables take `cycles: int = 1`, and the runtime computes `cycles = clamp(floor((now − last_finished)/interval), 1, 96)` from the job's own ledger row at dispatch — one UPDATE applies `rate ** cycles`, so a week of downtime collapses into a single statement and cycles can never double-count runs the tick already performed.

**Idle gating is in-process truth (no hardware polling in shared mode):** the proxy signals `note_user_activity()` on request receipt and `generation_started()/generation_finished()` around the stream. `is_idle()` = no generation in flight AND quiet past `user_active_threshold_seconds` (90) — gates overdue dispatch; queued **gpu-lane event jobs** drain after `idle_burst_seconds` (120) of quiet (cpu-lane events dispatch on the next tick regardless). Both knobs are Z1-tunable. Readiness is checked again after acquiring the GPU lane: if the user returned during the wait, requeue the untouched job before claiming a run or consuming a retry. A **session-end burst** fires when a tick finds the sitting over (idle > `session_gap_minutes`) and not yet reconciled: the heavy jobs (reflection, batch_summarizer, the maintenance agent since D1, and the conversation-summary job since C4 — the quartet) run if stale for the sitting, plus the fine-tune consent check. `nvidia-smi` polling survives **only for dedicated mode** (threshold 70, result cached 10 s — §10.5); shared mode never polls hardware.

**Import replay is an event-only gpu-lane job (F10/F14, 2026-07-20, §13).** `import_replay` has no cadence: `services/ingestion.py` enqueues it, and each dispatch processes conversations for a ~10-min slice budget, then re-enqueues the next slice (`seq+1`) — so an hours-long import never starves live chat's post-flight behind it. Every resumption goes through the same `_gpu_ready(for_event=True)` gate, and mid-slice the engine pauses between turns while `generation_in_flight`. Resume after a kill rides the `import_conversations` hash ledger + per-turn idempotency keys, not the runtime.

> **v3 owned-model idle cleanup,2026-09-27.** A genuinely empty and idle maintenance drain releases identities actually called through the local shared client, including the separate NuExtract override. Native E4B source judges share the same per-model call lock and ownership registry, so an active call cannot be unloaded by cleanup. Dedicated-server calls and unrelated host residents are excluded. `release_owned_models()` retains busy/failed identities for a later idle tick; each native unload must be followed by confirmed exact-name absence from `/api/ps` within `bg_release_timeout_seconds`. Successful cleanup is remembered, while a new native call makes it due again. The same drain invokes the existing NuNER cache release under its inference lock and resets lazy-load state. The shared encoder remains resident. `bg_release_after_drain=True` controls this mechanism. Background generation moved to native `/api/chat` on 2026-10-15 (`bg_native_transport`, `bg_keep_alive`); request source judges send native `keep_alive=-1` until the same owned idle drain. This repairs ownership and scheduling, not a global GPU budget or serialization of all foreground, embedding and reranking work.

**v3 bounded lifecycle/resource qualification,2026-10-09:** actual shared
preparation/all-ten-periodic/cold-read control preserves42 original hashes and
retrieves the same complete old source warm and cold within1944 prompttokens.
Reflection, cluster assignment and episodic cold movement occur; absent graph/
procedure candidates and below-window notes make other branches inert. Jobs use
the synchronous replay registry/cadence boundary, not async dispatch or HTTP/
stream/cloud answers. Sampled globalGPU peak16.44GiB includes both32k local
writers plus the current retrieval models. Keep existing scheduling/residency;
worst-case interactive capacity and broad semantic benefit remain unqualified.
See [measurement scope](PROVENANCE.md#2026-10-09--v3-bounded-resource-and-periodic-cold-read-profile).

### **8.2 Post-Flight Evaluator**

post_flight.evaluate_turn(batch_id, prompt, response, conversation_id, model_used) is event-driven, enqueued as the "post_flight" runtime job from store_turn_async after each turn commit (gpu lane; runtime backoff retries; idempotency key sha256(batch_id) guarding the density stage). **Reworked 2026-07 (roadmap C1).** The old is_lossless heuristic (code fence / \>500 words / ≥3 capitalized words — which fired on nearly everything) and the backwards branch that summarised the *densest* long turns into 2–3 sentences are replaced by the density pipeline in workers/turn_density.py:

- **Key-term extraction** (extract_key_terms) — the turn's MUST-PRESERVE vocabulary: named entities via **NuNER Zero** (the *background* NER tier — the code has passed `tier="background"` since A9b; this doc and the function's own docstring both said MicroNER until 2026-08-27, verified at runtime as `background_ner_loaded model=numind/NuNER_Zero`), reusing the worker's already-loaded embedder — no extra model copy; figures (numbers/dates/units), identifiers (snake_case, CamelCase, dotted paths, acronyms).

> **⚑ THE MUST-PRESERVE INSTRUCTION WAS MANUFACTURING FABRICATION (2026-08-27).** The prompt used to order *"every one of these must appear verbatim in your summary"*, with a harder retry (*"include each of them verbatim this time"*) that fired on **38 of 70** turns. A model that cannot ground a term is being told to include it anyway, so it invents context to carry it — and `summary_coverage`, a presence metric, then scores it well for having done so. Measured on `gemma4:e4b`, n=70, one changed substring: fabrication **15.7% → 2.9%**, faithful **82.9% → 95.7%**, incomplete unchanged. Both strings now ask for the terms the turn *supports* and explicitly permit omission.
> ⚠ **MODEL-COUPLED.** The identical change measured as a **loss** on `qwen3:4b-instruct` (54% → 34% faithful, incomplete 7% → 56%). Swapping the background model means re-measuring this prompt, exactly as the extraction prompt is coupled to NuExtract3 (§4.4). Protocol: `docs/specs/BG_LAYER_FIXES.md`.
> ⚠ **Expect `summary_coverage` ~0.64, not ~0.78.** That is the metric noticing the model stopped padding — coverage cannot see invention, and measured over 42 judged summaries **13 of 13 fabricated ones cleared the 0.7 gate while only 23 of 29 faithful ones did** (G75).

- **Density** (compute_entropy) — facts-per-token ∈ [0,1] from entity density, figure/identifier density, code presence, and lexical diversity — finally written to **entropy_score** (NULL since v2). lossless_flag = code ∨ creative/emotional ∨ entropy ≥ 0.35 and exempts from batch summarisation. In v3, every non-private turn reaches Codex regardless of this flag.

- **Store both, choose at read time (v3).** Long eligible turns keep complete raw text alongside a generated summary and abstract. The native prompt receives attributed original windows, requires separately cited assertions, and guides retention of supported key terms. Coverage measures term retention; it does not prove fidelity. One optional retry names omitted terms and a better complete result wins. Since the approved2026-10-11 repair, typed incomplete retry warns with finish reason, usage and traceback without frame locals, then retains the exact first candidate and attached citations/abstract. It adds no call/model/cap/prompt change. First-generation failure and unrelated errors keep their prior behavior. Current-source, NLI, coverage and reader gates still determine whether either representation is usable. `inject_raw` is a preference hint, not permanent deletion of an alternative. Emits `summary_quality` and `representation_decided`.

- **Document detection** — raw_words \> 2000 AND assistant_count \< 3 ⇒ is_document = True with raw injection — folded into the decision matrix, which also fixed the old **clobber bug** (the document branch's inject_raw=True was previously overwritten by the general assignment two lines later, so documents silently *lost* raw injection).

After the density stage (C7): it calls extract_codex(...) directly (every non-private turn), extract_procedural(...) directly (always), and — for is_document turns and all long turns (> ~600 words, C3) — run_chunk_turn(db, turn) directly (runs for private turns too, since chunk visibility is enforced through the parent join); all in the same runtime job, each stage self-idempotent so a retry completes whatever a partial failure skipped. The codex/procedural calls are skipped entirely for private turns (§6.10). The old broker-down JSONL buffer is gone (C7 D8 — see §10.3).

**§6.1a Read-time representation choice (C1, v3 repair 2026-09-12).**
`src/memory/representation.py::choose_representation` is shared by retrieval,
the recent chat window (including budget degradation), and the explicit
recent-turn service. `turn_summaries_in_reads = False` (Z2 ablation group 4's read
switch; the default since the Z3 freeze, R4/R7) returns the raw text only — no summary, no abstract. Summary eligibility requires finite coverage between
`settings.turn_summary_coverage_threshold` (default 0.7) and 1 inclusive;
NULL is unknown, not trusted. **Coverage is term retention, not faithfulness**;
each generated representation also needs its own source-current NLI verdict,
bound to source, output and verifier identity. Every matched query term must survive
compression. Exactness intents prefer raw, broad intents an eligible summary,
otherwise `inject_raw` supplies the preference. Missing eligible summaries
return full raw text; caller budgets, not a hidden 300-character prefix, fit it.
An abstract cannot inherit its summary's coverage or support. Its independent
current support verdict and matched terms govern availability, even when the
summary is ineligible. Uncertain support, unknown roles or changed source/output/
model retain raw. The retrieval budget still degrades before dropping; recent
history can explicitly truncate to its budget. These gates are implemented;
independent field/attribution/completeness and answer-quality qualification remain
open. Rolling and batch notes have their own source-bound policies (§8.8, §8.13).


### **8.3 Fact extractor (codex)**

`fact_extractor.extract_facts(batch_id)` — the post-flight chained stage under
`summary_assertion_method = "v4"` (§4.2); idempotency key `job_key("facts", batch_id)`;
private turns skipped. Reuses the turn summary's verified v4 claims when they exist,
otherwise runs the claim pass itself, then `facts.write_turn_facts` with the D6 call
(`_ask`, background model or `codex_fact_reconcile_model`) and NuNER mention links
(`_mentions`). WARNING `facts_none_written` when a turn over 50 words yields no fact.
Standalone job `facts_extract` (bookmarks). The NuExtract3 triplet extractor it replaced is
described in the outdated §4 file.

### **8.4 Procedural Extractor**

`procedural_extractor.extract_procedural(batch_id, model_used)` is called from
post-flight, with an idempotency key for the session's growth bucket. Verified
user spans produce a numbered-source proposal; at least two distinct in-range
citations are required. Same-project cosine ranking nominates at most
`procedural_match_candidates=5` descriptions. Exact identity needs no model;
other merges require complete entailment in both directions using the existing
pinned NLI on CPU. Unknown/contradictory/narrower candidates remain distinct.
The first verified equivalent wins in cosine order, so an opposing nearest
neighbor cannot hide a valid later candidate. Reserved `trigger_conditions`
metadata records exact hashes, policy and candidate verdicts, independently of
actual topic/intent triggers. Only a new resolved sitting can reinforce and
refresh observation time; rereading does neither. The former0.85 cosine knob
remains a historical pin and is inert. Description identity does not verify the
habit against its cited sources. The v3 source-semantic mechanism below is now
implemented; independent corpus precision and answer utility remain open.

The procedural retrieval leg applies project/source/deny/trigger eligibility
before similarity ordering and its unchanged five-candidate SQL cap. Foreign
projects, unallowed sources and trigger mismatches cannot consume the shortlist
before Python rejects them. Same-project conventions keep their batch-scope
exemption; partial surviving source support remains eligible, all-excluded
support does not. Missing/empty trigger labels impose no restriction; reserved
proof metadata imposes none either. Active/confidence/source-clock constraints,
Python admission checks, relevance ranking and final prompt budgets remain.

**v3 procedural source semantics, 2026-10-09.** After numbered-citation checks,
the existing E4B model reviews complete authoritative user messages against
the exact candidate using a typed native schema. Source kinds distinguish
explicit instructions, observed requests, self-reports and unsupported text.
Only positive IDs count toward insertion, independent-session reinforcement
or the ten-source activation alternative. Complete all-topic/unsupported
proposals record negative completion without a habit; native bounds/truncation/
provider uncertainty journals a diagnostic and retains retries. Originals are
unchanged. Fixed policy: batches12, estimated input8192 tokens/16384 bytes,
context32768/output2048; oversized groups split without truncating originals.

`StoreMeta` keys `procedural_review:<bucket job key>` journal proposals separately
from facts. Admitted rows hold exact pattern/source/model/prompt/policy proofs
in reserved trigger metadata; merged descriptions retain source observations
and the mutual-entailment link to the stored wording. Warm/cold original hashes,
native completion and policy must still match before strengthening. Missing
legacy proofs cannot corroborate a new pattern. Readers revalidate and render
`Explicit user instruction`, `Observed user behavior` or `Unverified stored
procedure`; kind metadata therefore reaches the actual answer prompt.
New replay receipts/report counters deduplicate bucket observations rather
than counting reads as additional supporting turns. Independent precision,
end-answer gain and retirement utility remain for qualification.

### **8.5 Decay Workers**

Three independent schedulers (§3.7), all every 5 400 s, max_retries=2, default_retry_delay=60: decay.apply_decay (episodic, access-weighted with creative floor, archive at 0.1, cold-storage move at 0.05), codex_decay.decay_codex_edges (retention decay to a 0.1 floor, without confidence demotion or temporal expiry — **conversation edges only; derived static-analysis/fact edges are decay-exempt** — the code graph is regenerated from source, not earned through use; §12.2), procedural_decay.decay_procedural_patterns (boolean deactivation after 180 days if \< 3 reinforcements).

### **8.6 Reflection Worker**

reflection.run_reflection (runtime-scheduled every 2 h + the session-end burst) runs a five-prompt cascade over the 200 most recently active conversations (each with ≥10 turns, last 200 turns, oldest-first):

28. ~~**`_synthesize_session`**~~ — **removed 2026-10-27 (branch fix-pass)**: it wrote an unverified SessionSummary row (topics, decisions, unresolved items, entities, patterns) per conversation; Z2 S8 found 8/44 (B) and 3/12 (C) faithful, and no chat prompt read it (only MCP `ice://session-start` showed it). The `session_summaries` table stays so deletion still clears old rows.

29. **Procedural crystallization is removed from reflection.** Nothing in
reflection creates or reinforces retrievable habits from uncited snippets. The session-scoped extractor above
is the procedural writer.

30. **`_refresh_conversation_slots`** (CONVERSATION_SLOTS_PROMPT, G77 2026-10-17) — over the newest turns that fit one piece (`summary_piece_tokens`; turns without speaker spans skipped and counted), one schema-constrained call returns quoted claims under `focus` (≤3) and `open` (≤5). Each claim gets the claim pass's mechanical checks (cited window exists, quote word-for-word in it, speaker said it — `summary_support.cited_premise`/`_collapse`, imported, not edited: that file is bound by `reader_adoption.py`) and an NLI verdict; only `supported` claims are kept. Focus claims are quoted only from the user's own words (schema `speaker: user`, by the authoritative spans). Open items then pass `_open_still_pending` — one call asking per item "still pending?" and "closed later?" (TRAPS 136 framing); kept only if pending and not closed, and a failed call keeps none (fail-closed). They become the conversation's `conversation_focus` / `pending_items` via `slots.write_journaled` (undoable). Output stop 1,500 tokens; one conversation's failure is isolated (`reflection_conversation_slots_failed`). Qualified 2026-10-17 (PROVENANCE): held-out 38/41 lines fit their slot (Muse), 22/56 cases write nothing. A list with no supported claim leaves its slot alone; a conversation whose newest turn was already reflected on is skipped. Replaced `_evolve_memory_slots`, which proposed GLOBAL `project_context` / `user_preferences` / `guidance` text from 200-char snippets (largest store: 107/120 proposals rewrote global `project_context` with the batch topic). User preferences come from the procedural extractor (cited, topic-scoped).

31. **~~`_detect_motifs`~~ — RETIRED (G77, 2026-10-17).** It proposed cluster names as pending `new_cluster_proposal`; approval created an EMPTY named cluster nothing filled (391 pending in the largest store). Clusters are named from their members (`cluster_labels`). Approving a legacy row is refused.

**v3 review-write parity, 2026-10-09 (historical — both producers replaced by G77):** both proposal producers used the existing
ReviewQueue ORM writer, applying UUID/pending/time defaults in both the migrated
store and ORM-created experiment schema. The former raw inserts relied on server
defaults absent from the latter. Payloads and human approval remain unchanged;
neither producer directly applies the proposed slot or cluster change.

32. **~~`_enrich_codex_entities`~~ — REMOVED (CODEX_V4 D11.1, 2026-10-16).** No model-written entity notes for conversation entities; `run_reflection` keeps an `entity_enrichment_receipt_v1` receipt (`skipped: codex_v4_facts`). An entity page is its facts plus the user's own description.

**v3 entity enrichment contract, 2026-10-09 — superseded by CODEX_V4 (`memory/entity_notes.py` deleted):**
ENRICHMENT_PROMPT/passage-prefix generator is superseded. Existing25/run and
14-day refresh policy remain. `memory/entity_notes.py` loads up to eight complete
event-linked warm/cold originals, preserves supplied roles and uses the P1
source windows/citations/pinned NLI. Typed JSON generation shares the complete
input/capacity/finish guard and900-token reserve; the optional schema is counted
conservatively for capacity without changing other note callers. Supported
accounts alone update/journal descriptions. Unknown roles, incomplete output,
invalid citations and unsupported claims preserve the previous note/originals.

Exact entity/source/candidate/model/policy proof and latest diagnostics occupy
reserved existing properties, excluded from factual payloads. Complete malformed
output remains private review data. The reader re-resolves originals before
labeling a note source-supported; changed/missing sources or descriptions and
legacy proofs remain unverified. Identical warm→cold copying retains support.
This is source fidelity, not independent world truth or completeness. Reflection
returns actual selection/attempt/status/error counts; replay/report distinguish
observed, legacy-unobserved and invalid receipts. Neither attempt count nor a
repeated entity is independent precision. Scheduling and model roles are unchanged.

### **8.7 Clustering Worker**

> **⚑ v3 2026-10-15 (audit A12):** tag/entity/session bonuses count only when raw cosine ≥ `cluster_min_raw_similarity` (0.55), in assignment and in union-find pair grouping. Without the floor, bonuses up to +0.5 carried ~0.1-similar turns over the 0.6 threshold: the development history was one cluster and the largest store's biggest cluster held 1,075/1,471 turns.

**Reworked 2026-07 (roadmap C5, "v5") — the structural fixes for Exp2's "2–3 mega-clusters + dozens of singletons," which were creation/assignment-side, not threshold-side.** The plain callables (`run_cluster_assignment(db, conversation_ids=None)` / `run_cluster_merge(db, conversation_ids=None)`) are driven directly by the maintenance runtime — cadence plus C7's session-gap freshening, which passes the new sitting's conversation id — and later by Track D's agent (the C5-era Celery wrappers were deleted with C7).

**Assignment** (run_cluster_assignment, every 30 min + session-gap, MAX_TURNS_PER_RUN = 25, oldest-first — the queue previously had LIMIT with no ORDER BY): score = centroid dot-product + tag overlap (capped 0.10 — within one conversation tags are near-uniform, so uncapped it was a constant offset) + entity overlap (background NuNER, capped 0.30) + **session affinity** (+0.10 when the turn's C6 `session_id` appears among a cluster's members — one grouped query per conversation per run; replaces v4's temporal-predecessor bonus that cost two queries per turn×cluster). Threshold 0.6. **Assignment is exclusive** — single best cluster only: v4 linked a turn to *every* cluster above threshold, and each then recomputed its mean centroid including that turn, so clusters sharing members were dragged together every run until merge glued them (the mega-cluster feedback loop). **Creation is wait-for-a-friend:** a turn matching no cluster *waits*; each run, waiting turns are pairwise-scored (embedding + entity + same-session) and grouped by union-find — a cluster is created only from ≥2 mutually-similar turns (born with two turns of evidence: better centroid, better name), while a lone turn only becomes a singleton after SINGLETON_AGE_HOURS = 24 (one-off topics are real). Waiting is retrieval-safe: the cluster-scope filter passes link-less turns. v4's name-overlap bonus is removed (whole-turn-text ∩ description with stopwords sat at its cap against every cluster — a constant, not a signal). **Naming is NER-grounded:** name/description prompts receive the entities recurring across ≥2 member turns (A2's ground-then-generate pattern), regenerated every NAME_REGEN_INTERVAL = 5 members. Private (G16) turns are excluded.

**Merge** (run_cluster_merge, **scheduled every 3 h** — it previously never ran, half of bug G10): first a **singleton re-absorption pass** (a 1-member cluster whose turn scores ≥ the assignment threshold against a sibling is folded in and deleted — the repair path for singletons already accumulated), then conservative pairwise merging (raw-centroid floor 0.82, adjusted ≥ 0.90, entity bonus capped 0.10; merging is permanent, so it stays stricter than assignment). Centroids are renormalized after every recompute (an average of unit vectors is not unit length; unnormalized centroids deflate scores as clusters grow).

**Retrieval side** (_relevant_cluster_ids, §6.6): the per-row name/description `embedder.encode` is gone (up to 30 model forward passes in the synchronous hot path for a signal redundant with the centroid), and the flat top-10 is replaced by an **adaptive band** — clusters within 80% of the best score (capped at top_k), so one dominant cluster scopes tightly instead of padding the scope to a fixed count.

**V3 logical membership, 2026-10-09:** counts, centroids, session sets, source
cast and label regeneration share real warm links plus known cold cluster IDs.
Warm-to-cold moving no longer turns a two-member cluster into a singleton or
changes its mean by dropping archived members. Merges transfer known cold
membership/primary IDs before deleting the absorbed cluster; unknown legacy
membership stays unknown. The ten-source label/cast cap does not cap counts or
centroids. Assignment/merge thresholds and cadence are unchanged. Source casts
refresh on membership changes independently of the five-member label cadence.


### **8.7b Cluster naming and description — ⛔ UNMEASURED, and one attempt to measure it was invalid**

`_create_cluster_from_members` generates BOTH a `name` and a `description` from the same members, each grounded with `_recurring_member_entities(turns)`. **Neither has a qualified real-cluster aptness rate.**

**V3 source/label repair, 2026-10-09:** generated entity names previously
supplied assignment/merge overlap. An actual SQL opposing control shows a
planted cast causes an otherwise ineligible merge. Cast now comes from a
deterministic cohort of at most ten distinct actual warm/cold originals, using
existing NuNER plus literal mention grounding. Generated labels have no merge
authority. Complete attributed member input includes short/chapter/late text;
unknown roles remain unknown. Existing E4B capacity/finish guards and typed JSON
use160/500-token name/description reserves; incomplete/invalid outputs preserve
previous labels. Accepted labels are topical metadata, not NLI-supported facts.
Worker/replay receipts distinguish admission attempts and failures from model
calls or semantic accuracy. A real two-member NuNER/E4B/SQL path produced two
complete labels; this is path validation, not corpus naming/coherence quality.

⛔ **A 2026-08-27 attempt produced a 62-76% "wrong" rate and is RETRACTED**: the harness fed the namer *five arbitrary consecutive turns* with `recurring_entities=None`, so it asked for the shared subject of turns never established to share one, without the grounding production always supplies. It measured the harness. ⇒ **G74**, and the open question underneath it is whether the defect is the naming prompt or the CLUSTERING — if members are weakly grouped, there may be no right name available. Judge cluster coherence first, then naming conditional on it.

### **8.8 Batch Summariser**

batch_summarizer.batch_summarize (§3.8, runtime-scheduled every 2 h + the session-end burst) groups eligible not-yet-summarised turns by token budget and writes source-bound batch note rows. Distinct from §8.13's conversation summaries: batch rows are frozen *ranges* of old turns; the conversation summary is one *evolving* whole-conversation object.

**Selection is age OR decay, and coverage is recorded (G11, 2026-08-08).** A turn qualifies on `decay_score < 0.3` **or** on being older than `BATCH_SUMMARY_AGE_DAYS` (30) — previously decay alone, so an old but frequently-accessed turn in a long conversation never compressed, which is precisely the case compression exists for. The predicate that makes the widening safe is the new **`episodic_memory.batch_summary_id`** marker (NULL = not yet summarised), stamped onto exactly the turns a summary covers **in the same transaction that writes it**. Before that column there was no way to express "already done": nothing excluded summarised turns while the worker's own docstring claimed otherwise, so every 2-hour pass re-ran the LLM over the same turns and appended another row, which the batch-summary retrieval leg injected as duplicates competing for the context budget. ⚠ `start_turn_index`/`end_turn_index` are **write-only** and cannot serve as coverage provenance — they are positions in whatever filtered, decay-ordered list the producing run built, and that list shifts between runs. The FK is `ON DELETE SET NULL`, so deleting a summary (C10's cascade does, per conversation) frees its turns to be summarised again rather than orphaning the reference.

**v3 cold-source generation (2026-09-23).** The writer now selects eligible
warm and cold originals through the shared deduplicated source projection.
Cold archive preserves the source's document flag and original decay score;
legacy NULL document status is not guessed safe for new compression. Known
private, document, lossless or already-covered rows remain excluded. A batch
can combine both tiers or consist entirely of cold rows. Generation uses
complete originals, then locks the physical source rows, rechecks tier,
eligibility and fingerprints, and stamps warm/cold coverage in the same
transaction as the summary. Stale-cache repair clears both tiers. Existing
valid caches with legacy unknown metadata stay readable, while a source known
to be a document invalidates a cached batch. Cold restoration preserves known
document status and still uses the separate probation decay policy.

### **8.9 Memory Maintenance Agent (D1/D2, 2026-07-17 — replaced the Sentinel Monitor)**

`maintenance_agent.run_maintenance_agent(db, llm_decider=default)` (gpu lane, overdue 12 h + the session-end burst) is the graph's self-maintenance pass — **a deterministic worklist + bounded LLM decisions, deliberately NOT a free-roaming tool loop** (a small model gets reliability from constrained choices; enums + tiers + caps are the design, not a v1 compromise). Cheap SQL **detectors** (a pluggable registry, `DETECTORS` — E1's coding-side decisions table reuses the pattern) produce typed work items; the background model decides per item from a **fixed enum** (one JSON-mode completion, temperature 0; unparseable or out-of-enum output ⇒ `unsure` ⇒ **no write**); execution goes through named callables (A6's `reconcile_conflict`, D5's `merge_entities`).

**Six detectors** (spec D3 plus E3): (1) pending `codex_reconciliation` review items — re-decided with the same complete two-source context and authority used inline; enum `expire_old`/`keep_both`/`reject_new`/`unsure`; settled items get `status="resolved"` — not "approved", the user didn't decide; still-unsure items get `item_content.agent_attempts += 1`, and ≥2 attempts ⇒ never retried); (2) **pending-edge pileup** — the sentinel's one real query ported (JOIN/HAVING shape; thresholds from its seed rule: >3 pending overlapping >2 active) → live pending edges duplicating a live active edge are expired, the active keeps the max extraction_confidence; (3) **duplicate-entity candidates** — **`merge_key`** name/alias intersection (G50: not casefold — `canonical_name` is UNIQUE and aliases mirror it, so the casefold channel found **0** collisions across 7,949 entities and the tier designed to need no judgement had never fired) ∪ embedding cosine ≥ 0.90 (pgvector, same entity_type, merged husks excluded), top 10/run. **Every candidate is then typed by `difference_kind()` before it reaches the queue** (G50, 2026-08-17): normalisation-equal ⇒ auto-merge (Tier 0); a pair differing by a **digit, spelled-out number, gender word, tense word or token permutation** ⇒ **rejected outright**, journalled as a `merge_rejected` CodexEvent and never shown to a model or a human; everything else ⇒ the LLM's one-word verdict, only `same` proposes (Tier 2). Rejections are read back so a settled pair is never re-derived. On the live store: **51 merge · 59 defer · 46 rejected** (35 digits, 5 gender, 4 tense, 1 wordnum, 1 permutation). ⚠ **Cosine does not sort by merge safety** — the 0.98+ band holds `two sagas`/`four sagas`, `8 gb`/`4 gb` and `gemma-4-e4b`/`gemma-4-e4b-q4` beside genuinely safe pairs, so the candidate queue is mostly pending *rejections* and raising the threshold concentrates the danger. Pairs the user rejected — and pairs already proposed/decided — are skipped forever via a sorted `pair_key` stamped in `item_content`; (4) **contradiction backlog** — a live positive + live negated edge for one (source, relation, target) (A8 residue), or two live antonym edges for one pair (A6 cross-batch misses) → source-unverified review proposal, with no deterministic newer-wins expiry; (5) **stale `pending_items` slot** (the sentinel's absence rule; >14 d; since G77 each slot ROW of any tier, keyed by id) → the LLM is shown the whole slot and asked for the lines to keep; **a pure removal applies itself** through `slots.write_journaled` (undoable), anything that adds or rewords text is written `dismissed` (G77 decision 2 — "drop what is done" is checkable, an addition is not); a conversation-tier slot is judged against its own conversation's turns; blocked while one is pending or a rejection/dismissal postdates the slot's last change; (6) **stale project work** (E3, 2026-07-18 — the first coding-side detector to join the registry): `tasks` rows pending/active and untouched >14 d → a deterministic `stale_work` **notice written `applied`** (G77 — it changes no state; the payload incl. branch + goal IS the notice), blocked while a notice is newer than the task's last move; a DB error warns (`stale_work_detector_failed`) instead of reading as "nothing stale". **Detectors 1, 2 and 4 were deleted with the edge codex (CODEX_V4 step 7, `def7309`)** — the descriptions above are historical. Detector 3 additionally filters `source = 'conversation'` since the E-core — merging regenerable derived entities is wrong, and the next re-parse would undo it.

**Three risk tiers** govern write authority: Tier 0 auto-applies deterministic reversible-ish ops (normalization-equal merges); Tier 1 auto-applies journaled graph ops (reconciliation re-decides, pileup dedupe, contradiction resolution); Tier 2 is LLM-decided and, since CODEX_V4 D12 (merges) and G77 (stale-slot removals), **applies itself** with an `applied` audit row that `review.undo` reverses — nothing waits on a person (Z2 replays have none). **Caps per run** (D8, idempotent-incremental): ≤50 detector items scanned, ≤25 LLM decisions (counted at actual decider invocations), ≤10 self-applied writes (merges + stale-slot removals), ≤5 stale-work notices. **Auditability (D4/G17):** every run gets an `agent_run_id`; every graph write journals CodexEvents with `batch_source = agent_run_id` and `source: "maintenance_agent"` in payloads, and every action emits `agent_action` + a closing `agent_run_summary` structlog event (the F5 SSE-promotion candidates). With no bg model (`llm_decider=None`) the job degrades gracefully: Tier 0 and deterministic Tier 1 still run, LLM-gated decisions are skipped.

**v3 source-order/fair-scan repair (2026-10-09).** `_reconciliation_evidence`
resolves current complete role units, same conversation/speaker, and selects the
latest comparable old observation across corroborating sources. It requires a
strictly later original calendar or shared verified `ordered_conversation_v1`
sequence. Original-calendar/ordinal disagreement, missing/stale identity or
incomparable roles/conversations defer. The optional importer receipt binds
canonical sequence SHA, positive turn position and complete raw SHA; the reseed
supplies it explicitly, generic arrival/mtime does not. Inline and periodic
consumers share this guard. Full originals decide correction versus coexistence;
order alone cannot expire. Expiry remains a memory-operation timestamp; its
journal separately retains ordering basis/positions and unknown source calendar.
Readers render verified ordinal beside independent calendar provenance. Cold
copies already retain `source_spans`, including this receipt.

`detect_all` allocates fair bounded quotas across the existing registry under
`agent_max_scanned` (default50), with priority for remainder slots and a rotating
runtime cursor when the budget is smaller than the registry. No refill or model
cap increase. Run receipts expose candidate limits, returned items, detector
errors and source-authority reasons separately from real decision calls. These
are mechanism repairs; independent reconciliation quality and whole-lifecycle
utility remain open. See `V3_POST_RESEED_REPAIR.md` §2.1e.

**`codex_ops.merge_entities(db, keep_id, absorb_id, agent_run_id=None)`** (D5, same module the future codex surgery lives in) is the merge both the Tier-0 path and the review-approve dispatch call: re-point *all* of absorb's edges to keep (a live duplicate of an existing live keep-edge is expired-journaled, the survivor keeping max strength/confidence and the earlier `valid_from`; edges between the pair are expired in place rather than becoming self-loops), union aliases/tags/properties (absorb's canonical becomes an alias of keep), keep the longer description (journaled via `log_description_update`), move absorb's `codex_events` to keep, regenerate keep's `context_payload`, then expire absorb as a **husk**: canonical renamed with a ` [merged:<id8>]` suffix (it must leave the resolution space — `get_or_create_entity` matches canonical before aliases), aliases emptied, `properties.merged_into/merged_at` stamped, row/embedding/description kept — **nothing is hard-deleted** (T-track history). Keep-ordering for detector-generated pairs: higher `codex_events` mention count, tie-break older first event.

The Sentinel itself is gone (D2/D7): `sentinel_monitor.py` deleted, `SentinelRule`/`SentinelEvent` models and tables dropped (migration `f7a3d9c21e46`, which archived the three seed rules into the migration log first), its runtime job and 30-min cadence removed. Of its rule engine only the two real checks survived — as detectors 2 and 5 above; the rest were stubs (audit verdict: removal, not completion).

### **8.10 Fine-Tune Worker**

fine_tune.fine_tune_classifier (proposal-only since C7 — the weekly crontab died with Celery beat, so it is never cadence-run) retrains the classifier head on the curated_labels table (populated by the manual POST /user-control/batch/override-tags endpoint). **Reworked 2026-07 (roadmap B4 promotion / G1):** it now loads the **current live checkpoint** (settings.classifier_model_path) as the base — not a hardcoded stale one — encodes the curated prompts (embedder on CUDA), holds out a 20% split, trains all parameters (Adam(lr=1e-4), 10 epochs), and always saves a timestamped artifact. **Since B1 it is schema-driven and generation-agnostic:** it reads the head layout, template version and input width from the checkpoint it is fine-tuning, renders prompts through the shared templates (§2.3 — a fine-tune on bare prompt text would quietly reintroduce the very mismatch B1 removed), and applies each head's declared loss (sigmoid heads BCE with per-label pos-weights; a legacy softmax context head cross-entropy). Curated rows carry their own `schema_version`: a v1 row's single 3-way context string **cannot** be mapped into v2's four independent sigmoids — that collapse is the defect B1 removed — so when fine-tuning a v2 model those rows train topic and intent and are **masked out of the context head** rather than having a target invented for them. **Validated promotion:** if there are ≥20 curated rows and the candidate's held-out loss ≤ the live model's on the same split, it backs up the live checkpoint (`_prev_{ts}.pt`) and atomically replaces settings.classifier_model_path with the candidate — so the weekly run now actually changes the live model (a reload/restart applies it). A worse or too-small candidate is kept only as an artifact, never promoted. Remaining deferred: hot-reloading the running proxy without a restart, and the thumbs-up/down feedback-collection loop (F9).

### **8.11 ~~Compaction Worker~~ (deleted with CODEX_V4)**

**DELETED with CODEX_V4 (D11.2, 2026-10-16):** compaction and `CodexSnapshot` (write-only for retrieval) are gone; facts are never rewritten, so there is no event backlog to snapshot. Code at `8079eb2`.

### **8.12 Watch Folder and Codex Inject Watcher**

- **Watch folder** (`ingestion/documents/watch_folder.py`, C12 2026-07-28) — an ordinary **`ingest_folder` cpu-lane cadence job** (900 s) that scans `ingest_inbox/`, hands each settled file to the document service, and moves it to `processed/` (or `failed/`, so one broken file cannot block the queue forever). Dropped files belong to no conversation, so they land in the library **enabled nowhere** — the folder is not a back door into every chat. *This replaces v1's `workers/drop_zone.py`, a standalone `watchdog.Observer` process that **nothing ever started** (`./ice` launches uvicorn; C7 deleted Celery and drop_zone was never moved into `runtime.JOBS`), instantiated a second `PyTorchClassifier` at import (G13, now closed), and wrote 512-word slices straight into `rag_chunks` with no codex, clustering, summaries or scope.*

- **~~Codex Inject Watcher~~** — `workers/codex_inject_watcher.py` was dead (nothing started it) and was **DELETED** with CODEX_V4 step 7 (2026-10-16).

### **8.13 Conversation Summary Worker (C4, 2026-07-19)**

`conversation_summary.run_conversation_summaries(db, llm=None, embedder=None, conversation_ids=None)` (gpu lane, 2 h cadence + the session-end burst — the quartet's fourth member) maintains **one evolving summary per conversation** in the `conversation_summaries` table (PK conversation_id with ondelete CASCADE — C10's conversation deletion takes the summary with it; columns summary_text, covers_through, covers_turns, embedding vector(1024), updated_at). The contract is "the whole conversation so far, current" — never a range row like §8.8's.

**v3 source freshness (2026-09-20).** Each row also carries nullable
`source_manifest`: an output-bound snapshot of source IDs, SQL fingerprints and
recorded timestamps. Maintenance compares snapshots rather than only the newest
timestamp. Unchanged sources skip generation; strictly newer additions may extend
a valid checkpoint. Edits, deletions, older/same-time imports and legacy NULL
snapshots rebuild from surviving representations without reusing the invalid old
summary. Both active and cross-conversation readers check source freshness;
newer-tail snapshots remain dated, other mismatches are withheld until rebuilt.
A fingerprint proves cache identity only, not faithful meaning or complete word
coverage. Since the v3 archive-continuity repair, the snapshot reads one
warm/cold source projection; moving a turn to cold does not invalidate a
current aggregate, while a cold-source edit does.

**v3 independent source notes (2026-09-20).** Generation now uses complete
original role-attributed source groups, never prior generated summaries. New
strictly newer turns append independent notes; unchanged notes are reused as
output, not as premises. The hard must-term demand and coverage retry are removed.
A current NLI verdict on the complete source/note pair permits compression;
unsupported or unknown output retains every original turn with an explicit
warning. The writer keeps the full group as the verification premise but stores
one complete, attributed, timestamped source part per turn, so a small later
source can fit the reader's note allowance even when the group cannot. Existing
multi-turn fallback caches rebuild from originals on the next rolling pass.
Source recording ranges and note-part boundaries remain visible. Policyv3
manifests bind each part to ordered original IDs and the composed output; older
recursive caches rebuild. No schema migration is required for this policy change.

Whole source groups pack before the3500-word soft target. Single oversized turns
remain whole; complete request tokens, output reserve and safety margin must fit
the configured/observed background capacity. Generation failure cannot partially
advance the checkpoint. The250-word setting is a per-note generation target,
never a post-generation cut. Overview embedding covers all text: when necessary,
exact contiguous spans fit the encoder tokenizer/window, then length-weighted
vectors are pooled and normalized rather than silently embedding a prefix.

**v3 note selection (2026-09-23).** `conversation_notes` is a derived vector
index over the manifest's independent parts, materialized atomically with the
root and repaired without regeneration on an unchanged maintenance pass. A
reader checks both the current source snapshot and exact part/index identity.
The active conversation ranks whole notes against the current query embedding
and admits only those fitting the configured650-token block; source fallback
text is never cut. At final prompt assembly, a retrieved, manifest-checked
single-source batch original already present with the same row ID and complete
body in the selected active note shares that note's prompt slot. A complete
episodic original from that row also shares it by ID: its wrapper differs, but
the indexed `source` note represents the whole original turn. If the note shrinks
or is evicted under budget pressure, the retrieved original is reconsidered;
only the final visible retrieval fragments receive exposure credit. Supported
compressions, partial episodic excerpts and independent sources do not share
this slot. Cross-conversation retrieval searches part vectors and
credits only that part's source batches. The index has no authority to update
source support or freshness. Roots not indexed yet use the previous full-root
read with a warning until background maintenance catches up. A bounded global
overview and reliable long-source compression remain open.

**v3 retrieval scope follow-through (2026-09-21).** The summary leg now receives
resolved retrieval scope separately from the active conversation ID. Every covered
source must pass shared conversation, explicit batch, cluster and exclusion filters
before SQL ranking/limits. Batch coverage comes from its FK; root coverage from
its source manifest. Orphan batches are withheld. Root fragments now carry exact
source batch IDs and conversation ID, preserving source credit and diversification.
The configurable/ablation wrapper forwards the same arguments. Current-conversation
history/overview remains its own context surface, distinct from a cross-memory read.

**Remaining limits.** This is a composition of source notes, not a globally
reconciled narrative. Existing NLI's512-token pair limit makes long groups fall
back to original evidence; one complete long turn may exceed the active-note
allowance and rely on separate source/excerpt retrieval. A bounded overview and
long-source verification remain active repairs. Pooling is not
proof of useful retrieval ranking. Model-plus-writer controls8/8, regression467,
standalone conversation/slot28 passed; no answer-quality or context-saving claim.



## **9. Model Registry and Mixture-of-Experts Routing**

ICE does not train its own generation models; it routes each turn to the best locally-served model from a dynamically-populated registry.

### **9.0 Models on other servers (F11, `services/providers.py`, 2026-12-23)**

A model named `<provider>/<its model>` is answered by that provider; every other name goes to ICE's own Ollama as before. `providers.find` returns the server, the model's own name, its window, where it is and the key; the chat route and an app's own small jobs both use it.

- **What a server is** is found by asking it: `/api/tags` (another Ollama, spoken to natively), `/api/v0/models` (LM Studio), else OpenAI's list, with llama.cpp's `/props` for the real size. The first two only for addresses at home. Size of a model: what the person said, then what the server said, then `unknown_window_home` or `unknown_window_online`; one LM Studio has not loaded counts as `unknown_window_home`.
- **Lists** are kept in `store_meta` (`providers`), believed for a minute at home and a day online; a server that is off keeps its old list.
- **The key** is in `model_keys.json` (`$ICE_DATA`, or the install folder), mode 0600, by database and provider. Redirects are not followed, plain http to an online address is refused, a new address needs the key again, a failure is told by its status and never by the service's own words. A backup's `env.snapshot` has every `KEY`, `TOKEN` and `SECRET` emptied.
- **Where** (`this computer`, `your network`, `online`) comes from looking the address up; one that cannot be looked up is online. It is in `/providers`, in `/v1/models` and in the `generating` event. A cloud model inside Ollama (`remote_host`) is online too, and is not confirmed for routing.
- **`memories: false`**: the scope is this chat alone and the notes about the person stay out. `look_in` still works: the person named that chat.
- **Failure:** no other model takes over for a provider's; the timeout fallback is for ICE's own Ollama only. `answer_model` replaces routing when the app leaves the choice to ICE.
- Not here: choosing online or local by difficulty, and background work on a provider (it needs Ollama).

### **9.1 Dynamic registry**

The registry is persisted at models/model_registry.json (\{"models": \{name: entry\}, "updated_at": …\}). populate_from_ollama() queries \{ollama_base_url\}/api/tags, and for each model not already in the registry: (i) fetches Hugging Face model-card tags via https://huggingface.co/api/models/\{id\} (with an _ollama_name_to_hf_id best-effort mapping — qwen2.5 → Qwen/Qwen2.5-7B-Instruct, gemma4 → google/gemma-4-7b-it, etc.); (ii) if HF tags are non-empty, maps them through HF_TOPIC_MAP and HF_INTENT_MAP (e.g. code/coding/programming/python → Software_&_Tech + Generation; creative/roleplay/storytelling → Creative_&_Media + Generation; finance → Business_&_Finance + Analysis_&_Summarization) and marks confirmed = True; (iii) otherwise falls back to LLM tagging with Qwen/Qwen2.5-3B-Instruct-AWQ (temperature=0.0, max_tokens=150) and marks confirmed = False. Each entry records topic_tags, intent_tags, priority (default 5), context_window (default 8192), confirmed, base_url, added_at.

### **9.2 MoE selection**

find_best_model(topic_tags, intent_tags, required_tokens=0) iterates the registry, skipping any entry with confirmed == False (LLM-tagged models never participate in routing) and any entry whose context_window \< required_tokens (context-window-aware routing). The score is:

*score = |topic_tags ∩ entry.topic_tags| + |intent_tags ∩ entry.intent_tags| + entry.priority*

Ties resolve to first-seen in JSON dict order. If no model qualifies, get_fallback_model() returns the first confirmed model, else settings.default_fallback_model.

### **9.3 Session stickiness**

Stickiness is persisted on the conversation row since C7 (D9/G8): **conversations.sticky_model + conversations.consecutive_shifts** replace the old in-memory SESSION_STATE dict (which reset on every restart). After each classification, topic and intent overlap with the previous turn is computed — the previous turn's tags are read from the conversation's latest episodic row (written post-stream, so a rapid-fire second message may compare against the turn before it; same fallback a fresh dict entry had); overlap ⇒ consecutive_shifts = 0, no overlap ⇒ consecutive_shifts += 1. The routing decision (only when the client requested model == "ice-proxy"): if a sticky model is set **and** consecutive_shifts \< 3, keep it; else call find_best_model and reset consecutive_shifts. The conversation key comes from the X-ICE-Conversation-ID header (or a fresh uuid.uuid4()). **Ordering reworked with C16 (2026-07):** selection now happens **before** budgeting and retrieval, so the context budget can derive from the chosen model's context window — the budget conforms to the model rather than the model being re-picked to fit the assembled prompt (the old post-assembly `required_tokens` re-selection is gone; it was one of two duplicated selection blocks, the first of which was dead code, and a third stray `ollama_url` assignment silently disabled registry `base_url` routing — all removed).


## **10. Operational Infrastructure**

### **10.1 FastAPI proxy**

api/main.py constructs FastAPI(title="ICE Proxy", description="Infinite Context Engine — OpenAI-compatible memory middleware", version="1.0.0") and includes the memory_slots (/memory-slots) and user_control (/user-control) routers. **Since E0 (2026-07-16) both routers are thin adapters**: parse → service → format, with domain errors translated to HTTP by `routers/adapter.py::service_errors()` (NotFoundError → 404, ValidationError → 400, ConflictError → 409) — every operation's logic lives in `src/services/` (§11.1), and the REST responses are byte-identical to the pre-extraction router (proved by the record-and-compare harness `tests/test_router_parity.py`). Endpoints:

| **Method** | **Path** | **Purpose** |
| - | - | - |
| **GET** | /health | liveness probe |
| **POST** | /v1/chat/completions | main OpenAI-compatible proxy; SSE streaming; enqueues the "post_flight" runtime job after the stream (C7). Slash-command turns short-circuit here (C11, §11.4) |
| **GET/PUT** | /memory-slots/, /memory-slots/\{slot_name\} | slot CRUD |
| **POST** | /user-control/initialize | bootstrap a conversation |
| **POST** | /user-control/turns/\{turn_id\}/bookmark | bookmark a turn |
| **POST** | /user-control/batch/override-tags | bulk-correct labels → CuratedLabel |
| **PUT/GET** | /user-control/conversations/\{conv_id\}/scope | set/read memory_scope_type (none\|auto\|project\|manual — validated since C6), cluster_ids, the project attachment, and C6's three id sets (included_conversation_ids, excluded_conversation_ids, excluded_cluster_ids; each None = unchanged, [] = clear) |
| **DELETE** | /user-control/conversations/\{conv_id\}[?dry_run=true] | C10 deletion cascade; dry_run returns the identical manifest without deleting (409 mid-generation) |
| **POST/PUT** | /user-control/clusters, /user-control/clusters/\{id\}/assign | explicit cluster creation/assignment |
| **GET/POST** | /user-control/review-queue, /…/\{item_id\}/approve | human-in-the-loop queue |
| **POST/GET** | /user-control/import, /user-control/import[/\{id\}] | F10/F14 conversation import (replay): POST {source_path, policy, dry_run} starts a run (or returns the parse-only preview + estimate); GET reports progress (§13) |
| **POST/GET/PUT/DELETE** | /user-control/documents, /documents/\{id\}, /documents/\{id\}/enabled | C12 documents (§14): POST {path\|blob, conversation_id, kind, dry_run} ingests one (dry_run returns the section count + estimate); GET lists the library with `enabled_here` per conversation; PUT flips the live enable toggle; DELETE routes through C10's cascade |
| **POST** | /user-control/review-queue/\{item_id\}/refuse | say no to a waiting change (400 when it is not waiting) |
| **POST** | /memory/recall | the memory for one message, for an app whose own agent answers. `chat_turn(only_memory=True)`: the same steps as a chat message up to the prompt, so both recall alike; returned without ICE's instructions, the chat's last messages and the question (`prompt_assembler.memory_text`). `memory_tokens` lowers the budget when ICE does not know the answering model |
| **POST** | /memory/keep | store an exchange another agent answered, once per the app's own `id`, through the same `store_exchange` as chat; incognito chats stay private |
| **POST** | /chats/\{id\}/branch | another version of a chat, or a chat of its own that begins with it (§11.7) |
| **POST** | /chats/\{id\}/stop | end the answer being written (`src/api/stopping.py`); `stopped` is false when there is none |
| **GET/POST/PUT/DELETE** | /providers, /providers/\{name\}, …/refresh, /providers/suggestions | models on other servers (§9.0); `suggestions` lists known services and what answers on this computer |
| **GET/PUT** | /settings, /settings/\{name\} | the settings an app may change (`src/services/app_settings.py`): a fixed list, each read live, kept in `store_meta` under `app_settings`, loaded by `create_core()`, winning over `.env`; value null puts it back |
| **POST** | /upload/document, /upload/import | the body is the file, `filename` in the query (`src/services/uploads.py`); kept under `$ICE_DATA/uploads` because the sliced job reads it again, removed with its document, or a day after an import no longer needs it; `upload_max_mb` |
| **GET** | /graph, /graph/entities, /graph/entities/{id} | `services/entities.py`, conversation entities only (code stays behind `ice_where` and `arch_doc`). Picture: up to 200 things and a line, with its number of facts, between two that share a current fact a message still backs; `around` draws one and its nearest. Page: names, note, facts now and before, what it is seen with, what was merged into it. Every fact of one thing, paged: `/facts?entity_id=` |
| **PUT/POST** | /graph/entities/{id}, …/merge, …/split | Name (the old one stays an alias, so later mentions still land here; a name another entity has is a 409) and note; merge by hand and `split` to undo any merge, ICE's own included, after which ICE does not offer that pair again. A split takes back only what the merge gave: a name or note written since stays. "user" and "assistant" can be merged into, never away |
| **GET/POST** | /background, /background/run | `MaintenanceRuntime.status()`: running, waiting, each regular job's last and next run; `run_now()`: everything waiting, also outside the chosen hours, an answer being written still first |
| **GET** | /export | `memory/portability.export_store` as one zip, no vectors; nothing stays on the server |
| **GET/POST/PUT/DELETE** | /user-control/model-registry… | registry dump/refresh/edit/delete |


The SSE event types emitted during a chat completion are classified, retrieval, context_ready, generating, and degraded (The five SSE event types are:

- classified – reports the topic tags, intent tags, context_reliance label, and max_confidence.

- retrieval – reports the active retrieval legs and the total tokens injected. (It also carried `hyde_used`, permanently False, until G36 deleted the rewriter.)

- context_ready – reports the final fragment count and a breakdown by source (codex, episodic, procedural).

- generating – reports the name of the model selected for generation.

- degraded – fires when the primary model times out; includes the reason and the fallback model name.

These events are consumed by the Textual TUI to render a live observability panel, and by any downstream monitoring system that listens on the SSE stream.

).

**A stopped answer is kept.** Stopping (the address above, or the app closing the connection) ends the read from the model at once, also while it is still reading the prompt, and the exchange is stored with as much of the answer as was written. Until 23 December 2026 it was dropped whole, with what the person had said in it. Nothing is stored when no word had come, or when the model failed. `tests/smoke/test_stopping.py` runs both ways over real connections.

**Reading the stream back: what `raw_text` is made of (G5, 2026-08-08).** The bytes streamed to the client are also the *only* source of the assistant half of the stored turn, so a parse defect here silently degrades every triplet, summary and embedding downstream. Two mechanisms guard it.

**One accumulator per upstream stream.** A turn can involve *two* — the primary, and the fallback model after a timeout. They shared a single flat chunk list, and since the primary almost always dies mid-line, its truncated tail was concatenated onto the fallback's first line: one corrupt line, dropped in silence, losing content from **both** models that the user had already watched appear on screen. Each stream now accumulates into its own segment; `store_turn_async` joins chunks with `""` **within** a segment (this is what repairs socket splits, which land at arbitrary byte offsets) and segments with `"\n"`, so a truncated tail can only damage itself. A turn that spans two models logs `turn_spans_multiple_models` — the text is stored as the user saw it, but nothing else could tell it was spliced.

**Damage is counted, never swallowed.** `_parse_sse_text` classifies every `data:` line as parsed / no_content / salvaged / dropped, and logs `sse_stream_damaged` at WARNING whenever the last two are non-zero. A line whose JSON object never closed but whose content string is intact is **salvaged** with `raw_decode`; a line whose string is itself cut is counted, not guessed at. ⚠ The `no_content` bucket exists because the first version did not have it: the terminal usage chunk carries `"choices": []`, so the warning fired on **100% of healthy streams** — a fallback that always fires is noise, not observability. Content-free chunks (usage, role-only openers, `finish_reason`) are normal and are counted separately from loss.

Validated by `tests/smoke/test_sse_parsing.py` (10 checks, including a two-sided assertion that the old flat join really did swallow the fallback's first line) plus live end-to-end runs through Ollama.

### **10.2 PostgreSQL + pgvector**

A single PostgreSQL instance with the pgvector extension is the unified store. api/db.py constructs create_engine(settings.database_url, pool_size=50, max_overflow=20, pool_pre_ping=True, pool_recycle=3600) and a sessionmaker. Every vector column is Vector(1024) because the same embedder is used everywhere; every embedding column carries an **HNSW cosine index** (idx_\<table\>_embedding — first landed by migration b6e2f9a41c73; G6's orphan scripts/database/create_indexes.sql predated it and was never applied to the live DB), and **store_meta** stamps the store's embedding identity (§10.7). Filtered vector queries follow a uniform idiom — SELECT …, (1 - (embedding \<=\> :prompt_embedding)) [* decay_weight] AS score FROM \<table\> WHERE embedding IS NOT NULL AND \<filters\> ORDER BY score DESC LIMIT :k — used by the episodic, procedural, batch-summary, and cluster-relevance queries. Worker-side variants cast the embedding explicitly (CAST(:emb AS vector)) because the embedding arrives as a Python list string.

**Schema management.** The schema is defined via SQLAlchemy ORM models in memory/models.py with **Alembic migrations** in alembic/versions/ (`uv run alembic upgrade head`; the DB URL is duplicated in alembic.ini). The pgvector extension is provisioned by the pgvector/pgvector:pg16 image. *(An earlier revision of this doc claimed no alembic existed — stale even then.)*

### **10.3 In-process maintenance runtime (Celery + Redis removed, C7)**

The former Celery-over-Redis stack (broker = backend = redis_url, implicit default queue, the unused result backend flagged as G18) was deleted 2026-07-11 by roadmap C7 and replaced by the in-process `MaintenanceRuntime` described in §8/§8.1 — one asyncio tick inside the app process, ledger-backed schedule state, lane semaphores instead of queues. Redis's three remaining uses died with it: the broker (gone), the `ice:last_chat_completed` activity flag (now the runtime's in-process `last_activity`), and the `chat:completed` pub/sub (zero subscribers — deleted). docker-compose now runs **postgres only**. The `data/post_flight_buffer.jsonl` write-ahead fallback was deleted with the broker (its replayer never ran — an in-process enqueue's only failure mode is the app being down, in which case the turn wasn't stored either); idempotency keys remain the at-least-once guard.

**Chosen hours (`background_hours`, 2026-12-23).** Empty by default: work runs whenever ICE is quiet. With hours (`src/workers/hours.py`, a time zone is required because a container runs in UTC) gpu-lane work waits for them, and `background_longest_wait_seconds` does not override them. A document, an import or a pinned message is not held back, nor is cpu-lane work. Exchanges can be searched at once; the facts in them are written when the hours come. Waiting work does not keep the background model on the card.

### **10.4 Idempotency architecture**

Two complementary mechanisms turn the runtime's at-least-once execution (backoff retries, C7) into effectively-once side effects:

- **Worker-side `idempotency_keys` table** (key TEXT PK, processed_at TIMESTAMPTZ DEFAULT now()). Every GPU-touching worker opens its transaction with key = sha256(scope + ":" + batch_id); if a row exists, the task returns immediately; otherwise the work runs and the key insert shares the worker's transaction. Scope strings: post-flight sha256(batch_id) (implicit scope), codex sha256("codex:" + batch_id), procedural sha256("procedural:" + batch_id). A crash before commit leaves no key (retry re-runs); a crash after commit leaves the key (retry is a no-op).

- **API-layer deduplication** via the idempotency_key column on EpisodicMemory itself (sha256(correlation_id + ":" + user_message)), keyed on a per-request correlation_id UUID. Dedup at this layer is informational rather than enforced — there is no unique constraint in the model definition — but it gives the storage layer a defence against retried HTTP requests.

Every worker is a plain callable that re-raises after db.rollback() (C7 — the maintenance runtime owns retries: 30/120/480 s backoff, then error status), so retried executions re-enter from the top and re-check the idempotency key first. One C7 nuance in post-flight: its own key guards only the density/summary stage — the chained codex/procedural/chunk stages are *always* attempted on re-entry, each protected by its own idempotency, so a retry after a partial chain failure completes the missing stages instead of hitting an early return.

### **10.5 GPU resource management**

**Reworked 2026-07-11 (C7, shared-first).** workers/gpu_check.py keeps only is_gpu_busy(), now **dedicated-mode-only** (threshold raised 20 → **70** — 20 stalled bg work whenever the desktop compositor blipped — result cached 10 s); in shared mode it always returns False and the maintenance runtime's in-process idle gating (§8.1) is the truth — the old is_user_active() Redis check is deleted. workers/bg_client_factory.py routes background-model calls: **shared mode (the default)** targets the main Ollama server, and get_bg_model_name() resolves settings.background_model_name → when None (default), the registry's confirmed chat model — while the **per-turn pipeline uses the exact model that served the turn** (model_used rides from the request through the enqueue into post-flight/codex/procedural). Pinning BACKGROUND_MODEL_NAME to a small always-available Ollama model (e.g. qwen3:4b-instruct) gives a "dedicated" bg model with no second server. True **dedicated mode** survives as a power-user escape hatch: a manually-started OpenAI-compatible server on :8002 (default model Qwen2.5-3B-Instruct-AWQ; ./ice no longer launches it). The dead commented SGLang experiment block was deleted (G2). Bg-call timeouts scale with requested output: bg_timeout(max_tokens) = 30 × clamp(max_tokens/500, 1, 6) (G12); retries ride the runtime's backoff.

### **10.6 Configuration system**

api/config.py defines a Pydantic Settings(BaseSettings) with SettingsConfigDict(env_file=**REPO_ROOT / ".env"**, env_file_encoding="utf-8"). Env vars are auto-derived from uppercased field names (no explicit Field(env=…)). Real environment variables still take precedence over the file.

**Every ICE-owned path is anchored to the install, not the working directory (G31, 2026-08-08).** `src/paths.py` holds one `REPO_ROOT` (from `__file__`) and one `resolve()`; `ICE_HOME` overrides it, set before import, and is the seam Track F's packaged app and E7's headless boot need. This closed a class of silent misbehavior rather than a single bug: as a bare `".env"` the config file was read **only** when ICE happened to start in the repo root, and anywhere else *every* setting silently took its code default — `confidence_fallback_threshold` 0.5 → 0.75, which gates the wide-net fallback (§6.8), so the launch directory decided which retrieval path ran. The model registry read empty (falling to the broken `qwen2.5:7b`), the micro-NER checkpoint went missing (regex fallback), and the fine-tune worker aborted naming a file that existed. **What is deliberately NOT anchored:** `coding/project_facts.py` and `coding/code_graph.py` resolve the *user's* project, not ICE's install. Five modules that had each hand-rolled a repo root now share this one.

The fields, grouped by concern:

- **Database**: database_url (default postgresql+psycopg://ice:ice_local_dev@localhost:5432/ice_db). (redis_url deleted with the broker, C7.)

- **Embedding identity (G23/C17)**: embedding_model_name (Qwen/Qwen3-Embedding-0.6B), embedding_dim (1024) — the pair the startup guard compares against store_meta (§10.7); changing either requires a migration plus scripts/ice_reembed.py.

- **Maintenance runtime (C7)**: maintenance_intervals (per-job cadences dict, §8.1), user_active_threshold_seconds (90), idle_burst_seconds (120), auto_finetune (False), finetune_min_curated (20), background_model_name (None ⇒ chat model), bg_timeout_base_seconds (30), **bg_disable_reasoning (True — sends `reasoning_effort="none"` on every background call; without it the whole background layer returns empty content, see §8)**, **job_yield_grace_seconds (10 — a RUNNING job stands down if the user did anything this recently, G4a §8.1)**. (The codex extraction settings — `codex_constrain_shape`, `codex_constrain_relation_enum`, `codex_extraction_max_tokens` and ~50 more — were deleted with the edge extractor, CODEX_V4 2026-10-16; the fact codex's settings are listed in §4 and FEATURE_INVENTORY §3/§8.)

- **Upstream LLM**: ollama_base_url (http://localhost:11434), default_fallback_model (`gemma4:e4b` since 2026-12-24, used when nobody named a model; the installer asks for one. Before: `qwen2.5:7b`, which writes nonsense in Ollama 0.40 with an intact file, on the graphics card and on the processor), background_model_mode (**shared** since C7 — dedicated is the manual power-user path).

- **Entity extraction (A9b)**: background_ner_model (numind/NuNER_Zero; empty string disables it and everything falls back to the micro-NER), background_ner_device (auto), background_ner_threshold (0.5), background_ner_chunk_words (250 coarse whitespace words; each coarse piece is further windowed against the loaded model's own word splitter and max_len, because punctuation can exceed that limit).

- **Classifier**: classifier_threshold (0.3), confidence_fallback_threshold (0.75 in code, **0.5 in this machine's `.env`** — the live value, and the one G31 restored outside the repo root), classifier_model_path (**models/classifier/ice_classifier_v4_schema2.pt** — the v1 file `ice_classifier_v3_qwen_ft3.pt` is the rollback artifact; this line named the old path until 2026-08-08, stale since B1's promotion), label_schema_path (data/labeled/label_schema.json).

*(The DI3 density thresholds that used to live here — `DI3_ENABLED`, the five per-signal cutoffs — went with the pre-classifier in D8 and are no longer settings.)*

**Tuning constants are settings, not code (G9, 2026-08-08).** This paragraph used to say the opposite — that worker and retrieval constants were module-level Python, not environment-configurable — and that is no longer true of any of them. Roughly **160 values** moved: the retrieval scoring family (bonuses, penalties, word brackets, recency bands, RRF k, per-leg candidate limits, the codex trust floors and traversal depth), the **intent-dependent leg-weight table**, the dynamic-budget ladders, the decay/promotion/archival dynamics, the write-path gates, clustering, the maintenance agent's per-run caps, and a Tier-2 operational band (timeouts, batch sizes, cost estimates). What deliberately stayed in code: identifiers, controlled vocabularies, prompts, paths, and training hyperparameters — those are schema or content, not tuning.

Three properties of the move matter more than the list:

- **Values are read at the point of USE, never bound at import.** Six were defaults in a function signature (`_apply_rrf`'s `k`, `_session_diversify`'s cap, `_vector_chunks`' recency boost, `chunk_text`'s size and overlap, the classifier's context turns and word budget) — evaluated once at import, so overriding them at runtime changed nothing. They resolve in the body now. This is what makes Z1's `--knob` sweep possible at all, and it is why nothing may cache a setting on a module global or an instance attribute.
- **Decay is stored as a DAILY target, not a per-cycle rate.** `decay_daily_unaccessed = 0.95`, with the per-cycle multiplier derived as `daily ** (1/cycles_per_day)` — 0.9968 is not a number anyone can tune. **Cycles-per-day is itself derived** (2026-08-09) from each decay job's own entry in `maintenance_intervals`, and is deliberately *not* a setting: the job applies its multiplier once per run, so the count must equal `86400 / cadence` or the stated daily target is not the decay that actually happens. Change the cadence and the daily target is preserved automatically; `tests/test_dynamics_invariants.py` pins that at six cadences, and an unresolvable cadence warns rather than guessing in silence.
- **The leg-weight table is a validated nested dict.** `retrieval_leg_base_weights`, `retrieval_leg_profiles` (intent → per-leg override) and `retrieval_leg_topic_overrides`, resolved by `src/retrieval/leg_weights.py`, which validates **on every read** — an import-time check would only ever see the defaults, and the sweeper writes at runtime. Unknown leg names raise (closed set, always a bug); unknown intent/topic labels warn once and are ignored, because the live label schema changes with the checkpoint and a v1 rollback must not take retrieval down. It found a real dead row on its first run: the profile keyed on `Null_Noise`, which is a **topic** label and can never appear in `intent_tags`.

`tests/test_settings_freeze.py` pins every moved value against the git blob at the pre-G9 commit rather than against a retyped list. **It is meant to be retired knob-by-knob as Z1 tunes, not weakened.** The B2 memory-decision weights (ltm_decision_threshold, ltm_prior_bias, ltm_length_weight, ltm_pressure_midpoint_tokens, ltm_pressure_scale_tokens, ltm_bump_creative/reference/referential/low_confidence) **are** in settings, added with that rework. The former classifier-path mismatches are **resolved (2026-07, G1)**: both fine_tune.py and drop_zone.py now read settings.classifier_model_path, and fine_tune.py promotes a validated candidate onto that path — so the weekly fine-tune's input, output, and the active inference path all agree.

### **10.7 Data longevity: store_meta, backup, export/import, re-embed (G23/C17, 2026-07-19)**

**Embedding identity, fail-loud.** The store_meta table (key TEXT PK, value JSONB, updated_at) stamps the store: key `embedding` holds \{model, dim, stamped_at\}, keys `reembed:<table>` hold the re-embed runner's per-table progress. The guard has ONE home — `create_core()` calls `store_meta.check_embedding_stamp()` on every boot path (app lifespan and headless ice-mcp). A settings↔stamp mismatch **refuses to boot**, naming the exact commands (`uv run alembic upgrade head`, then `scripts/ice_reembed.py`); a matching stamp with pending re-embed tables boots with a loud `reembed_in_progress` warning (vector legs filter `embedding IS NOT NULL`, so a half-filled store degrades recall, never crashes); a missing stamp bootstraps from settings **only** when the store provably holds zero embeddings (fresh create_all databases) and refuses unknown-provenance stores otherwise.

**Backup** (src/memory/backup.py + scripts/ice_backup.sh): one archive = pg_dump -Fc (host pg_dump when installed, else the postgres container's) + models/ (incl. model_registry.json) + the .env snapshot + backup_info.json (alembic head, git commit, db size) + RESTORE.md with exact restore steps. Backups are local-private (`backups/` is gitignored — they contain the full store and config). FINAL's per-checkpoint snapshots call the same `snapshot_db()`.

**Export/import** (src/memory/portability.py + scripts/ice_export.py / ice_import.py): a **state-copy** — one JSONL per table (walked from Base.metadata.sorted_tables, so new tables join automatically) + manifest.json (alembic head, embedding identity, per-table counts). Vectors are **excluded by default** (derived + heavy; re-encoded on import) — `--with-vectors` for exact clones; `maintenance_ledger` is excluded (machine-local scheduler state + the runtime-lease pseudo-row); secrets are never exported. Import is staged: manifest head must MATCH the target DB's (never skips schema versions) → id-preserving inserts into an empty store (`--merge` skips existing ids; self-referential FKs like episodic parent_message_id are stripped and backfilled) → re-embed pass (force — inherited stamps describe the source store) → codex context_payload regeneration sweep. F10's replay import remains the "relive it" alternative; the manifest's `kind` field names which one an archive is.

**Re-embed runner** (src/memory/reembed.py + scripts/ice_reembed.py): vector columns are **discovered from the catalog**, never hardcoded — a column without a registered source-text rule is a HARD ERROR naming the spec. Rules (verified against each writer): episodic → the user half of raw_text (store_turn embeds only user_message; full raw_text fallback covers MCP notes), chunks → chunk_text, pieces → their place (`start`, `stop`) in the exchange's raw_text, codex entities → canonical_name **skipping merge husks, C10 deletion husks, and non-conversation sources** (re-encoding a husk would resurrect a deleted entity into vector matching), procedural → pattern_description, decisions → decision, batch/conversation summaries → summary_text, cluster centroids → **never encoded**, recomputed as the normalized member mean after episodic finishes. Kill-safe: per-table stamps advance with each committed batch; rerun resumes; the row-count/time estimate prints up front; empty-source rows stay NULL and are counted. **Encoding is bounded by padded tokens, not rows (G78, 2026-10-17):** each fetched page is split by `token_batches` so rows × longest text (the encoder's own tokenizer, capped at `max_seq_length`) stays within `reembed_batch_padded_tokens` (16,384); an over-long text is encoded alone. A row count alone OOMed on one 8K-token turn.

**The C17 cutover (this store's history):** 2026-07-19 the live store was archived (backups/ice_backup_20260719_115426_paper-era-pre-1024-wipe.tar.gz, 17 MB; the Exp2 mature snapshot was already preserved separately at \~/ice_exp2_mature_snapshot.sql) and then — by user decision — **emptied rather than re-embedded** (the FINAL experiments regenerate everything; the ~7,400-row re-embed would have been ~5 min but carried no value). Migration b6e2f9a41c73 then widened the empty schema, created the indexes, and seeded the stamps. Validation: tests/test_longevity.py — 26 checks over the spec's 8 (round-trip, coverage+husk-skip+centroid, 384↔1024 parity, guard refusal, unregistered-column error, resume, MRL bit-identity, scratch-DB restore).

## **11. Service Layer & ICE-as-MCP (E0/E7)**

**Added 2026-07-16 (roadmap E0 + E7).** One operation catalog, many surfaces: every user-facing memory operation lives once in `src/services/`, and the REST routers, the `ice-mcp` server, C11's chat commands (adapter #3 since 2026-07-19, §11.4), and (later) F1's frontend are all thin adapters over the same functions.

### **11.1 The service layer (src/services/)**

Plain modules, one per domain — `bookmarks.py` (bookmark/list/latest-turn + `remember_note`, the MCP note store: a bookmarked, decay-immune, lossless turn in the deterministic `ice-mcp-notes` conversation, codex-extracted like any bookmark), `slots.py` (**`VALID_SLOTS` is the per-tier dict since C9, 2026-07-19** — global/project/conversation names in one place, per-tier validation naming the missing attachment, G14's 300-token cap on every write; CRUD + `append_to_slot`, all tier-parameterized), `scoping.py` (conversation scope incl. the G16 privacy re-sync, label overrides, and — since the E-core — the `project=` kwarg: slug/id attaches the conversation to a project, `""` detaches, incognito refuses attachment), `clusters.py`, `review.py`, `registry_svc.py` (file-backed registry under an `fcntl` sidecar lock — app UI and MCP can't corrupt concurrent edits), `graph.py`, `retrieval_svc.py`, `projects.py` (E1, 2026-07-18: register/bootstrap, tasks/decisions CRUD, commit notification, the session-start renderer — §12), `conversations.py` (C10, 2026-07-19: the deletion cascade + the /forget pair — §11.4 and below), with domain errors in `errors.py` (`NotFoundError`/`ValidationError`/`ConflictError`). Signature convention: `fn(db, ...) -> dict` (JSON-safe), services own their commits, **zero FastAPI imports** — grep-gated in `tests/test_services.py` (`fastapi|HTTPException` must not appear under `src/services` or `src/mcp`).

Two members deserve detail:

- **`graph.py` is the codex service surface** and enforces the A7/F3 rule in one place: `entity_view` (note + typed links/backlinks, resolution by UUID, casefolded canonical name, or alias), `entity_edit` — **where manual description editing is born** (T-spec rev 5): writes `description`, journals via T4's `log_description_update(source="mcp_edit" | "manual_edit")`, then regenerates `context_payload` via the extractor's `_regenerate_context_payload` — the payload is derived and never directly writable. `edges_list`, `entity_timeline`, `entity_diff` wrap `src/retrieval/evolution.py` as built (F3's graph view and D1's agent consume these same functions).

- **`retrieval_svc.context_for(db, task_text, scope, budget)`** wraps the chat pipeline's stages — classify → B2 memory-decision → orchestrate — over the **live** classifier/embedder reached through the core object (`ICECore.classifier`, a lazy property; one model load per process, G13) and returns **structured fragments** (text/source_type/score/token_count/provenance ids), never a rendered prompt — rendering belongs to each adapter. An explicit pull always orchestrates; the B2 decision is reported in the payload, not used to answer empty-handed. Since E11 (2026-07-19) it mirrors the chat path's D11 scope enrichment — a `conversation_id` whose conversation is project-attached resolves to `scope["project_id"]` + the project's conversation list, so `ice_context` under a coding conversation pulls coding scope — and a project scope freshens that project's working tree first (§12.3). The MCP adapter also accepts an explicit project slug/name: it closes episodic scope to that project's non-incognito attached chats plus documents enabled in those chats, while allowing the project code graph and its own constraints; a project with no such conversations stays closed. Supplying both project and conversation selectors is rejected. Also here: `recent_turns` (G16-honoring), `conventions` (active procedural patterns), and `session_start_block` (slots + last session summary — E4 enriches this function in place).

- **`review.py::approve` applies, not just flips status** (D1/D2 D6): the dispatch table carries `memory_slot_update` (since C9 routed through the slots service — tier-validated, G14-capped, `proposed_by` recorded as the slot's `updated_by`) and (until G77 retired it, 2026-10-17) `new_cluster_proposal` plus the two agent arms — `entity_merge` → `src/workers/codex_ops.py::merge_entities` (**the real D5 merge since D1, 2026-07-17** — approving a maintenance-agent proposal performs the full merge, §8.9) and `codex_reconciliation` → apply the supersession the in-line reconciler refused to guess at (`_expire_edge`, journaled, reason `supersession`) — and, since C10/C11 (2026-07-19), `forget_request` → `conversations.apply_forget` (delete the listed turns + their curated labels, expire the listed edges journaled with reason `user_forget`, tolerant of rows that vanished since the proposal). **`review.py::undo` (G77, 2026-10-17)** reverses one `applied` row — slot text restored (refused if the slot moved since), decision supersession cleared, entity merge unmerged — and marks it `undone` (REST `POST /user-control/review-queue/{id}/undo`, MCP `review_undo`); the queue is now mostly the audit log of decisions that applied themselves. `reject()` exists for `ice_control` and the agent's "rejected pairs never re-proposed" query; the queue stays **agent-proposals-only with one deliberate exception** — chat/MCP writes apply immediately (D8), but `/forget` is fuzzy *and* destructive, so it queues (D1-tier consistency). Besides pending/approved/rejected, items the agent settles itself carry `status="resolved"`, and C10's deletion marks pending items that referenced the deleted conversation's content `status="stale"` (`codex_reconciliation` via the old edge's `source_batch`, `decision_supersession` via the decisions' `source_batch`, `forget_request` via its origin conversation or listed turns).

### **11.2 The ice-mcp server**

`src/mcp/server.py`, on the official `mcp` SDK (FastMCP), stdio transport by default (`--http` for streamable-http), installed as the `ice-mcp` entry point (pyproject `[project.scripts]`, which required adding the hatchling build-system — uv installs no entry points for build-system-less projects). Register once per harness, e.g. `claude mcp add ice -- uv run --directory <repo> ice-mcp`.

**Two-tier tool surface, bloat-controlled (10 tools).** Composite (the in-loop brain): `ice_context(task[, conversation_id|project])` (context_for; its description tells the model to call it *before* grepping or re-asking the user; E8 constraints surface FIRST only when the pull resolves their project; the `project` selector builds a closed project scope and is exclusive with `conversation_id`), `ice_why(name)` (note + T4 timeline), `ice_recent(conversation_id|project)` (project = all of that project's conversations, E1), `ice_conventions`, `ice_where(symbol[, project])` (**engine swapped in place 2026-07-18 as promised**: the E1b code graph resolves definitions with file:line pointers, signature and docstring summary, falling back to codex name/alias resolution for non-code names; the optional `project` arg arrived with E11 — it names which project's working tree to freshen before the lookup, per the §12.3 D3 resolution order), `ice_remember(text, target)` (slot-append or bookmark-note). Micro (full user control, action-multiplexed with guided-self-correction errors on unknown actions): `ice_slots(list|get|set)` (since C9 with `tier`/`project`/`conversation_id` args — project slugs resolve in the adapter, tier names + the cap are documented in the tool description), `ice_graph(view|edit|edges|timeline|diff)`, `ice_control` — the E-core grew its enum from 7 to 18 actions and C10 to 20: the original `scope_get|scope_set` (scope_set now takes `project`, accepts `manual`, and reads C6's three id sets out of `data`) `|review_list|review_approve|review_reject|registry_view|registry_edit` plus `project_register|project_list|project_status|project_goal|project_reconcile|arch_doc|decisions_list|decisions_add|task_add|task_list|task_status` (each a one-line hop into `projects.py`/`graph.py`; `project_register`'s description tells the model to ASK THE USER before installing the git hook) plus C10's `delete_conversation` (data.dry_run previews; the description instructs the model to ALWAYS show the user the manifest and get an explicit go-ahead before the real run) and `forget_propose` (queues a `forget_request`; nothing deletes until `review_approve`), and F10/F14's `import_status` (`item_id` = a run id → that run; else the latest run + recent list; §13), and C12's five document actions `document_add|document_list|document_status|document_enable|document_disable` (§14; the description warns that enabling a document in a SECOND conversation *permanently* promotes its extracted knowledge to the whole graph, and tells the model to dry-run an add before committing to it) — 26 actions — and `ice_bookmarks(list|add)`. Every handler is a short hop into a service; the one shared behavior is `_journal` — **every tool call logs an `mcp_tool_call` structlog event** (the E5 pull-discipline telemetry: if `ice_context` is consulted in <30 % of grepping sessions, the E5 dispatcher contingency activates — deliberately NOT pre-built). MCP writes carry `mcp_edit` provenance (slot `updated_by`, CodexEvent `source` — G17 vocabulary alongside `manual_edit` and D1's `maintenance_agent`). The `ice://session-start` resource renders the session_start_block as markdown, and — since E4 (2026-07-18) — appends every registered project's where-was-I block (state, diffstat since the last sitting, constraints, open tasks, fresh decisions; §12.4) under the slots+summary body — the promised in-place enrichment, URI stable. In stdio mode `main()` reroutes structlog to **stderr** — stdout belongs to the protocol framing.

**The running server has the door since 2026-12-26 (R3 2.1), `src/mcp/agents.py`.** `ice-mcp` starts an ICE of its own beside the server, with its own copy of the models; an agent connected to
`http://localhost:8000/mcp` uses the running one. Two addresses:

- **`/mcp`, for every day**: `ice_context`, `ice_why`, `ice_recent`, `ice_where`, `ice_remember`, `ice_project` (rules, decisions and tasks of one project). About 1,000 tokens of descriptions against 3,001 for all ten tools
  (`ice_control` alone 1,167), because an agent sends them at every step. None of them deletes, approves or changes a setting. Answers are plain text: `ice_context` returns at most `agent_memory_tokens` (4,000; a first choice, to be
  measured on tasks in 2.2) and takes up to three further `searches` in the agent's words, the same second look a chat model has (§11.5). `retrieval_svc.context_for(limit=, also=)`.
- **`/mcp/all`**: the ten tools of `ice-mcp`, unchanged.
- **What an agent is told must stand where its model sees it.** Codex shows the model the descriptions of the tools and the skill's one-line description, not the server's `instructions` and not the skill's text until it opens it (2026-12-27). "Ask once before the first change in a
  project" stands in both of the first: without it the agent skipped ICE when a small task looked complete, the one cause of wrong answers in `tests/coding`.

A project may be named by the folder the agent works in: `resolve_project` takes an absolute path in or under a project's folder, the nearest one. An unknown folder is no error for `ice_context`: all of memory is searched.
Every request stands alone (stateless, JSON replies), so an agent goes on after a restart of ICE; the price is that ICE cannot ask the person something through the agent on this connection. Tools are plain functions and run in a thread
(`server.tool`), so a search holds up nobody's stream, and `ice_context` makes background work give way as a message does (§11.8). The website and host checks of the server hold here too; there is no sign-in yet.
What an agent keeps with `ice_remember` is stored as the assistant's words, not the person's (`store_note(by=)`): otherwise a page an agent read could become "the user said". `/remember` typed by the person stays theirs.
`ice connect` (the `ice` script) calls each agent's own command (`claude mcp add --transport http --scope user`, `codex mcp add --url`, `opencode mcp add --url --global`, `pi mcp add --url`), leaves an "ice" that is something else alone, and copies
`src/mcp/skill/ice/SKILL.md` to `~/.claude/skills` or `~/.agents/skills` (read by Codex, OpenCode and Pi). *Tried 2026-12-26:* Claude Code connects; Codex with gemma4:e4b, asked about an earlier chat, called `ice_context`
unprompted and answered rightly; OpenCode connects, no whole answer yet; Pi was not installed. That T3 Code passes the person's own agent settings on was read in its code (`ClaudeAdapter.ts`), not tried. `tests/smoke/test_agents_door.py` goes through the protocol itself.

**Sessions reach ICE by the agent's own hooks** (`src/api/agent_sessions.py`, `POST /agents/event`; Claude Code, Codex, OpenCode and Pi). `ice connect` puts `src/mcp/skill/ice-hook.sh` beside the skill and an entry for `UserPromptSubmit` and `Stop` into
`~/.claude/settings.json` or `~/.codex/hooks.json`; the new file is written by ICE (`agents.with_hook`, `POST /agents/hooks`), so that no JSON is edited in bash, and what is there of the person's stays (`*.before-ice` is the file as it was). The script posts the
event and prints nothing: ICE down costs the agent nothing, and that exchange is not kept. The message waits in memory until `Stop` brings the final answer, then `/memory/keep` runs after the reply; messages written while the agent worked belong to the
same exchange; Claude Code's own notices (`<task-notification>`, `<system-reminder>`) are not the person's words. The chat is the session's id (`chat_uuid`, one rule at every address). The script also sends git's common folder, so that all worktrees are one
project and an ICE in Docker, which cannot see the folder, knows it all the same (`settings.folder`; `ice code add` later gives that project its code). A repository without a project gets one (`projects.of_repository`); `keep_sessions: false` on a project keeps its
sessions out. Codex skips a hook silently until the person allows it with `/hooks`. Pi has no hooks but extensions: `src/mcp/skill/ice-pi.js` goes to `~/.pi/agent/extensions/ice.js` and sends the same two events, the answer once Pi has settled; what another extension types is left out. OpenCode, from version 2, takes `src/mcp/skill/ice-opencode.js` as `~/.config/opencode/plugins/ice.js`: it reads the program's events (message put in, text finished, work
succeeded), leaves out every session with a parent (a helper's, whose words nobody typed), and speaks only for its own folder, since one OpenCode server serves many. A file
of that name that is not ICE's stays as it is. *Tried 2026-12-26:* Codex 0.153.4 and the 0.177.3 inside the ChatGPT app, Pi 1.12.0, OpenCode 2.0.26 (these with a stand-in model; OpenCode also with a helper, a continued session and two folders on one server), Claude Code 2.1.205 and the 2.1.354 inside the Claude app
(signed in). Both apps were tried by their engine, not by clicking: the Claude app starts it with the person's own settings, the ChatGPT app asks for the yes to a hook in its own window.

### **11.3 Headless boot, the runtime lease, and standby**

`ice-mcp` startup (user decision: attach-if-running, else boot core, with linger): (1) try a DB connect — reachable ⇒ *attached*; unreachable ⇒ `docker compose up -d postgres` and poll up to 30 s (docker missing/down ⇒ exit nonzero with the exact command on stderr); (2) `create_core()` — lease-checked per §8.1: if the app's runtime holds a fresh `runtime_lease` the MCP core runs in **standby** (its own event jobs still run; maintenance dispatch stays with the app; self-promotion when the app exits), and symmetrically an app booting while an `ice-mcp` session owns the lease defers the same way; the classifier loads lazily on the first `ice_context` (one-time latency, documented in the tool description); (3) **linger** — on MCP shutdown the core stops (releasing the lease if owner) but docker stays up (`ice_core_linger` log); `./stop_ice`/the packaged app remain the explicit all-the-way-down paths.

**Validation (2026-07-16):** router parity 31/31 (`tests/test_router_parity.py`, record-and-compare); `tests/test_services.py` 48/48 (slot/bookmark/scope/cluster/review round-trips incl. both D1/D2 arms, registry-under-lock, graph edit journaling + payload regeneration, context_for structured fragments, lease/standby/promotion boot logic, grep-gate); `tests/test_mcp_server.py` 21/21 (all 10 tools via the in-process FastMCP client, set/get round-trips, `mcp_edit` journaling, seeded-DB `ice_context`, resource render); plus a real `ice-mcp` stdio boot listing all 10 tools.

### **11.4 Conversation deletion & chat commands (C10/C11, 2026-07-19)**

**`services/conversations.py::delete_conversation(db, conv_id, dry_run=False)` is the ONE deletion path** — the REST DELETE (§10.1), `ice_control delete_conversation`, and `/delete-conversation` all call it. It is **manifest-first**: phase A is pure reads that build the per-store manifest *and* the exact work lists; phase B applies them in FK-safe order inside one transaction (one commit). `dry_run=True` runs phase A only, so the preview manifest is provably identical to what a real run deletes. Cascade semantics (v3 source correction, 2026-09-24): collect warm and cold batches for the conversation. A live conversation edge is affected when its primary or observed source is removed. The plan combines `source_batch`, `observed_batches`, and `edge_added`/`edge_strengthened` journal batches, confirming that any surviving batch still has a non-private warm/cold original. A source-backed survivor stays live: if its primary was deleted, `source_batch` is rebased to a current linked quote when possible (else the newest surviving original) and `edge_source_rebased` journaled, so supported source wording remains readable; deleted secondary observations are pruned. With no surviving original the edge expires via `_expire_edge`, journaled `edge_expired` with reason `source_deleted` + source `user_deletion` — **excluded from T4 timelines**: deletion is not idea evolution. Reads are never corroboration. Legacy edges without journal events use their primary/observed batches only when the originals still exist. Entities left with zero live edges, `source='conversation'`, and no user-authored description (no `description_updated` event with source `mcp_edit`/`manual_edit`) are **husked** like D1/D2 merges (renamed ` [deleted:<id8>]`, aliases emptied, embedding NULLed, `context_payload="[deleted]"`, journaled `entity_expired`) — never hard-deleted; surviving touched entities get their `context_payload` regenerated. The sweep then removes turns (chunks CASCADE), cluster links (+ empty clusters deleted, born-here survivors detached), cold rows, batch/conversation/session summaries, session replays, conversation-tier slots, and curated labels; prunes procedural `source_batch_ids` (deactivating emptied patterns); expires live `decisions` whose `source_batch` came from the conversation (bi-temporal `valid_until`, the table's own model); and flips pending review items that referenced the conversation to `status="stale"`. Deletion is **refused mid-generation** (`runtime.generation_in_flight` — the live stream's post-flight would FK-fail into the deleted row). It also deletes the **G32/a1 relation-gap rows** for the conversation (`relation_gaps_deleted` in the manifest's codex block, added 2026-08-08): those rows carry the subject and object verbatim plus the model's own wording, so a cascade that skipped them left raw content from a forgotten turn behind — and the table arrived after this cascade was written, with no FK to catch the omission. They are *deleted*, not expired, because a gap row is not a fact the graph holds. The manifest always restates the G25 caveat: **logs are not touched** — honesty over pretense; G25 owns log redaction.

**`src/api/chat_commands.py`: one list of commands for every app** (C11; rebuilt 2026-12-23). `COMMANDS` is the only list: each entry has a name, a description, a hint for what follows, a group, what may complete it, whether it needs a project, and the function that does it. Everything is made from it: `/help`, `GET /commands` for an app's `/` menu (the shape agents already use, `{name, description, input: {hint}}`, as in ACP, T3 Code and Pi), `GET /commands/{name}/choices` for completing what is typed, `POST /commands` for running one from a menu, and text typed in a chat. A typed command is handled before classification, never reaches the model and is not stored.

- **What counts as a command:** `/` and a word made of letters, digits, `_` or `-`. A path, a comment or pasted code is an ordinary message. A word that is no command is answered with the nearest names and is not sent to the model. `/ice tasks` and `/ice-tasks` also work, for an app where the short name is taken. No name is one T3 Code or Pi has built in (tested).
- **The commands:** memory: `/remember` (a note found when it fits), `/always` (in every prompt; `@project`, `@chat`), `/notes`, `/knows`, `/search`, `/forget`, `/bookmark`; this chat: `/uses`, `/keep-here`, `/delete-chat`, `/yes`, `/no`; its project: `/project`, `/goal`, `/tasks`, `/decisions`, `/rules`, `/traps`; ICE: `/import-chats`, `/background`, `/doctor`, `/help`. The earlier names `/slots`, `/scope` and `/delete-conversation` still work.
- **One way to ask first:** a command that cannot be undone, or that rests on a guess, answers with a question. `/yes`, `/yes 1 3`, `/yes all` or `/no` answers it within `chat_confirm_ttl_seconds`. The question is also in the reply as `ask` (question, numbered options), and in a chat as the event `command` for an app that sends `X-ICE-Events`, so it can be buttons. It is kept in memory only: after a restart nothing waits and nothing happened. Used by `/forget` (choose which of the found memories go), `/traps` (which of the noticed rules to add), `/delete-chat`, `/project <new name>`, and a decision that replaced a similar one ("Do both still hold?").
- `/remember` used to write into the notes that are in every prompt, which hold 300 tokens; it now keeps a note that recall brings up when it fits, and `/always` is the one for every prompt. Told in a project's chat, the note belongs to that project (`bookmarks.notes_chat`: one chat of notes per project): before, it went to a general chat that a project chat does not read, so the chat it was told in could not find it.

**Validation (2026-07-19; ported to facts 2026-10-16 — 55/55, CODEX_V4 D10: sole-source fact expired + journaled, corroborated fact recounted, deleted quotes gone, no history from deletion):** `tests/test_c10_c11.py` 56/56 — spec §4 checks 1–9: sole/corroborated/legacy edge fixture with explicit `edge_added` events, husk + hub survival, conversation B untouched, the full per-store sweep with manifest-count equality, dry-run identity, timeline/`history_exists` exclusion, mid-generation refusal, /remember tier + journaling, /slots render, /search dated-and-LLM-free (booby-trapped bg client), /forget queue → approve → apply, unknown-command hint, and the two-step confirm (incl. staling the deleted conversation's pending forget proposal). Regressions: services 48/48, mcp 21/21, c4_c9 28/28, session_scoping 13/13, smoke 72.

**Validation (2026-12-23):** `tests/smoke/test_commands.py` 19/19 (list, names, paths, projects, tasks, forgetting only what was chosen, notes, what a chat uses, deleting, the question over the chat address); `tests/test_c10_c11.py` 55/55; coding core 54/54. On the real encoder, "the door is painted green" and "the window is painted green" are alike enough (0.858; limit 0.85) for the second to replace the first, which is why that case asks.


### **11.5 Why a memory was used, a second look, and what is not true (F5, F9, F16, 2026-12-23)**

**Why.** `src/api/answers.py::used_memories` keeps beside every answer, per memory: its id, the searches that found it (`found_by`: words, meaning, name, archive, habit, summary; a fact says which of its own three), the question's words it holds, its place, the reranker's estimate that it fits (0 to 1, before any bonus; none when it was not read), and where it was said. `about_the_search` adds how many were found, read and given, and, when none was given, why. All of it is in the event `memories`, in `/memory/recall`, and in `GET /chats/{id}`. The event also has `message_id`, the id the exchange will have (`exchange_id`, made from its idempotency key).

**A second look (`src/api/look_again.py`).** ICE searches before it knows what an answer needs, so the answering model is told that it saw only a part of the memory, and to reply with one line, `LOOK_IN_MEMORY:` and up to three searches in its own words, when the person asks about something of their own that it was not shown. On this first try the prompt does not hold "say plainly that it was not discussed" (`offered`): with both, the model said so and did not look. `answer_or_wish` holds back the first characters of the stream until they can no longer be that line; the line is never shown or kept. Then the same search runs with those searches beside the question (`retrieve(also=...)`: each leg gives one list of what any of them found, and the reranker reads all of it against the question itself), without the bar that decides whether memory is needed, and with `look_again_room` times the tokens, as far as the model's window goes. The model answers from that. If it is still not there, it is told to say so, not to guess, and to name up to three memories with their dates only if they are really about the same thing; otherwise it asks for a hint. One look, never more. *Why this route:* measured on the questions whose needed exchanges the first search did not all bring, 7 of 60 (STORY) and 11 of 45 (CIRCUIT), two public histories. Share of the needed exchanges found: first search 11% and 14%; twice the space 32% and 46%; three times the candidates in the same space 11% (STORY only), so nothing; three further worded searches beside twice the space 39% and 46%; searching from the three best pieces 39% and 46%. The space does most of it, the further words add little (one more question on STORY) and cost nothing, because the model that asks writes them. Few questions: a direction, not a measured size. Official HyDE (five imagined exchanges averaged with the question) and ReAct (read what was found and search again, up to three rounds) found one question more of the 18 than twice the room, for about 8 and 20 seconds more: not used. Not offered in a private chat or one that uses only itself.

*How well it notices (2026-12-23, Qwen3.6-35B, questions from the same two histories):* with the answer truly absent it asked to look in 13 of 19 (offer alone 9; offer beside "say it was not discussed" 5); it asked wrongly in none of 12 plain messages and none of 21 whose answer was there, and needlessly in 2 of 14 messages that only tell something (the reply is still right, some seconds later). The wording was written on these 19, so this is not a held-out number. **Weak spot:** when the needed exchanges are missing but similar ones are there, it asked in 1 of 21: it takes the similar one for the right one. That is what `/deeper` and *Look further* are for. Tried instead and dropped: the small background model reading how the answer begins (sees "it is not there", not an invented answer; and it does not fit on a 24 GB card beside a 35B model, 10 s for each swap), the reranker reading it (no clean limit), the best reranker score as the signal (no better than chance, AUC 0.55).
 A text line is used instead of tool calls because it works with every model and server. `deeper` in a request, and `/deeper`, do the wide search at once.

**Not true any more.**

- `feedback` (one table: chat, message or fact, verdict, note, who noticed) holds `good`, `wrong`, `changed` and `not_here`. `src/memory/feedback.py` is what the search and the prompt read of it: an exchange called untrue is still found, and the model reads beside it that the person said so, when, and what is true instead (also in the chat's own recent messages); a fact the *assistant* stated is left out while every exchange it comes from is marked; `not_here` leaves a memory out of one chat. These are rules at reading time, so taking a verdict back needs no repair. `good` changes no search: lifting used memories was measured and gained nothing (§3.7).
- **Understood from what the person writes** (`src/workers/not_true.py`, job `said_not_true`, after each exchange): the background model gets the memories used last (the 12 best), the answer and the person's next message, writes what the message means, and judges the answer and each memory: holds, changed, never. No words are looked for. Before the *answer* is marked, rather than a memory, a second separate question must agree (`_faulted`): a live try had taken a change of subject for "that is wrong". It runs after the fact writer, so a fact the message replaces is already history; one still in use is taken out of use, an exchange is marked. It applies at once, is listed (`GET /chats/said-not-true`) and can be undone (review queue, `said_not_true`). It never writes in the person's own notes, never overrides their own rating, and does not read private chats. Deleting a chat or a message deletes all of this about it.

**Validation (2026-12-23):** `tests/smoke/test_feedback.py` 10/10, `tests/smoke/test_look_again.py` 18/18. Understanding "that is not true" on gemma4:e4b: 62 made-up replies in several languages and wordings, 57 judged exactly right, no false alarm in the 31 that said nothing of the kind (asked for a *list* of what is untrue instead of one judgement each, the same model left the list empty: 36 of 62).

### **11.6 Pictures, sound and documents in a message (2026-12-24)**

**What arrives.** `services/attachments.py::opened` takes the parts of a message in the forms apps use: OpenAI's (`image_url`, `input_image`, `input_audio`, `file`), Anthropic's (`image` with a `source`) and the agents' (`image`, `audio` with `mimeType` and `data`: ACP, MCP, Pi). ICE fetches nothing from a web address. A picture is made at most `picture_side` (2000) pixels long, which also takes out where and with what it was taken.

**Who sees it.** `api/pictures.py::sees` asks Ollama what the answering model can do. One that sees gets the picture beside the message, with its room taken out of the memory's (`picture_tokens`). For one that does not, the reading model first writes down what is in it, and the prompt says that it cannot see. A server that does not say is tried; when it refuses and then answers with words instead, it gets words from then on, until ICE restarts (Ollama's OpenAI address refuses with 500, others with 400). Sound is always put into words first. A document in a message goes the documents' way (§14) and as much of its beginning as fits half the memory's room is in this prompt; for a scan or a recording the prompt says it is still being read.

**The reading model** (`src/ingestion/media.py`): `reading_model`, or the background model, or the answering one, whichever can; so nothing leaves the computer. gemma4:e4b takes every picture at about 300 tokens, so a page is cut into pieces of at most `PIECE` pixels as it sees them: first between panels or columns, where a band without letters runs from top to bottom, then between lines. Sound goes to Ollama's transcription five minutes at a time; from a video also a still for each time the view changes, at most one every `video_still_seconds`.

**What is remembered.** The answer does not wait. Before anything is learned from the exchange, `attachments.learn` (in `post_flight`) writes what each picture shows, and every word on it, into the exchange as a third part with the role `document`, and embeds it again: a picture's words are searched like all others and never count as something the person said. The file itself is in the table `attachments`, so a backup, an export and a deletion include it.

**Seen again.** With a later message the model gets up to `pictures_from_before` (2) earlier pictures: those of the three best memories used, and those of the last four exchanges of the chat.

*Measured (2026-12-24, gemma4:e4b, RTX 5090 laptop):* a slanted, noisy page of 646 words: 99.5% right in pieces, 82% in one look (323 words); tesseract 94.9 to 95.7%. A page takes about 18 s, a photo under 1 s for its words, a screenshot with five panels 16 to 44 s. Speech: 176 s in 4.7 s, 299 of 308 words, names often misspelled. **That was a computer's voice**; of a person only seven clips of two words were tried (all right), so longer real speech is not measured. *Not done:* HEIC, pictures inside Word files, slides and PDFs that also have text, pictures in imported chats.

**Validation:** `tests/smoke/test_media.py` 20/20, `tests/smoke/test_pictures_in_chat.py` 8/8, `tests/smoke/test_providers.py` 16/16 (a server that refuses pictures).

### **11.7 Versions of a chat, and a chat begun from another (B6, F13, 2026-12-24)**

**What it is.** A message that is edited, or answered again, starts another *version*: a conversation of its own (`conversations.branch_of`, `branch_until`) that begins with what was said before that message and belongs to the same chat (`version_of`, the first version). Nothing is copied and nothing is thrown away. *New chat from here* is the same without `version_of`: from there on it is a chat like any other. `src/memory/branches.py` holds the rules; `services/chats.py::branch` makes one.

**What each remembers.** A version's *line* is what was said in it, and in the ones it begins with up to where it left them. Everything that means "this chat" reads the line (`said_in`): the last messages, bookmarks, the classifier's context, the length of the chat, earlier pictures, the last sitting. What was said in another version is not used, in no form:

- its exchanges, warm or cold: `exclude_message_ids` in the scope, applied by every leg (`_exclusion_filters`); a habit seen only there is left out as for an excluded chat;
- a fact that came only from there (a fact is visible when one of its sources is);
- that a fact was *replaced* there, or called untrue there: `still_true_facts` in the scope, so "the roof is steel" stays current in the version where only the other one said cedar. If something said here replaced the replacement, that one decides.

**What other chats see.** One version of every chat: the one last written in. Going back to an older version and writing there makes that one count. A version picked by hand (`look_in`, or chosen for the chat) is the one that counts. All of this is worked out when a question comes (`unheard`); nothing in the store is marked, so there is nothing to undo or to get out of step. A store without versions pays one query (0.1 ms); one of 950 exchanges with 21 versions and 466 exchanges left out, 12 ms.

**One chat for the person.** Name, what the chat may remember, its project, documents and "not here" hold in all versions; the list shows the chat once; deleting it deletes all of them. A chat begun from it keeps its own part and loses that beginning, and the preview of the deletion says how many there are.

**How an app gets there.**
- It says so: `instead_of` (the message's id) in the chat request. The id of the new version is in the answer's header.
- It sends the whole chat every time and says nothing (`client_chat.resolve`): `chat_keys` holds for every message the questions before it (`after`) and the exchange it became. Another message after the same questions, when the earlier one was answered, is a version; when it was not answered it is the same message sent again. Two versions with the same questions are told apart by the answer the app sends back. A chat with a new name of its own that begins like a known one, to the letter, is a copy the app made, and begins with it.
- Its own agent answers: `POST /chats/{id}/branch`, then `/memory/recall` and `/memory/keep` with that id. That is what T3 Code's fork and Pi's `/tree` and `/fork` need; both keep the messages, neither has a memory to keep apart.

**Not done.** An edited *first* message is seen only when the app says so: without earlier questions it looks like any new message. The other branches inside a chat imported from ChatGPT or Claude are still skipped (counted, not read). Decisions and tasks noted in a coding project belong to the project, not to a version. Whole-batch summaries (off by default) stay with the conversation they were made in.

**Validation (2026-12-24):** `tests/smoke/test_branches.py` 22/22; tried live with Qwen3.6-35B (an edited message, asked about in both versions and in a new chat) and in the browser.

**Found on the way:** a private chat never read its own last messages (`_recent_turn_rows` left out every private exchange), so a follow-up question there had no context. It reads them now; an open chat begun from a private one still does not.

### **11.8 Several answers at once, and background work that steps aside (G24, 2026-12-24)**

**What waits for what.** Classifying, searching and assembling run beside each other for every message. Two things on the graphics card take turns: the reranker (`_lock`; the second of two messages sent together waits about five seconds for the first one's memories to be sorted) and Ollama, which writes one answer at a time unless started with `OLLAMA_NUM_PARALLEL`. ICE cannot read or set that; the event `waiting` tells an app that another answer is being written, not that this one certainly waits.

**Nothing holds up the web part.** No query and no request to Ollama is made on the event loop between a message and its stored exchange. A test listens to every statement SQLAlchemy sends and fails when one is sent from the loop: it found the reload of an expired row after a commit, which reading the code had not.

**Background work steps aside.**
- `message_arrived` / `message_prepared` around the whole preparation, `generation_started` / `finished` around the writing: `runtime.answering`. An answer written by a model on another server counts only while its memories are looked up (2026-12-26): the card here is free after that.
- A model call of a job (`job_runtime()`, a context variable set by `_call`) is watched every 0.1 s. When someone waits for an answer its connection is closed, which makes Ollama stop, and *the same call* is made again once nobody has waited for a second (`let_answers_finish`). The job itself stays where it is: nothing it has written is lost. That is why the claim pass, which has no yield point (2026-10-17), can step aside too.
- It waits outside the model's lock: the message may need the same model to read a picture. A model call made *for* a message is not in a job and never steps aside.
- While waiting it looks once a second whether any session waits for a row lock. If so it stands down altogether (`JobYielded`) and is queued again: the lock might be its own, and the one who waits the very answer it waits for.
- Work that has waited longer than `background_longest_wait_seconds` is not put off again.
- `JobYielded` is a `BaseException`, like asyncio's `CancelledError`: a worker's `except Exception` cannot turn "stand down" into a default answer. Ten hand-written guards went; the two reconcile questions of `facts.py`, which had none, would have stored "both true".

**The answering model is loaded while the memories are looked up** (`load_ahead`), when the background model or another chat's model has taken its place. Asked for with the smallest size ICE uses, which most answers get; a larger one makes Ollama load again, as before.

**Thinking.** Ollama sends what a model thinks apart from the answer; ICE dropped it, so the person saw nothing for ten to twenty seconds. It is passed on as `reasoning_content`, never stored and never part of the answer. `answer_thinking` (on) or `think: false` for one message turns it off.

**Measured** (RTX 5090 laptop, 24 GB, Qwen3.6-35B answering, gemma4:e4b in the background, thinking off on both sides, one run each):

| First word of the answer after | before | now |
|---|---|---|
| a message one second after the background model was loaded | 17.7 s | 8.5 s |
| a message as it was loaded | 13.4 s | 9.9 s |
| nothing else going on | 7 to 8 s | 7 to 8 s |

A model that thinks, asked the same: first word 12.7 s after its memories were ready, 1.6 s without thinking. Ollama alone, a short question one second after a long one with 8,000 tokens to read each: first word after 5.4 s with one place, 2.7 s with two; the long answer was done after 6.8 s instead of 4.8. Through ICE, both thinking, a short question seven seconds after a 1,500-word story was asked for in another chat: the model began after 52 s with one place, 15 s with two.

**Not done.** Two chats with two large models that do not fit together still take turns, and Ollama loads each again. A second message in a chat whose first is still being answered does not see that answer: ICE's page waits, T3 Code and Pi queue it. The reranker reads for one message at a time: reading for two at once would make both wait as long as the second does now.

**Validation:** `tests/smoke/test_side_by_side.py`.

### **11.9 Topics: what all chats together have been about (R3 1.10, 2026-12-26)**

A topic holds exchanges from any number of chats; an exchange can be in several. `src/services/topics.py` is what a person does with them, `src/workers/topics.py` how ICE fills them, `/topics` the address.

**A topic never limits a search by itself.** Automatic scoping to likely clusters lost 19 of 108 needed exchanges (§6.6), so only a person's choice does it: `subjects` of a chat, or `topics` with one message.
- Several chosen topics mean what is in *any* of them. The chat itself is searched as well, and documents enabled in it.
- Within "everything" or a project a topic narrows. Beside chats picked by hand (`chosen`, or `look_in`) it adds: what is in either.
- A chat kept to itself is not opened by a topic; picking that chat does. A private chat is in no topic and is never read for one.
- Every search leg applies the same filter (`_cluster_filter`), cold storage and facts included.

**How they are made** (job `topics`, every half hour, three minutes at a time):
1. The background model reads the new exchanges of one chat, twenty at a time, and writes one line per subject: which messages, its name, what it is about. A long chat is told what it was about before, so that "continue" goes on with it.
2. The lines, not the messages, are embedded, with an instruction (`SAME_AREA`) and grouped: to the topic whose lines are nearest on average, if at least `topics_alike` (0.62), otherwise a new one. Topics that have grown alike are joined.
3. The model names a topic when it holds 2, 4, 8 ... subjects, unless the person named it.

**What the person did holds.** `topic_says` keeps what was put in or taken out. A joined topic only points to the other (`joined_into`), so parting gives back exactly what each held; a removed one is hidden and what comes near it goes nowhere. A correction moves the lines too (`teach`), so that what is like it goes the same way later. A topic made by hand is filled from what was already said (`topic_fill`: the model picks among the 120 nearest subject lines). That starts at once and not after quiet minutes, because the person is looking at it; an answer being written still goes first (`AT_ONCE`).

**Ways that were tried and dropped** (three public stores):
- grouping the messages themselves: "continue" is nearest to "continue"; 13 and 6 groups across chats, some alike only in form;
- asking the small model for the topic directly: "Miscellaneous", and one story in fifteen topics; asking it for the area first: "Interests", "Work", or the example from the prompt;
- the classifier's saved labels as a second hint: the topic labels of two subjects just under the cut overlap by 58 to 59%, and these are pairs like car cleaning and jeans care; of those above it some that belong together share none (electric cars, car accessories). Eleven labels are too coarse. The kind of request (`intent`) is no nearer for alike subjects than for others;
- filling a hand-made topic by showing the model the messages: it put jokes under "selling old things"; shown the subject lines it picks right;
- GraphRAG's written report per group as what is searched: a topic answers from the exchanges themselves.

**Measured** on two public stores of about 50 short chats and 270 exchanges each:
- 51 and 46 topics, 12 and 8 of them across chats (travel, cars, career documents, clothes, recipes, collections); the rest are chats about one thing. A story store of 78 chats gave 20.
- A larger local model (Qwen3.6-35B), shown a message and six topics, picked the one it was filed under in 74 of 80 and 78 of 80 (guessing: 13 of 80).
- Without a choice nothing changes: for 24 messages the search returned the same 1,748 pieces, in the same order with the same scores, by the code before and by this one with 31 topics present.
- With a topic chosen every recalled exchange was inside it (11 of 11, and 13 of 13 with two chosen; without a choice 10 of 14 were about it).
- Sorting 270 exchanges took the job 46 seconds, a topic made by hand is filled in a few seconds.

**Not done:** levels ("cooking", inside it "bread"); the graph of people and things as a second signal, not needed so far; a screen (3.4).

## **12. Coding ICE (E-coding core, 2026-07-18)**

**Added with roadmap E1+E1b+E9+E3+E4+E8 (commit `fe8df63`, migration `c4e9b7d15a20`; folds E2/E6).** ICE's second mode: memory for *projects* — a registered repo root whose code structure, facts, decisions, tasks, and conversations hang off one `projects` row. The governing distinction is **earned vs derived memory**: conversational codex entities remain earned (irreplaceable, decaying, corroborated); everything the coding core writes into the graph is **derived** — regenerable from source, decay-exempt, journal-free (no CodexEvents — a re-parse writing thousands of events would bury T-track's signal), bulk-rebuild safe, and invisible to conversational retrieval unless the query's project is attached. One codex, namespaced — the partition is columns + filters (`codex_entities.project_id`/`source`, `codex_edges.source`), never a second store.

### **12.1 Projects, tasks, decisions (E1)**

Tables: `projects` (name, slug, multi-root `roots TEXT[]`, `settings` JSONB — ignore globs, `hook_installed`, `unreachable` flag), `project_state` (goal, current_branch, last_task_id, last_session_at, last_reconciled_commit), `tasks` (title/status pending|active|done|dropped, or `left`: noticed by ICE, §12.4; commit_hashes, files_changed, source_batch, said_done_at; `updated_at` drives staleness), and **bi-temporal `decisions`** (decision/rationale/alternatives_rejected/files_affected, `decision_type ∈ decision|constraint|incident`, embedding vector(1024), valid_from/valid_until/`superseded_by` — supersession is first-class, no event journal needed; `source_batch` is G17 provenance). `daily_checklist` is a SQL **VIEW** over open tasks + a 14-day staleness flag, not a table. Conversations attach via `conversations.project_id` (`scoping.set_scope(project=…)`; incognito conversations refuse attachment). `src/services/projects.py` is the one operation surface (E0 pattern): registration/bootstrap, status, goal, tasks/decisions CRUD, commit notification, session-start rendering; adapters are `scripts/register_project.py` (CLI), `ice_control`'s `project_*`/`decisions_*`/`task_*` actions (MCP), and the thin `POST /user-control/projects/{ref}/commit` endpoint (the hook's target).

### **12.2 The code graph (E1b) + project facts (E9)**

`src/coding/code_graph.py::CodeExtractor` reads Python with its own `ast` and, since 2026-12-26 (R3 2.4), **TypeScript, JavaScript, Go, Rust, Java, C, C++ and C#** with tree-sitter (`src/coding/languages.py`: one reader, one row of a table per language).
A Python module keeps Python's name for it (`src.memory.facts`), any other file is named by its path (`apps/web/src/store.ts`, a thing in it `apps/web/src/store.ts:save`). Kinds beside module, class and function: `interface`, `type`, `enum`, `constant` (top level only).
**Which files:** what git lists (`ls-files -co --exclude-standard`) without hidden folders and libraries; the fixed list of folder names (`data`, `models`, `build` …) applies only where there is no git. A file over 2 MB is taken for a made one.
**Imports** lead somewhere in TypeScript and JavaScript (`languages.Places`: a file beside it, another package of the project by its `package.json`, a short name of `tsconfig.json`) and in C and C++ (`#include "…"`); in Go, Rust, Java and C# a call into another file is linked only
when one function of the project has that name (0.6). A name imported from a library is never linked to a thing of the project that is called the same.
**Two names in one file that differ only in case** (`Memory`, `memory`) are both kept, the second under `module~2`; before, the second stopped the whole map. **Speed:** the project's names are read once per sync and links written together: ICE's own repo 20.0 s before, 1.6 s now, with the same 3,217
things and 5,775 links. *T3 Code, 9,548 files: 112,754 things, 146,731 links (95% sure), 58 s and 650 MB the first time, 1.4 s for one changed file.* `tests/smoke/test_code_languages.py`, `test_code_map.py`.
**With Docker** ICE sees only what it is lent: `ice code add FOLDER` writes the folder into `compose.override.yml`, read-only and under the same path, so that an agent's folder is recognised, and registers the project (`tests/smoke/test_ice_code.py`).

Entities: modules/classes/functions, canonical `"{project_slug}:{module}.{qualname}"` (casefolded; display name in properties), `entity_type` from A7's existing vocabulary (`module`/`class`/`function`), **pointers only** — file_path, line_start/end, signature, docstring **first line** — never source text. Code entities carry `source='static_analysis'`, deterministic uuid5 ids (canonical-stable across re-parses, so inbound cross-file edges survive incremental syncs), empty `aliases` (conversational `get_or_create_entity` can never re-attach a chat mention to a code row) and NULL embeddings (name/scope-resolved; the maintenance agent's cosine channel skips them via its source filter). Edges: `imports` (module→module, project-internal) and best-effort static `calls` (same-module names, imported names, `self.`-methods, dotted-module attributes — no type inference), **resolved 1.0 vs heuristic 0.6 encoded in `extraction_confidence`** (codex_edges has no properties column; heuristic = less-trusted extraction is A3-consistent), all `confidence='active'` under the deterministic per-project batch `uuid5(NAMESPACE_URL, "ice:code-graph:<project_id>")`. Sync is incremental delete-and-recreate per changed file: surviving canonicals update in place, vanished symbols/files hard-delete with their edges (derived memory is regenerable, not history), outgoing static edges rebuild per file; parse errors keep the last good map and stamp `properties.parse_error` on the module unit; default ignore set + per-project `settings.ignore`; 20k-file bootstrap cap; the heuristic ratio is logged at bootstrap (empirical deferral: >60 % on ICE itself ⇒ tighten to imports-only).

`src/coding/project_facts.py` (E9; E6's OKF adaptation settled here): six deterministic parsers — dependencies+versions (pyproject/package.json/go.mod/Cargo.toml, uv.lock resolution), DB schema (`__tablename__` ast scan + alembic head), run/test/build commands (Makefile/npm scripts/entry points), config surface (BaseSettings fields + `.env` **key names, never values**), infrastructure (compose services/images/ports), data shapes (`*schema*.json`) — each ONE `codex_entities` row: `entity_type='project_fact'`, `source='derived'`, structured properties + human description + file pointers, re-derived **hash-gated** (content_hash over source files; the reconciler passes changed_files so untouched parsers are skipped).

**Visibility (the D3 rules, wired through the orchestrator):** `retrieve()`/`_wide_net_fallback` set `self._scope_project_id` from `scope["project_id"]` (the `_active_timescope` pattern); `_entity_source_filters()` (SQL, applied in exact/similarity/payload matching and enumeration) + `_entity_visible()` (python, applied at traversal expansion) admit conversation entities always and derived entities only for the attached project; `_codex_scope_sets` grants project-scoped queries the **code-graph allowance** — the project's derived entity ids ∪ the deterministic static batch id — and never falls back to unscoped when a project is attached. Scoped rendering shows derived entities' full pointer payloads (they're built from the project itself — the leaks-other-conversations rationale doesn't apply).

### **12.3 Reconcile-on-commit (E3) + reconcile-on-read (E11)**

Commit is the semantic signal; polling is the fallback, never the design. Registration **offers** a post-commit hook (consent-gated, never overwrites a non-ICE hook): the hook curl-POSTs the commit to `/user-control/projects/{id}/commit` → `notify_work_unit("commit", …)` → the handler (registered in `create_core()`) enqueues the `project_reconcile` cpu-lane job; when the POST fails (app down) the hook writes `$GIT_DIR/ice_pending_commit`, which the `project_poll` job (600 s) consumes along with plain HEAD drift — declining the hook costs at most that poll lag. `reconciler.reconcile_project` per commit-range since `project_state.last_reconciled_commit`: (1) `git diff --name-only` → incremental E1b re-parse of the changed files the map reads (unknown base — force-push/history rewrite — ⇒ full re-parse; branch switches are covered by the commit diff); (2) hash-gated E9 re-derive; (3) commit + file linking to the active task (status `active`, else most recent `pending`); (4) every commit message of the range is read for what it settles (§12.4), with the time of the commit — enqueued to the **gpu-lane** `decision_extract` job (the reconcile job itself never calls the LLM); (5) state advance (head, branch, updated_at). Unreachable roots flag `settings.unreachable` — tools report it rather than serving a stale graph as current. Stale-work detection is deliberately NOT here: the maintenance agent's `stale_work` detector (§8.9) re-derives it from the tasks table on the agent's cadence.

**Reconcile-on-read (E11, 2026-07-19, commit `548b433`) closes the gap both commit triggers share:** they anchor on HEAD moving, so large in-session work *without commits* never reconciled and the graph silently drifted from the working tree. `reconciler.freshen_working_tree(db, project)` is the pull-based fix — the graph is guaranteed correct at the moment it's queried (the only moment it matters), with zero idle cost (chosen over an always-on file watcher; the function is the seam if Z1's latency numbers ever justify a debounced `watchdog` push upgrade). Pipeline: `git status --porcelain` cheap gate → the dirty files the map reads (renames contribute both sides; deletions flow through `sync_files`' file-gone path) → throttle (skip when the `(path, mtime, size)` digest is unchanged since the last freshen, or inside `reconcile_on_read_min_interval_seconds` [2.0 s] — a burst of agent reads costs at most one `git status` per window) → the **existing** incremental `sync_files`. It **never advances `project_state.last_reconciled_commit`** — that stays a commit concept; the next real commit's `reconcile_project` re-runs over the same files idempotently. The gate lives in the **service layer only** (E0 rule — every adapter inherits it): `graph.where_symbol` (project resolved per D3: explicit `project` arg → the symbol's `slug:` prefix → the sole registered project → freshen nothing, bare cross-project lookups stay commit-fresh), `retrieval_svc.context_for` under a project scope, and `render_architecture_doc`. Episodic reads (`ice_recent`, `conventions`) never trigger it. Concurrency (D4): `sync_files` opens with `pg_advisory_xact_lock(hashtext(project_id))` — the choke point every writer path (read-freshen, commit reconcile, bootstrap `full_sync`) funnels through, so at most one reparse per project across the app + any `ice-mcp` process; the lock releases at the method's commit. Freshen failures roll back and log (`freshen_failed_read_stays_commit_fresh`) — a read is never broken by its freshness gate. Kill switch `reconcile_on_read` (default on) restores commit-fresh behavior. Validation: `tests/test_reconcile_on_read.py` 16/16.

### **12.4 Session-start block (E4) and the rationale layer (E8)**

`projects.session_start_data/render_session_start` build the where-was-I block — goal/branch/last task, where the last session stopped, what is left, traps (below), `git diff --stat` since `last_session_at` (reflog `HEAD@{date}`, error-tolerant), open constraints, ≤3 pending/stale tasks, ≤3 freshest decisions. One renderer, two adapters: the chat assembler prepends it (`=== PROJECT SESSION START ===`) only when the turn **opens a sitting** (preflight gap check against the conversation's latest turn; `last_session_at` advances once per sitting), and the `ice://session-start` resource appends per-project blocks. Registration bootstrap = full E1b parse + E9 derive with a printed report; git-log replay is recorded but off by default (F10's importer honors it later).

**Where it stopped, and what is left** (`src/workers/open_work.py`, `projects.stopped`, R3 2.6, 2026-12-27). Two things, because neither is enough alone:
- *The last exchange of the project, as it was said* (`project_stopped_tokens`, 250: whole when it is short, else its beginning and, longer, its end). Not a summary: in a study of agents that go on with another's work, the raw record of it saved the next one more steps (−59%)
  than structured notes (−44%), which leave out what turns out to matter (Handoff Debt, arXiv 2606.02875). There at once, also when the background work has not run yet. A private chat, and the chat that asks, are never "the last session".
- *What was begun or agreed and not finished, in whatever session.* After each exchange of a chat in a project one background call names it, and says for the up to eight open things nearest to it in meaning whether this exchange finished them or the person no longer wants them. A second call checks what the first one named, and takes out offers, rules and what is done: one false entry sent an agent looking for the wrong thing. What is left becomes a task with the status `left`,
  shown newest first (`project_left_shown`, 5) under the date and the beginning of what the person said then; not touched for `project_left_days` (30), it is kept and no longer shown. A thing noted again (≥ `open_work_same_threshold`, 0.9 alike) takes the newer words: "13 warnings", then "9 warnings".
- **The assistant's word closes nothing.** "Done" sets `said_done_at`, shown as *said to be finished, not committed yet*; the next commit closes it, a commit's message can finish one too, and the person can with `/tasks done 2`. A project without a folder has no commits, so there the word is enough. What the person planned
  (`pending`, `active`) ICE never drops.
- An ICE chat in the project is also told which files are changed and not committed; an agent sees that for itself.

**Traps** (`decision_extractor.offer_traps`, `projects.make_trap`, `/traps`). After new rules, one more call asks for each whether something had gone wrong that led to it, what, and how it showed. If so, one waiting question goes to the person (`review_queue`, `trap`, once per rule). The rule holds either way; a yes makes it an `incident`: it is listed at the
start of a session, and wherever it is given it carries "(It went wrong before: …)". No answer keeps nothing on the list.

**What is settled in a project is noticed without any fixed phrase** (`src/workers/decision_extractor.py`, E8, rewritten 2026-12-26). After each exchange of a chat in a project, and for each commit message, one call on the background model says what kind it was: *nothing*, *one change*, or *from now on*; only the
last gives rules, each with its reason and the files named. Until then a message was read only when it held one of about 40 English phrases ("we decided", "going with", "never touch"): of twenty exchanges of a coding project with thirteen that settle something, none was noticed. Now 12 of 13 are, 8 of 10 in a set
of another project (German, commit messages) and 11 of 12 in a third (repairs that taught something); both were written before any wording was tried. Of 27 that settle nothing, 4 gave a rule, true but not needed. About 0.8 s each with gemma4:e4b. Naming the kind first is what keeps small talk
out: asked for rules straight away, the same model made rules out of 9 of 16. The call goes out without ICE's usual sentence "You output exactly one JSON object" (`make_llm_decider(system=None)`): with it, and the schema that forces the form anyway, only 24 of the 35 were found.

**One way to write a decision**: `decision_extractor.reconcile_and_insert`, for what is read from chats and commits and for what a person or an agent enters (`projects.decision_add`). Alike ≥ `decision_duplicate_threshold` (0.95), same kind, same files: the same one, nothing is asked. Otherwise the up to five in force that are
nearest in meaning (≥ `decision_conflict_threshold`, 0.6) go to the facts' own question in one call (`fact_extractor._ask_many`: the same? can both be true? about the same thing?). The same: not kept twice, but a limit the person gives is kept beside a rule that says the same. Not both true and about the same thing: the old
one is closed (`valid_until`, `superseded_by`) with an audit row `decision_supersession`, and `review.undo` brings it back. No answer from the model: both stand, with a warning. A decision carries the time it was said, and one read late never replaces a later one (*outdated*, kept as history).

**An older fact that a decision has changed says so** (`mark_changed_facts`, `codex_facts.changed_by`, 2026-12-26). Facts are only compared with older facts of the same speaker, so "the accountant wants tabs" (the person) stayed *current* after the assistant had moved to semicolons and the person had taken it. Now a new decision is laid beside the eight
facts of the project's chats that are nearest in meaning, older than it and not from its own exchange, whoever said them (one background call; job `decision_facts` when a decision is entered by hand). A fact that says otherwise is not closed: it is shown as `[Fact; user, asserted; DATE; changed DATE] … (since then settled instead: RULE)`, following
the decision's own replacements, and plain again once the decision is withdrawn (`changed_since`). A fact already marked by a decision in force is not asked about again. The question makes the model write what was so *then* and what is so *now* before it judges: asked yes or no, it said "no" to all but 3 of 13 changed facts. Over the examples tried, 25 of 28
changed facts were found and 2 of 65 others marked wrongly.

**What was decided goes with every message in the project** (`projects.settled`, `chat_rules`): the person's limits, then the decisions nearest in meaning to the message, as far as `project_rules_tokens` (800) reach; in the prompt under "What holds in this project", and first in what `ice_context` returns. What was settled in one exchange stands together under the beginning of what the person said then: a rule read out of an exchange may say "the file" without saying which, and asking the model to name it did not help. Before, only the
three newest were shown, once at the start of a sitting. Limits are only given by hand (`/rules`, `ice_project` "limit", `POST /projects/{project}/decisions`); a file named in the task still puts its limit first (`constraints_for_task`, only within the project that was named).
`graph.render_architecture_doc` (`ice_control action=arch_doc`) writes the project down as a view: modules, decisions with their reasons, limits, conventions, the last 15 commits.

### **12.5 Coding-mode routing (E2/D11) and validation**

A project-attached conversation resolves its retrieval scope to the project's non-incognito conversations (`scope["conversation_ids"]` — the episodic legs' list-capable `_conv_scope_filter`, C6's seam shipped early, single-conversation behavior byte-identical) ∪ the code-graph allowance; B2 gains `coding_scope` → `ltm_bump_coding` (+0.7, breakdown-logged, bump-not-force). Procedural patterns extracted from project conversations carry `project_id` (conventions); project-scoped patterns are invisible outside their project and pass batch scoping inside it. Since C9 (2026-07-19) a project-attached conversation also **inherits the project's slot tier**: `[PROJECT · conventions/project_context/pending_items/guidance]` render in its PERSISTENT CONTEXT block automatically (§3.5/§7.2) — the standing-context counterpart of the retrieval allowance. Coding classifier labels wait for B1's single bundled retrain.

**Validation (2026-07-18):** `tests/test_coding_core.py` 46/46 — all spec §5 checks 1–12 over the committed `tests/fixtures/mini_repo/` fixture (copied to scratch, git-inited; live DB, self-cleaning, LLM stubbed, decision embedder monkeypatched to fixed vectors); regressions: maintenance agent 43/43, runtime 49/49, services 48/48, mcp 21/21, timescope 61/61, session-scoping 13/13, memory-decision 31/31, router parity 31/31, smoke 69; migration downgrade/upgrade round-trip.

### **12.6 The project's own documents (R3 2.5, 2026-12-26)**

`src/coding/project_documents.py`, table **project_passages** (migration `d2f6b8a13c75`): README, `docs/` and the rules files for agents, so that what they say is found from a chat or an agent in the project. ICE reads the files and never writes one.

**Not the way of §14.** A file somebody hands over becomes a conversation, with summaries and facts by the background model, about 6 s a section. A project's documents change with the work: facts taken from them would go on being told after the file says
otherwise, and a repository of 6,000 passages would keep the model busy for ten hours. So nothing is derived. The file is what is right, the table can be thrown away and read again, and no background job (summaries, topics, fading, notes) ever sees it.

- **What is read:** Markdown, reStructuredText, AsciiDoc and Org files that git lists, so not what `.gitignore` leaves out. A link is not followed, and nothing outside the folder is read. Up to `project_document_max_kb` a file and `project_passages_max` a project,
  with a WARNING beyond. Not read: PDF, HTML, `.txt`; they can be added to a chat by hand (§14).
- **Cutting:** at headings, each passage with the headings above it and its line. Small neighbours of one chapter stay together, a long part is split between sentences, a split table keeps its first two lines in each part. About `project_passage_tokens` each.
- **Kept right:** looked at on a commit, every ten minutes, and before an answer in the project (`projects.documents_now`, `freshen_working_tree`). The dates and sizes of the files are compared first, then their hashes; a passage whose words are the same keeps its
  vector. So an edit, an undone edit, another branch and a deleted file are all seen without a commit. While somebody waits, at most `project_documents_while_waiting` new passages are read; more are left to the background job, which commits every 300
  passages and stands aside when the person comes back (`JobYielded`), going on from there.
- **Search:** one more leg, `_documents_leg`: the nearest `project_documents_candidates` by words and by meaning, which then stand beside the memories before the reranker. Only when the chat or the agent is in the project; not when the message names a chat or topic to
  look in, and not when it asks about a time. A passage reads `[From the project's file docs/x.md, line 42, under "…"; last changed 2026-03-04]`; `file` in the answer's list of used memories has path and line for an app to open. The date is the file's last commit, or its
  own where it differs from it.

**Measured** (Pi's, T3 Code's and ICE's own documents, 1,394 passages; 34 questions in other words, written from passages drawn at random before any search had run; only that one passage counts as right): it is among the 20 looked at for 26 questions, and after the reranker within the first
1,000 tokens for 18. Passages of 200 tokens: 23 and 18; of 550: 27 and 15. Reading costs about 100 passages a second on the card, a search 6 ms, the reranker about half a second for twenty.

`projects.project_status` and the block at the start of a sitting name the documents. Tests: `tests/smoke/test_project_documents.py`.

## **13. Ingestion Engine (F10/F14 conversation import, 2026-07-20)**

`src/ingestion/` is **one replay engine, several front-ends**: it re-lives an exported chat history *through the full pipeline* (post-flight density/summary → codex → procedural → clustering → C4/batch summaries) so the result is mature memory, not a searchable archive. It is the **sibling of G23's `scripts/ice_import.py`** — that path is the id-preserving STATE-COPY (`kind: state-copy`); this one is REPLAY (`kind: replay` on the `ImportRun`). The store was empty at 1024 after the C17 wipe; F10 is its first real filler.

### **13.1 The engine (`importer.py::import_conversations`)**

`import_conversations(db, runtime, source: Iterable[NormalizedConversation], policy, *, run_id, classifier, embedder, llm, deadline, progress_cb) -> report`. For each conversation in turn: consecutive same-role messages merge, then messages pair user→assistant (a trailing user turn pairs with an empty assistant half; a leading orphan assistant turn is skipped + counted). Each pair is **stored with `store_turn_async` parity** — `raw_text = "User: … \n\nAssistant: …"`, embedding of the **user half only** via the ONE `src/memory/embedder.py::get_embedder()` (native 1024, never truncated), tags/`context_reliance` from the live classifier when supplied (else `Zero_Shot`), and the session resolved by `resolve_session_id` **from the ORIGINAL timestamp** (so historical sittings fall out of the gap logic for free) — then the real `post_flight.evaluate_turn` runs as a direct call (which itself chains chunking/codex/procedural/decision per C7). A finished conversation is clustered (`run_cluster_assignment(conversation_ids=[cid])`); the whole run ends with C4 conversation summaries over exactly the touched conversations + a batch-summary pass. Original timestamps are **sacred** (T-track): they are never rewritten to import-time.

**Idempotent + resumable (D4).** A conversation's normalized-content hash is its key: a fully-replayed conversation is recorded in `import_conversations` (hash PK) and skipped on re-run; a mid-conversation kill leaves no hash row, so it re-runs and its per-turn keys — `sha256("ice-import:{conversation_id}:{turn_index}:{pair_hash16}")`, with `conversation_id = uuid5(NS_ICE_IMPORT, "{provider}:{source_id}")` — dedupe the already-stored prefix. Deleting an imported conversation later (C10) leaves the hash tombstone: a re-import does not resurrect what the user forgot.

**Findable first, learned from afterwards (2026-12-23).** The engine makes two passes: every exchange is stored (one real export, 733 exchanges in 107 chats, took 26 s without the classifier), then each goes through `evaluate_turn` in the same order as before. The habits writer therefore reads a sitting only up to the exchange in hand. Time is checked per exchange, so one long chat no longer holds the graphics card past its slice; a person coming back stops the job without marking the exchange failed; `done_turns` counts the whole run. After a restart a run still marked `running` goes on by itself (`recovery.py`). A preview lists the chats, each with a `key`; `only` takes the chosen keys and is kept in the run's `report`.

### **13.2 Format adapters (`formats.py`)**

Each returns a `NormalizedConversation {provider, source_id, title, turns:[{role,text,ts}], …}`, pure and golden-tested against committed fixtures: **ChatGPT** (`mapping` tree flattened along the `current_node` parent chain), **Claude** (`chat_messages` including abandoned edit-branches → the current path is the parent chain of the latest-created leaf; empty `text` falls back to joined `content[]` text blocks, thinking/tool blocks dropped), **DeepSeek** (mapping tree with **no `current_node`** — at a branch follow the child whose subtree has the latest `inserted_at`; dialogue lives in `fragments` REQUEST/RESPONSE, THINK/SEARCH/TOOL_* dropped), and **generic JSONL** (`{role, content, timestamp[, conversation, title]}` per line — the escape hatch). Other branches are counted (B6 territory), not imported. Garbage/missing timestamps get per-conversation monotonic synthesis from whatever anchors exist (flagged in the report). Unknown structure → error naming the supported shapes. *(FINAL's lme/synth replay adapters relocate here when FINAL is built — spec §5.)*

**Gemini (`gemini.py`, 2026-12-23).** Google Takeout's "My Activity" for Gemini Apps, the web page it gives by default or JSON: single exchanges, newest first, with no word on which chat each was in. Exchanges less than `session_gap_minutes` apart become one chat, so two chats held at once come out as one. Answers go back from HTML to markdown (code, lists, tables), names of sent files stay on the prompt, the files themselves are not read. Times are read or refused, never guessed: a month in digits or in another language's words makes the page unreadable and the message asks for JSON. "IST" is taken as India. Tried on one real page (200 entries, 188 exchanges, 36 chats); the JSON form only on made-up files.

**Zip.** The file providers send, read as it is: every `.json`, `.jsonl` and `.html` in it is tried by its shape, not its name (ChatGPT splits its chats over several files), chats found twice are taken once, anything else is passed over. What comes out is counted and stopped at `import_unpacked_max_mb`. The counts of a run are exchanges, as the engine stores them (they were messages, which doubled the time estimate), and an imported chat keeps its title.

### **13.3 Decay policy at import (`compute_decay`)**

Per-turn score computed closed-form at insert, with per-day rates read straight from `settings.decay_daily_unaccessed` / `_creative` (0.95 and 0.99/day, 0.3 floor). **Until G9 this raised `decay.py`'s per-cycle constant back to the power of CYCLES_PER_DAY to recover the daily rate; the daily rate is now the stored form, so the round trip is gone**. **`hybrid` is the default** (user decision): turns ≤30 days old get `preserve` semantics (score 1.0 + a 14-day self-expiring immunity window), older turns fast-forward with aging counted *from* the 30-day threshold — a smooth ramp, so a month-old chat arrives fresh, a year-old one arrives aged, a long-running one gets an aged head + fresh tail. The trio stays selectable: `preserve` (all fresh + 14-day immunity), `fast_forward` (all aged to real date), `fresh` (all 1.0, no immunity). Fast-forwarded non-creative scores floor at `COLD_THRESHOLD` (0.05) so the importer never deletes a row it just created — the next natural decay cycle takes truly-dead rows cold. The immunity window is the new **nullable `episodic_memory.decay_immune_until`** column; `decay.py`'s three decay UPDATEs skip rows whose window is still open (`decay_immune_until IS NULL OR < now`) — self-expiring, no sweeper. (`decay_immune` stays the permanent flag bookmarks own.) F14 raw-dump turns carry the new **`ts_provenance = 'synthetic_raw_import'`** column (vs `'original'`) so T-timelines caveat their synthesized dates.

### **13.4 Raw-log extraction v2 (`raw_slicer.py`, F14)**

For a roleless/timeless text dump: slice at word boundaries into ~2,000-word windows with 200-word overlaps (the shared C2 `chunk_text`); extract turns per slice with one bg-model call; **one open seam call per adjacent pair** reconciles the overlap (the model sees slice A's boundary turns + slice B's head + the raw overlap ONCE and returns the corrected boundary — replacing v1's cold-chunk speaker-guessing); dedup on a normalized-alphanumeric hash across the dump; synthetic timestamps END at the file mtime, spaced 1/min backwards. Output is a `NormalizedConversation` into the same engine. Empirical deferral: if boundary errors show in >10 % of spot-checked seams, raise the overlap to 400 words before touching the prompt.

### **13.5 Service, runtime job, adapters**

`src/services/ingestion.py` is the E0 service (`start_import`, `import_status`): it validates input, prints the D5 cost estimate (~6 s/turn), enforces **one import at a time** (a stale `running` `ImportRun` — heartbeat older than 10 min — is auto-aborted first), and either replays inline (no runtime — CLI/tests) or hands off to the runtime's **`import_replay` gpu-lane job** (§8.1) which slices ~10 min per dispatch and re-enqueues, yielding to live chat. Three adapters over the service (E0 parity): REST `POST /user-control/import` + `GET /user-control/import[/{id}]` (§10.1), `ice_control action="import_status"` (§11.2), and the foreground CLI `scripts/ice_replay_import.py` (boots `create_core(start_runtime=False)` for the store_meta guard + classifier, replays inline). Schema: `import_runs` (lifecycle + counters + report JSONB) and `import_conversations` (hash ledger), migration `69873bf8e0c8`.

**Validation (2026-07-20):** `tests/test_ingestion.py` 36/36 — spec §4 checks 1–6 over committed synthetic fixtures per format (live DB, stub embedder + module-attr LLM stubs, snapshot-diff cleanup, never truncates): golden adapters (branch/thinking/empty-text handling), end-to-end replay (original timestamps, gap-derived sessions, codex/procedural/cluster rows, C4 summary), 100%-hash-skip re-run with zero duplicates, the decay trio + hybrid + the `decay_immune_until` window regression, the F14 slicer (word-boundary slices, stubbed seam, planted-duplicate dedup, synthetic-time provenance), and the service lifecycle. Real-export dry-runs confirmed the adapters on the user's own Claude (68 conversations/882 turns) and DeepSeek (9/1245) files without importing them. Regressions: longevity 26/26, c10_c11 56/56, c4_c9 28/28, services 48/48, mcp 21/21, timescope 61/61, smoke 82.

## **14. Documents (C12a, 2026-07-28)**

### **14.1 A document is a conversation**

An ingested file becomes **its own conversation** (`conversations.kind = 'document'`) whose turns are its sections; the `documents` row (§3.4) is the registry entry pointing at it. This is the load-bearing decision, and everything else follows from it rather than being built: C6 scoping and exclusion, C4's per-conversation summary (which for a document conversation simply **is** the document summary — the top of C3's raw → summary → abstract hierarchy), C2/C3 chunk-level retrieval, C5 clustering, and the codex/procedural extraction chain all already operate on conversations and turns. There is **no document retrieval leg** and no parallel store.

Pipeline (`ingestion/documents/`): `parsers.py` extracts text with whatever structure the format carries (PDF pages, DOCX headings, PPTX slides + speaker notes, XLSX sheets, HTML, plain text and source files) → `ingest.build_sections` splits blocks with the **shared C2 chunker** (markdown headings are already hard boundaries there, C3), never merging across a block so a section never straddles a page or heading → `ingest.ingest_document` replays each section like F10's importer does a turn: store with a real timestamp, `evaluate_turn(..., source_kind="document")`, then cluster the conversation and write its summary. Sections are stamped one second apart from the file's mtime, so ordering is stable and `resolve_session_id` puts the whole document in **one session** (C5's session affinity then treats its sections as siblings). Each section's stored `raw_text` carries a one-line provenance header — `[spec.pdf · p.12 · section 3/40]` — deliberately *inside* the text so BM25 finds the filename, the assembler renders it unchanged, and `reembed._episodic_source` reproduces it deterministically.

`evaluate_turn`'s `source_kind="document"` changes exactly two things: `lossless` is **forced true** (the chat gate is `has_code or is_creative or entropy ≥ threshold`, and `has_code` reads the assistant half a document does not have — so a low-entropy page of a specification would silently never reach the knowledge graph, which is the thing C12 exists to fix), and the summariser stops claiming the text is a user/assistant exchange.

⚠ **Sections are NOT flagged `is_document`.** It looks correct and makes them invisible: the vector leg excludes `is_document` rows on the assumption that chunks are searched instead (§6.1), but a section is already chunk-sized, so `run_chunk_turn` returns zero chunks for it and the row is represented nowhere at all. Document-ness lives on the *conversation's* kind, which is what scope resolution reads.

### **14.2 Opt-in visibility, and it is a live toggle**

A document's **text** is never part of an unscoped read. On upload it is enabled in the uploading conversation and nowhere else; any conversation may enable it later, and `enabled` is a **live switch** — on for the next few prompts, off when the work is done, taking effect on the next turn.

Enforcement adds no new predicate anywhere. `scoping._apply_document_visibility` expresses it in C6's existing vocabulary: under a **closed-set** mode (manual / project / attached) the enabled document conversations are *added* to `scope["conversation_ids"]`; under **auto** every not-currently-enabled document conversation is added to `scope["exclude_conversation_ids"]`, which `_exclusion_filter` already applies to every episodic leg. A hand-set exclusion still wins over an enable (C6's rule that an exclusion has no hidden precondition). **Incognito refuses documents outright** — `none` means "reads only itself", and the service raises rather than carving a hole in the one scope rule a user is entitled to trust (same precedent as E1 refusing project attachment).

### **14.3 Knowledge promotes; text does not**

The two are scoped differently on purpose. Once a **second distinct conversation has ever enabled** a document, `documents.knowledge_shared` latches true and the codex/procedural facts extracted from it are visible everywhere, permanently — reaching for a document twice is the signal that it is real working knowledge rather than a one-off dump. Its **text stays opt-in forever**, which is what keeps a 300-page manual out of chats that never asked for it. The latch does not reset when both conversations switch off; un-sharing is C10's delete, whose cascade already demotes edges only that source supported.

That split needs its own key, because the deny set can no longer be derived from the text exclusion: `_resolve_exclusion_sets` reads **`scope["exclude_knowledge_conversation_ids"]` when present** and falls back to `exclude_conversation_ids` otherwise, so every C6-only path stays byte-identical. C6's every-event rule still applies on top — an entity evidenced by both a hidden document *and* a normal chat is never denied.

### **14.4 Kind detection: content, not typography**

A blob is either a **document** or a **transcript of a conversation**, and they have different destinations (sections of a document conversation vs. F14's amnesia slicer producing a ghost conversation with real roles). An **explicit `kind` always wins** — the UI choice (F-owed), the CLI flag, the REST/MCP field. Only when nobody says does `documents/kind.py::detect_blob_kind` ask the background model over a head+middle+tail sample.

This replaces `post_flight.py`'s `raw_text.count("Assistant:") >= 3`, one of the two G28 bets that write a *permanently wrong record*: it files a transcript labelled "Me:"/"Bot:" as a document, and a prose answer quoting "Assistant:" three times as a document too. ⚠ **The same standard applies to the replacement** — the invariance evidence is `tests/test_documents.py` check 14 (one transcript written three ways agrees; prose containing the literal label does not flip), and G28's probe set inherits it. On model failure the answer defaults to **document**, deliberately: a document mis-run through the slicer is *mangled* (invented turns stored as memory), while a transcript read as a document keeps its text intact and only loses role structure.

### **14.5 Formats, and where OCR lives**

Parsers are **wheels only** (`pypdf`, `python-docx`, `python-pptx`, `openpyxl`, pandas, `beautifulsoup4`; `pypdfium2`, `pillow` and `av` for pictures of pages, pictures and recordings), no program to install beside ICE. Legacy `.doc`, `.rtf`, `.odt`, `.epub` and HEIC are refused with a message naming what *is* supported, and so is a PDF with nothing on it.

**What only a model can read (2026-12-24):** the pages of a PDF that are a picture (fewer than ten words of text and an image on the page), pictures, sound and video. `parse_file` without a `Reading` only counts these pieces (`waiting`, and about how long they take), so sending a file never waits for a model. The job `ingest_document` reads them (`src/ingestion/media.py`, §11.6), one page or five minutes of a recording at a time, and keeps each in `documents.read_so_far`: after a restart, or when the person comes back or other work waits (`step_aside`, the job yields), it goes on after the last piece. A section of a recording is named by its time ("0:00 to 5:00"), and each line in it has its own.

Tabular files (CSV/TSV/XLSX) are ingested as a **described table** — column schema with inferred dtypes, row count, per-column statistics, plus bounded deterministic sample rows — not as row chunks. "This file has a churn_rate column covering 2024, 12k rows" is a fact the graph can hold; twelve thousand row-fragments are noise, and answering *"what was the churn rate in March"* from them is a data query (SQL/pandas), not memory retrieval.

Text extraction sits behind `settings.document_extraction_engine` (`"builtin"` default; `"tika"` / `"docling"` reserved and not built).

### **14.6 Surfaces and validation**

`src/services/documents.py` is the E0 service (`add_document`, `list_documents`, `document_status`, `set_document_enabled`, `delete_document`), with four thin adapters: REST `/user-control/documents` (POST/GET/PUT `{id}/enabled`/DELETE), `ice_control` actions `document_add|list|status|enable|disable`, the CLI `scripts/ice_add_document.py`, and the watch folder. Ingestion runs as the **`ingest_document` gpu-lane job** (or inline for CLI/tests), and a `dry_run` returns the section count and time estimate before anything is written, exactly as F10's import does. Deletion is not a second path: a document is a conversation, so `delete_document` calls C10's `delete_conversation` and inherits its manifest and cascade. Migration `5fe5ad26480b`.

**Validation (2026-07-28):** `tests/test_documents.py` **46/46** over spec §5's checks (live DB, stub embedder that varies by text — so a section can actually *win* a vector search rather than tie — module-attr LLM stubs, FK-ordered cleanup that leaves the store provably empty). Every scope check is two-sided and non-vacuously so: ingestion end-to-end, provenance/session/ordering, codex reached with the lossless forcing shown to be load-bearing, clustering wiring, the document summary, opt-in visibility under both `auto` and `manual` with the toggle flipped both ways, the promotion latch (tripped, non-resetting, text-still-hidden, knowledge-still-visible) against an unpromoted document that *is* denied, the shared-entity rule, the incognito refusal, byte de-duplication, the scanned-PDF refusal, tabular description, kind-detection invariance, and the RAG leg's absence from both code and schema. Regressions all green at baseline (smoke 88 — the exclusion list is now empty).

---

## 15. Rules that came later and still hold

Each was added after the section it belongs to. The full notes, with their measurements and the designs that were replaced, are in
[outdated/ICE_Architecture_dated_notes_2026-12-22.md](outdated/ICE_Architecture_dated_notes_2026-12-22.md).

| Rule | Where | Since |
|---|---|---|
| Reads show a turn's own words; a summary or abstract may stand in only with its own support check, current source hashes and coverage | `src/memory/representation.py`, `representation_verification` | 2026-09-19 |
| Summaries and notes are written as claims, each with a quote from its source, and accepted one by one; what fails is left out | `summary_assertion_method = v4` | 2026-10-15 |
| A cut generation is never used: the originals are kept as covered, with the failure recorded | conversation notes, 900 tokens | 2026-10-08 |
| Procedural extraction reserves its whole output (512 tokens); an unfinished pattern reinforces nothing | `procedural_extraction_max_tokens` | 2026-10-08 |
| The recent window gives a short speaker's unused room to the other one | `prompt_assembler.get_recent_turns` | 2026-10-08 |
| When packing the budget, a turn's full text, summary and excerpts are alternatives; one that does not fit costs nothing and the next is tried | `orchestrator.py` | 2026-09-21 |
| Moving a turn to cold storage and back is one transaction and loses nothing: summary, support records, labels, session, clusters, excerpts | `decay.py`, `cold_chunks` | 2026-09-21 and 22 |
| Cold turns obey the same scope, exclusion and privacy rules as warm ones, before ranking | `orchestrator.py` | 2026-09-21 |
| A turn held warm and cold counts once, the warm row first | `SUMMARY_SOURCES_SQL` | 2026-09-22 |
