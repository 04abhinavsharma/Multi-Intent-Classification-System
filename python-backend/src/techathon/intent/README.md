# Intent Classifier — How It Works

> A friendly walkthrough of `techathon.intent`. Written assuming you know Python
> but haven't done much NLP / ML. Glossary at the bottom.

## What it does in one sentence

Given a user prompt like `"fetch the latest Tesla news and email me a summary"`,
the classifier tells the rest of the system **what kind(s) of work** the user
is asking for — e.g. `[WEB_RETRIEVAL, CONTENT_GEN]` — and **how confident** it
is in each one.

Downstream, the **Planner** uses this to decide which agents to call and in
what order. So if classification is wrong, the whole pipeline goes wrong.

## The 4-step pipeline

```
prompt
  │
  ▼
┌────────────────┐
│ 1. Segmenter   │  "fetch Tesla news and email me a summary"
│   (regex or    │       →  ["fetch Tesla news", "email me a summary"]
│    spaCy)      │
└────────────────┘
  │
  ▼
┌────────────────┐
│ 2. Embedder    │  each clause → 384-dim vector
│   (MiniLM)     │  compared by cosine similarity to every
│                │  example in domain_examples.yaml
└────────────────┘
  │
  ▼
┌────────────────┐
│ 3. Classifier  │  softmax over per-domain max-similarity
│  (this file)   │  → top domain + confidence + alternatives
│                │  flags low-confidence / ambiguous clauses
└────────────────┘
  │
  ▼ (only if any clause is flagged)
┌────────────────┐
│ 4. Clarify or  │  ask user ONE question, then refine
│    Judge (LLM) │  OR fall back to LLM judge (refine_async)
└────────────────┘
  │
  ▼
ClassificationResult  ──▶  Planner
```

## File-by-file

| File | One-line purpose |
|------|------------------|
| [classifier.py](classifier.py) | Orchestrates the pipeline. `IntentClassifier.classify()` is the main entry point. |
| [embedder.py](embedder.py) | Loads the YAML examples once, turns each clause into a vector, computes per-domain similarity scores. |
| [segmenter.py](segmenter.py) | Splits a prompt into clauses using regex. Zero dependencies. |
| [spacy_segmenter.py](spacy_segmenter.py) | Optional better splitter using spaCy dependency parsing. Costs more to load. |
| [domain_examples.yaml](domain_examples.yaml) | **The tuning surface.** ~15 example phrasings per domain. To improve accuracy, add examples here — no code changes. |
| [judge.py](judge.py) | LLM fallback that runs for clauses the embedder is unsure about. |
| `__init__.py` | Re-exports for convenience. |

## Step 1 — Segmenter

**Why split at all?** Because users often pack two requests into one sentence:
`"fetch the news and email me a summary"`. If we treat that as one intent, the
embedder picks one or the other (or worse, GENERAL). Splitting first lets us
classify each half independently.

**The regex segmenter** ([segmenter.py](segmenter.py)) looks for:
- Sentence boundaries (`. ! ?` followed by capital letter).
- Strong joiners: `;`, `, and`, `, then`, `, also`.
- Bare `and` / `then` followed by an **imperative verb** like `fetch`, `email`,
  `summarize`, `open`, `play`. The imperative-verb whitelist is the heuristic
  that catches `"fetch X and email Y"` while leaving `"a man and a dog"` alone.

**Why not always use spaCy?** spaCy is more accurate but adds ~200 MB of model
files and ~1s to startup. The regex version is good enough most of the time.
Pass `segmenter="spacy"` to `IntentClassifier()` if you need it.

## Step 2 — Embedder

> **Embedding (glossary):** a numeric vector that represents the *meaning* of
> a text. Two pieces of text with similar meaning get similar vectors, even
> if they share no words. E.g. `"sales last quarter"` and `"Q4 revenue"` end
> up close to each other.

[embedder.py](embedder.py) loads `sentence-transformers/all-MiniLM-L6-v2`, a
small pre-trained model that outputs 384-dimensional vectors. On startup it
also embeds every example in [domain_examples.yaml](domain_examples.yaml).

**Scoring a clause:** for each domain, we compare the clause's vector to
every canonical example in that domain using **cosine similarity** (a number
between -1 and 1, higher = more similar). We take the *maximum* similarity
per domain. That gives one raw score per domain.

> **Why max, not average?** A domain like `DATA_QUERY` covers many phrasings
> ("sales by region", "average order value", "count users"). If we averaged,
> a clause matching one phrasing strongly but unrelated to the others would
> get diluted. Max picks the best-matching example, which is closer to how
> humans recognize a category.

We also remember *which example* matched best — that becomes
`Intent.matched_example`, shown in the demo UI for explainability.

## Step 3 — Classifier (softmax + flags)

Raw cosine scores are hard to interpret. `0.6` is "pretty similar" but is it
**confident**? Compared to what?

[classifier.py](classifier.py) applies a **softmax** over the per-domain scores
to turn them into probabilities that sum to 1. So:

```
raw cosines:    DATA_QUERY=0.72  CONTENT_GEN=0.31  WEB_RETRIEVAL=0.18  ...
after softmax:  DATA_QUERY=0.94  CONTENT_GEN=0.04  WEB_RETRIEVAL=0.01  ...
```

Now `confidence = 0.94` means something interpretable.

> **Softmax temperature:** softmax has a knob, `T`. Higher T makes the
> probabilities more peaked (clear winner gets close to 1). MiniLM cosine
> separations between right and wrong domains are typically ~0.3, which is
> small. We multiply by `T=10` so that gap becomes large enough to produce
> ~95/5 splits — what users intuit as "confident". See `_softmax()` at the
> bottom of [classifier.py](classifier.py).

After softmax, three checks decide what to do:

| Check | Threshold (default) | What it triggers |
|-------|---------------------|------------------|
| `confidence < 0.45` | `_DEFAULT_CONFIDENCE_THRESHOLD` | clarification or judge |
| `top1_prob - top2_prob < 0.10` | `_DEFAULT_AMBIGUITY_MARGIN` | clarification |
| `top_k_alternatives` | `3` | how many other domains we surface |

The result is a [`ClassificationResult`](../schemas.py) with one `Intent` per
clause: `text`, `domain`, `confidence`, `alternatives`, `is_ambiguous`,
`matched_example`.

## Step 4 — Clarify, then refine (and optionally judge)

If **any** clause is flagged low-confidence or ambiguous, the classifier
generates **one** clarification question (e.g. *"For 'analyse it', should I
treat this as DOC_QA or WEB_RETRIEVAL?"*). The caller is supposed to:

1. Show that question to the user.
2. Collect their answer.
3. Call `refine()` (sync) or `refine_async()` (async, with judge).

Refinement re-segments the prompt + answer combined, re-classifies, and
returns a **final** result — no second clarification round, so the user
isn't pestered.

### The LLM judge (`refine_async`)

Sync `refine()` is dumb: any clause still below threshold becomes `GENERAL`
(the catch-all "I'll just ask a chatbot" fallback). That's safe but loses
information.

`refine_async()` plus a configured `LowConfidenceJudge` ([judge.py](judge.py))
is smarter: for any still-low-confidence clause, it asks an LLM to relabel,
giving it the **full original prompt** for context. The LLM returns a
structured `JudgeVerdict` (`domain`, `confidence`, `rationale`). We accept the
verdict if its self-reported confidence clears the threshold; otherwise still
`GENERAL`.

The judge's system prompt and JSON schema live **on the Leo platform**, not
in this codebase. The Python side only sends the user message and re-validates
the response with the [`JudgeVerdict`](judge.py) Pydantic model.

When the judge runs, you'll see stderr lines like:

```
[judge] consulting on clause (conf=0.42 < 0.45, top=DOC_QA): 'analyse it'
[judge] verdict=WEB_RETRIEVAL conf=0.88 -> accepted (refers to the link about to be opened)
```

## How to tune accuracy

**99% of the time:** add examples to [domain_examples.yaml](domain_examples.yaml).
Aim for 12-18 diverse phrasings per domain. If users are misclassifying
`"play some lo-fi"` as `GENERAL`, add it (or three variants of it) under
`MEDIA_CONTROL`.

**The rest of the time:**
- Wrong confidence calibration → adjust `softmax_temperature` (higher = more
  confident scores). Default 10.0 works for MiniLM.
- Threshold too eager / too lazy → adjust `confidence_threshold`.
- Multi-intent prompts not splitting → either add an imperative verb to
  `_IMPERATIVE_VERBS` in [segmenter.py](segmenter.py) or switch to
  `segmenter="spacy"`.

## How to add a new domain

1. Add the enum value in [`schemas.py`](../schemas.py) (the `Domain` enum).
2. Add an entry in [domain_examples.yaml](domain_examples.yaml) with 12+
   example phrasings.
3. Add a route in `DOMAIN_TO_AGENT` in [`planner/planner.py`](../planner/planner.py)
   mapping the new domain to the agent that handles it.
4. Run the tests: `pytest -q` — the YAML schema is validated at startup.

## Known limitations (worth understanding)

- **Short context-dependent clauses are caught by a heuristic, not understood.**
  `"analyse it"` is short + contains a back-reference pronoun (`it`), so
  `refine_async()` force-triggers the judge regardless of the embedder's
  confidence — the judge gets the **full original prompt** and can resolve
  what `it` refers to. The heuristic lives in `_is_context_dependent()` in
  [classifier.py](classifier.py): `≤ 6 words` AND matches
  `\b(it|its|them|they|this|that|these|those)\b`. False positives (e.g.
  `"open this link"` has `link` as antecedent but still triggers) just cost
  one extra judge call — cheap.
- **Off-topic prompts get a wrong-but-confident answer.** If someone types
  `"the sky is blue"` it gets shoved into the closest-shaped domain. The
  `GENERAL` fallback only kicks in below the threshold. Adding `GENERAL`
  examples to the YAML helps a little; relying on the judge helps more.
- **The model is not retrained.** We use MiniLM as-is. For very domain-
  specific jargon, swapping `DEFAULT_MODEL` to a domain-tuned model would help.

## Glossary

| Term | What it means here |
|------|--------------------|
| Embedding | A numeric vector (list of floats) representing the meaning of a piece of text. |
| Cosine similarity | A score in `[-1, 1]` measuring the angle between two vectors. `1` = identical direction, `0` = unrelated, `-1` = opposite. We use it to compare a clause embedding to example embeddings. |
| Softmax | A math function that turns a list of scores into probabilities that sum to 1. |
| Temperature | A knob on softmax. Low T → flat probabilities; high T → one winner gets ~all the mass. |
| Confidence | The softmax probability of the top domain. Our usable proxy for "how sure is the model". |
| Ambiguity margin | `top1_prob - top2_prob`. Small margin = a coin flip between two domains. |
| Clarification | A one-shot follow-up question to the user when the model is unsure. |
| Clause | A sub-unit of a prompt produced by the segmenter — usually one verb's worth of action. |
| MiniLM | The 22M-parameter sentence transformer we use. Small (~80 MB), fast, downloaded once into `~/.cache/huggingface/`. |
| Judge | The LLM-based safety-net classifier in [judge.py](judge.py). Only runs for clauses below confidence threshold. |
| Trivial plan | Single-intent classification → Planner skips the LLM and returns a 1-node plan directly. The classifier's most important job is being right enough that this path is safe. |

## Quick try

```powershell
cd python-backend
.\.venv\Scripts\Activate.ps1

# regex segmenter, no judge
python examples/run_classifier.py "fetch Tesla news and email me a summary"

# spaCy segmenter
python examples/run_classifier.py --spacy "..."

# with LLM judge (needs LEO_SUBSCRIPTION_KEY in .env)
python examples/run_classifier.py --judge "..."
```

When `--judge` is on, watch stderr for `[judge]` lines — they tell you whether
the judge was actually invoked and what it said.
