# cgp — confidence-gated retrieval

A three-phase pipeline for small local models. The model rates its confidence, **names the context it is
missing**, the pipeline retrieves those targets from your corpus, and only then answers — with its limitations
stated.

The point is not a confidence score. The point is what happens when the corpus has nothing: the pipeline
**abstains instead of confabulating.**

```
Phase 1  rate confidence against retrieved context
Phase 2  if not "high": name what's missing -> retrieve it from the corpus
Phase 3  answer over the combined context, with limitations and recommendations
```

## Why this exists

A 27B-class model asked a question it cannot answer will usually answer it anyway. Separating *evaluation* from
*generation* removes the pressure: in Phase 1 the model has no reason to produce an answer, so it can say the
context is insufficient. Phase 2 turns that admission into a retrieval query. Phase 3 answers only over what
was actually retrieved.

Measured on a live local endpoint (2026-11-03, two-document corpus):

| Question | Self-reported | Final overlap | Gated | Result |
|---|---|---|---|---|
| "How fast is sparse inference on consumer hardware?" | medium | 1.00 | medium | grounded answer, 3 retrieval targets, 5 limitations |
| "How do I roll back a bad deploy?" | low | 0.25 | low | **abstained** — the corpus covers a staging migration, not general rollback |
| "What is the best soil mix for growing tomatoes?" | low | 0.00 | low | **abstained** — nothing retrieved, Phase 3 never called |

The last two rows are the feature. The rollback row is the interesting one: the corpus *is* about rollback, so
retrieval found it (1,667 characters), but only a quarter of the query's vocabulary is covered, and the gate
refuses to call that an answer.

## The gate is not self-reported confidence alone

Asking a model how sure it is returns another generated number. That is a known weakness, and other projects
compute confidence from external signals for exactly that reason.

This pipeline keeps the model's rating for routing, then adjusts it with a signal that does not come from the
model: **lexical overlap between the query and the retrieved context**.

- **Demotion is cheap.** A `high` rating over context covering less than 25% of the query's vocabulary becomes
  `medium`, which triggers Phase 2.
- **Promotion is expensive.** A `low` rating becomes `medium` only when retrieval covers at least 60% of the
  query's vocabulary. A model that was pessimistic over material that actually answers the question is the
  other way this gate can be wrong.

Overlap is measured **after** Phase 2, on everything retrieval actually produced. Scoring the initial context
only would make the gap → retrieval loop decorative: the decision could never change, and Phase 2 would be
theatre.

Matching is word-form aware (`roll` matches `rollback`, `deploy` matches `deployment`) but still deliberately
crude: no embeddings, no model call, no dependency. It answers one question — did the retriever bring back
material about this query.

## Abstention is enforced, not hoped for

At `low` confidence the pipeline does not ask the model for an answer at all. Phase 3 is skipped, and the run
returns a deterministic report instead: the refusal text, the model's own reasons as limitations, and the
retrieval targets as recommendations. JSON output carries `abstained: true`; human output prints `ABSTAINED`.

This is the difference between *asking* a model to decline and *building a pipeline that cannot* produce a
confident-sounding answer when it has nothing. A polite refusal from the model is a good outcome; it is not a
guarantee.

## See it run

[`docs/demo.md`](docs/demo.md) has three captured runs against the bundled corpus — a grounded answer, a
partial-coverage abstention, and an empty-corpus abstention, each with the unedited CLI output.

## Install

```bash
git clone <this repo> cgp
cd cgp
pip install -e .        # optional; installs the `cgp` command
# no dependencies; Python 3.10+
```

## Configure

| Variable | Meaning |
|---|---|
| `SPARK_VLLM_BASE_URL` | OpenAI-compatible base URL, e.g. `http://localhost:8000/v1` |
| `SPARK_VLLM_API_KEY` | Bearer token (may be blank) |

Also read from `$HERMES_HOME/.env`. `--base-url` overrides.

## Use

```bash
python3 -m cgp.cli ask "How fast is sparse inference on consumer hardware?" \
  --corpus examples/corpus --verbose

python3 -m cgp.cli ask "..." --corpus ./notes --domain code_review --json
```

`--domain` selects a lens: `research`, `code_review`, `debugging`, `system_ops`, `content_creation`. A lens
changes what "enough context" means and what Phase 2 asks for; the mechanics are identical.

## Use as a library

```python
from cgp.pipeline import orchestrator
from cgp.retriever import TextCorpusRetriever

run = orchestrator("your question", TextCorpusRetriever("./notes"), my_llm_call, domain="research")
print(run.confidence, run.answer, run.limitations)
```

`my_llm_call` is any `callable(system, user) -> str`. The retriever is anything with
`retrieve(query) -> str` — a markdown vault, a vector store, a database, an API. Neither is hardcoded.

## The trap this repo avoids

Reasoning models served by vLLM need `chat_template_kwargs: {"enable_thinking": false}` at the **top level** of
the request body. Nesting it inside `extra_body` is accepted by the HTTP layer and ignored by the server, so the
model keeps thinking, spends the output budget on its trace, and returns `content: null` with
`finish_reason: "length"`. `max_tokens` must also cover thinking plus the answer. Both are handled in
`cgp/llm.py`.

## Honest positioning

"Confidence gating" is a crowded term, and the neighbours are worth naming precisely:

- [`vinimabreu/confidence-gate`](https://github.com/vinimabreu/confidence-gate) validates output structure and
  scores confidence from external signals, then routes to auto-accept, human review, or abstain.
- [`SamuelGMonte/confidence-gating`](https://github.com/SamuelGMonte/confidence-gating) turns gating into
  expected-cost routing and learns the threshold from your data.
- [`akbar-yusupov/ContextGate`](https://github.com/akbar-yusupov/ContextGate) gates RAG answers on retrieval
  evidence and returns structured abstentions.

All three gate on confidence. What is different here is Phase 2: the model's admission of a gap becomes a
**retrieval query against your own corpus**, and the loop closes by re-reading — not by routing to a human,
another model, or a schema check. If you want a rigorous output validator, use one of those; if you want a
local model that refuses when your notes do not cover the question, this is that.

## Tests

```bash
python3 -m unittest discover -s tests -v    # 24 tests
```

The suite covers the defects this rewrite exists to prevent:

- `test_template_echo_is_not_returned` — a model echoing `[high|medium|low]` literally must never become the
  confidence value.
- `test_domain_prompts_are_actually_used` — selecting `code_review` must send the code-review prompts, not the
  research ones.
- `test_low_confidence_abstains_without_generating` — at `low`, the third model call must never happen. The
  test's canned-response list would raise `IndexError` if it did.
- `test_phase_two_rescue_promotes_and_answers` — material fetched in Phase 2 must be able to change the
  decision, or the loop is decorative.
- `test_word_form_match_retrieves_document` — a query saying "roll back" must retrieve a document that only
  says "rollback".

## Related

- [`transcript-forge`](https://github.com/zvporter-ops/transcript-forge) — quote-gate verification for generated
  text; the same distrust of fluent prose, applied to transcripts
- [`hermes-ops`](https://github.com/zvporter-ops/hermes-ops) — endpoint health checks and benchmarking for the
  local models this pipeline runs on
- [`hermes-skills`](https://github.com/zvporter-ops/hermes-skills) — includes `confidence-gated-pipeline`, the
  procedure this repo implements

## License

MIT. See `LICENSE`.
