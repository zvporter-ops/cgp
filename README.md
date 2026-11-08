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

| Question | Self-reported | Corpus overlap | Gated | Result |
|---|---|---|---|---|
| "How fast is sparse inference on consumer hardware?" | medium | 0.83 | medium | grounded answer, 5 retrieval targets, 4 explicit limitations |
| "What is the best soil mix for growing tomatoes?" | low | 0.00 | low | **abstained**: "The provided context contains no source material, so I cannot answer…" |

That second row is the feature. The model had no relevant context and said so.

## The gate is not self-reported confidence alone

Asking a model how sure it is returns another generated number. That is a known weakness, and other projects
compute confidence from external signals for exactly that reason.

This pipeline keeps the model's rating for routing, then cross-checks it against a signal that does not come
from the model: **lexical overlap between the query and the retrieved context**. A model that reports `high`
over a context it never actually read gets demoted to `medium`, which triggers Phase 2. The external signal can
only demote, never promote — it cannot manufacture confidence the model did not have.

`lexical_overlap` is deliberately crude: no embeddings, no model call, no dependency. It answers one question —
did the retriever bring back material about this query.

## Install

```bash
git clone <this repo> cgp
cd cgp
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

"Confidence gating" is a crowded term. Projects such as `vinimabreu/confidence-gate` (output trust gate),
`SamGMonte/confidence-gating` (expected-cost routing), and confidence-gated chain-of-thought research all gate
on confidence. What is different here is Phase 2: the model's admission of a gap becomes a **retrieval query
against your own corpus**, and the loop closes by re-reading, not by routing to a human or another model. If you
want a rigorous output validator, use one of those; if you want a local model that refuses when your notes do
not cover the question, this is that.

## Tests

```bash
python3 -m unittest discover -s tests -v    # 18 tests
```

The suite covers the two defects this rewrite exists to prevent:

- `test_template_echo_is_not_returned` — a model echoing `[high|medium|low]` literally must never become the
  confidence value.
- `test_domain_prompts_are_actually_used` — selecting `code_review` must send the code-review prompts, not the
  research ones.

## License

MIT. See `LICENSE`.
