# AGENTS.md — cgp (confidence-gated pipeline)

Guidance for coding agents working in this repo.

## What this repo is

Retrieval that refuses to guess. Phase 1 rates confidence against retrieved material, Phase 2
retrieves what is missing and **re-gates on the new material**, Phase 3 answers only if the gate
still permits it — otherwise the run returns `abstained: true` without ever calling the model a
third time.

| Path | Role |
|---|---|
| `cgp/pipeline.py` | `orchestrator()` — the three phases and the gate. |
| `cgp/confidence.py` | Confidence rating and the promotion/demotion thresholds. |
| `cgp/domains.py` | Five domain lenses (research, code review, …). |
| `cgp/cli.py` | Entry point: `domains`, `ask`. |
| `docs/demo.md` | Three captured real runs — the README's claims, executed. |
| `examples/corpus/` | Synthetic corpus. Never a real one. |

## Invariants — do not break these

1. **Phase 3 must not run at `low`.** The test supplies exactly two stub replies; a third call
   raises `IndexError`, which is the assertion. Do not "fix" that by adding a reply.
2. **Re-gate after Phase 2.** Overlap is recomputed on the full context after retrieval. Scoring
   only the initial retrieval makes the loop decorative while the README still advertises it.
3. **Word-form aware matching.** `roll`/`rollback` and `deploy`/`deployment` must match; keep the
   four-character floor so `sparse` and `spark` stay distinct.
4. **Promotion is expensive, demotion is cheap.** `low → medium` at ≥60% coverage; demotion below
   25%. Changing these numbers changes the abstention table in the README — update both together.
5. **Header lines never reach the report.** `REASONS:`, `CONFIDENCE:` and friends are stripped, not
   just their contents; `docs/demo.md` captures output verbatim, so a leak there ships.

## Commands

```bash
python3 -m pip install -e .
python3 -m unittest discover -s tests -v      # 24 tests
python3 -m cgp.cli domains                    # five lenses
python3 -m cgp.cli ask "roll back a bad deploy" --corpus examples/corpus
```

Same list as `.github/workflows/ci.yml`.

## Style

- Every README claim is a test. If the sentence promises abstention, a test asserts abstention.
- Keep the retriever interface one method (`retrieve(query) -> str`) so an embedding retriever can
  drop in without touching the gate.
