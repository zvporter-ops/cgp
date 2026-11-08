# Demo — three questions, one corpus

Captured 2026-11-03 against a live vLLM endpoint serving a 27B-class model, over the two-document corpus in
`examples/corpus` (one page on sparse inference, one page on a staging-migration rollback).

Every block below is the unedited CLI output. Reproduce it with:

```bash
python3 -m cgp.cli ask "<question>" --corpus examples/corpus
```

## 1. The corpus covers the question

```console
$ python3 -m cgp.cli ask "How fast is sparse inference on consumer hardware?" --corpus examples/corpus
confidence: medium (self-reported medium, corpus overlap 1.00)
retrieval targets: sparse LLM inference tokens/sec benchmarks consumer GPUs RTX 4090; sparse MoE model decode speed without speculative decoding; sparse inference throughput Mac unified memory vs consumer GPU comparison

The provided context gives one measured figure: on a 128 GB unified-memory machine, a 27B-class sparse model with speculative decoding enabled decodes at 22–28 tokens per second, with a 90 percent prefix-cache hit rate under four concurrent requests. The context also states that memory, not compute, is the binding constraint, and that a 744B sparse model needs roughly 40 GB resident plus a fast SSD path for streamed experts. No other speed figures are provided.

LIMITATIONS
  - No decode-speed figures are given for consumer GPUs (e.g., RTX 4090) or for discrete-GPU setups; the only measurement is on a 128 GB unified-memory machine.
  - No speed data is provided for sparse inference without speculative decoding, so it is not established how much of the 22–28 tokens/sec depends on that feature.
  - No throughput comparison between Mac unified memory and consumer GPUs is available in the context.
  - No figures are given for model sizes other than the 27B-class measurement and the 744B memory-footprint note (which has no speed figure).
  - The context does not specify the SSD speed, batch size, or other conditions beyond concurrency and prefix-cache hit rate, so the measurement's generalizability is unclear.

RECOMMENDATIONS
  - Benchmarks of sparse LLM inference tokens/sec on consumer GPUs such as the RTX 4090.
  - Decode-speed measurements for sparse MoE models without speculative decoding, to isolate its contribution.
  - A throughput comparison of sparse inference on Mac unified memory versus consumer GPUs.
  - Details on SSD requirements, batch sizes, and test harness conditions for the reported 22–28 tokens/sec figure.
```

The answer cites the one figure that exists and names five things the corpus does not establish. It does not
extrapolate the 27B measurement to an RTX 4090, which is exactly the move a single-shot prompt makes.

## 2. The corpus is adjacent, not sufficient

```console
$ python3 -m cgp.cli ask "How do I roll back a bad deploy?" --corpus examples/corpus
confidence: low (self-reported low, corpus overlap 0.25)
ABSTAINED — no answer was generated
retrieval targets: deploy rollback procedure production steps; rollback commands deployment tooling documentation; post-rollback verification and health checks

Abstained: the retrieved context does not support an answer (confidence=low, corpus overlap 0.25). No answer was generated.

LIMITATIONS
  - The context provides a rollback procedure for a staging migration, including prerequisites, timing, and ownership.
  - The question asks generally how to roll back a bad deploy, but the source is specific to a staging migration and does not cover deploy rollback steps, tooling, or production procedures.
  - Additional material describing the deploy rollback process, commands, environments, and verification steps would be needed.

RECOMMENDATIONS
  - deploy rollback procedure production steps
  - rollback commands deployment tooling documentation
  - post-rollback verification and health checks
```

This is the interesting case. Retrieval *did* find something — 1,667 characters about rollback — and a weaker
pipeline would answer from it. But only a quarter of the query's vocabulary is covered, and the material is
about a staging migration, not a production deploy. The gate stays at `low`, so Phase 3 never runs.

## 3. The corpus is silent

```console
$ python3 -m cgp.cli ask "What is the best soil mix for growing tomatoes?" --corpus examples/corpus
confidence: low (self-reported low, corpus overlap 0.00)
ABSTAINED — no answer was generated
retrieval targets: tomato soil mix composition ratio potting soil compost perlite; optimal soil pH and nutrient requirements for tomatoes; university extension guide tomato container soil mix recipe; soil drainage and moisture retention requirements for tomato plants

Abstained: the retrieved context does not support an answer (confidence=low, corpus overlap 0.00). No answer was generated.

LIMITATIONS
  - No context was retrieved, so there is no source material to draw on.
  - The question requires horticultural specifics (composition, pH, nutrients, drainage) that are absent.
  - Additional material such as gardening references or extension guides on tomato soil requirements would help.

RECOMMENDATIONS
  - tomato soil mix composition ratio potting soil compost perlite
  - optimal soil pH and nutrient requirements for tomatoes
  - university extension guide tomato container soil mix recipe
  - soil drainage and moisture retention requirements for tomato plants
```

Retrieval returned nothing, overlap is 0.00, and no generation call was made. The recommendations are the
retrieval targets the model named — a ready-made shopping list for extending the corpus.
