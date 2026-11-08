# Sparse inference on consumer hardware

Sparse mixture-of-experts models can run on consumer hardware when the inactive
parameters are streamed from SSD to RAM instead of being held in VRAM.

Measured decode speed on a 128 GB unified-memory machine: 22-28 tokens per second
for a 27B-class model with speculative decoding enabled, prefix-cache hit rate 90
percent under four concurrent requests.

Memory is the binding constraint, not compute. A 744B sparse model needs roughly
40 GB resident plus a fast SSD path for the streamed experts.

# Benchmarks caveat

Published benchmark parity claims between labs are usually measured on different
prompt sets. Treat a parity claim as a hypothesis until the same harness is run on
both models.
