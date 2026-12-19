# inference-ladder

A paged LLM inference engine built from scratch in pure Python, PyTorch, and Triton (no C++/CUDA extensions, no vLLM or SGLang code). Serves `Qwen/Qwen3-0.6B` (BF16) over an OpenAI-compatible HTTP/SSE API on a single RTX 4070 SUPER, climbing an 11-step ablation ladder from naive generation to matched-KV parity checks against vLLM `0.34.0`.

**Full technical deep-dive (layer-by-layer mechanics, single-file walkthroughs, and 32-Q design FAQ):** [Read on ElvStudy](https://elvern18.github.io/ElvStudy/inference-ladder/) *(also mirrored in-repo at [docs/writeup.md](docs/writeup.md))*

![inference-ladder system architecture](docs/img/01-system-architecture.png)

## How It Works (60-Second Overview)

- **API Layer (Thread 1):** FastAPI handles HTTP sockets, tokenization, UTF-8-safe SSE streaming, and disconnect aborts. Requests pass over a thread-safe command queue so the engine itself runs on one dedicated thread with **zero locks on engine state**.
- **Engine Control Plane (Thread 2):** A continuous scheduler prioritizes active decodes, chunks long prefills under a token budget, and packs mixed requests into zero-padding 1D tensors. Host RAM holds only page tables and hash-chained LRU prefix metadata.
- **GPU Execution & Paged KV HBM:** A pre-allocated 16-token paged KV pool stays permanently on GPU HBM. Decode steps replay 10 bucketed CUDA graphs with `torch.compile`-fused ops and a custom Triton paged-attention kernel, overlapping CPU scheduling behind GPU compute.

![One request end-to-end UML sequence diagram](docs/img/02-one-request-end-to-end.png)

---

## Headline Results (RTX 4070 SUPER, 12 GB · Qwen3-0.6B BF16)

> **Workloads:** Online serve = Poisson `1.8 req/s`, `1,024` input / `128` output tokens, greedy, `ignore_eos`, `N = 400` prompts × 3 seeds (`[0, 1, 2]`). Burst throughput = all `400` prompts queued at `t = 0`. **Metrics:** **TTFT** = time to first token; **TPOT** = time per output token; **ITL** = inter-token latency. **Hardware floor:** `1.19 GB / 422.4 GB/s` measured HBM = **`2.82 ms/tok`** (`2.37 ms/tok` at `504 GB/s` spec).

Every optimization toggles behind one flag in `EngineConfig` so a single command (`bench.ladder`) ablates every mechanism on the exact same weights:

| Step | Change | Serve TTFT p50 | Serve TPOT p50 | Burst Throughput | Peak Conc |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `naive` (no KV cache, static batch=8) | – | – | `29.8 tok/s` | 8 |
| 2 | `+ contiguous-kv` (fixed 4,096-tok slots) | `2,190 ms` | `28.12 ms` | `441.4 tok/s` | 14 |
| 3 | `+ paged-static` (16-tok pages, PyTorch gather) | `1,964 ms` | `25.94 ms` | `426.0 tok/s` | 53 |
| 4 | `+ continuous` (iteration-level batching) | **`50.0 ms`** | `26.33 ms` | `639.1 tok/s` | 53 |
| 5 | `+ chunked-prefill` (512-token budget) | `96.2 ms` *(stall max `28.4 ms`)* | `26.44 ms` | `58.5 tok/s`\* | 50 |
| 6 | `+ triton-paged` (in-place Triton kernel) | `87.8 ms` | `23.53 ms` | **`1,306.6 tok/s`** | 50 |
| 7 | `+ prefix-cache` (hash-chain LRU reuse) | `89.0 ms` *(warm **`35.1 ms`**)* | `23.67 ms` | `1,310.0 tok/s` | 50 |
| 8 | `+ cuda-graphs` (bucketed decode graphs) | `78.0 ms` | **`6.99 ms`** | `1,374.4 tok/s` | 50 |
| 9 | `+ overlap` (async CPU/GPU overlap) | `76.6 ms` | `6.66 ms` | `1,431.2 tok/s` | 50 |
| 10 | `+ compile` (`torch.compile` 4 fused ops) | **`66.1 ms`** | **`4.80 ms`** | **`1,740.9 tok/s`** | 50 |

*\* Step 5 burst (`58.5 tok/s` across all 3 seeds): under sustained 400-prompt mixed chunked bursts, PyTorch `gather()`'s varying-size 28-layer temp copies thrash the CUDA caching allocator (while online `serve` stays `26.44 ms` TPOT and 3,072-token `stall` max gap stays `28.4 ms`). Swapping `gather` for our in-place Triton kernel in Step 6 removes those allocations and immediately jumps to `1,306.6 tok/s` (`2.04×` over clean Step 4 `gather`).*

### HTTP Race vs vLLM `0.34.0` (`vllm bench serve`, exact `54,400` vs `54,400` KV tokens, 3 seeds)

| Load | inference-ladder TPOT p50 | vLLM TPOT p50 | inference-ladder tok/s | vLLM tok/s | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Concurrency 1 | `4.07 ms` | `3.73 ms` | `222.8` | `254.1` | Within `9.1%` TPOT · lower p99 ITL (`5.2` vs `5.6 ms`) |
| Concurrency 4 | `5.49 ms` | `4.82 ms` | `612.7` | `741.4` | `82.6%` of vLLM throughput |
| Concurrency 16 | `12.51 ms` | `10.46 ms` | `1,171.3` | `1,417.8` | `82.6%` of vLLM · lower p99 ITL (`33.4` vs `42.1 ms`) |
| `1.8 req/s` | `4.80 ms` | `4.30 ms` | `229.7` | `229.8` | Exact throughput tie (`100.0%`) |
| Burst (`rate=inf`) | `29.37 ms` | `24.65 ms` | **`1,537.8`** | `1,815.0` | **`84.7%` of vLLM** · `30%` tighter p99 ITL (`41.0` vs `58.9 ms`) |

Correctness: `0.00e+00` max fp32 logit diff vs Hugging Face; `0` token mismatches on greedy decoding across 17 prompts in BF16 for every flag combination; `0` KV page leaks.

---

## Quickstart

Requires Python 3.12, `uv`, and an NVIDIA GPU (CUDA 13.0 runtime comes bundled with PyTorch). Add `HF_HUB_OFFLINE=1` after `Qwen/Qwen3-0.6B` is cached locally.

```bash
# 1. Install dependencies
uv sync

# 2. Run CPU unit tests (no GPU needed)
uv run pytest tests/ -m "not slow"

# 3. Start the OpenAI-compatible HTTP server (all optimizations enabled by default)
uv run python -m inference_ladder.server --port 8000

# Optional: toggle any optimization flag from the CLI
uv run python -m inference_ladder.server --port 8000 --set cuda_graphs=false overlap=false

# 4. Send a streaming request
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Explain paged attention in 3 bullets."}],"max_tokens":128,"stream":true}'

# 5. Reproduce the 11-step ablation ladder + matched-KV HTTP race vs vLLM
uv run python -m bench.ladder --quick --include-http   # 1-seed quick sweep
uv run python -m bench.ladder --full --include-http    # 3-seed publishable sweep
```

---

## Deep-Dive Index

Read the full mechanism walkthrough on [ElvStudy](https://elvern18.github.io/ElvStudy/inference-ladder/) (or in-repo at [docs/writeup.md](docs/writeup.md)):

1. [System Topology, Roofline & Headline Results](docs/writeup.md#1-system-topology-roofline-and-results)
2. [The Memory Wall: Model Traps & 16-Token Paged KV](docs/writeup.md#2-the-memory-wall) (`model/`, `kv/{cache,blocks}.py`)
3. [Scheduling & Zero-Padding 1D Packing](docs/writeup.md#3-scheduling-and-packing) (`scheduler.py`, `batch.py`)
4. [Hash-Chain LRU Prefix Caching](docs/writeup.md#4-prefix-caching) (`kv/prefix.py`, `kv/blocks.py`)
5. [In-Place Triton Paged Attention](docs/writeup.md#5-triton-paged-attention) (`kernels/paged_attention.py`, `model/attention.py`)
6. [Bucketed CUDA Graphs & the Dummy Page](docs/writeup.md#6-cuda-graphs) (`graphs.py`, `runner.py`)
7. [Async CPU/GPU Overlap & `torch.compile` Fusion](docs/writeup.md#7-overlap-and-fusion) (`engine.py`, `runner.py`, `model/ops.py`)
8. [Single-Owner HTTP/SSE Server & vLLM Race](docs/writeup.md#8-http-server-and-vllm-race) (`server.py`, `bench/race.py`)
9. [Design FAQ (~30 Engineering Q&As: preemption, dummy pages, prefix collision checks, BF16 parity)](docs/writeup.md#appendix-design-faq)
