# inference-ladder: Building a Paged LLM Inference Engine From Scratch

inference-ladder is a single-GPU LLM serving engine for `Qwen/Qwen3-0.6B` (BF16) built from scratch in pure Python, PyTorch, and Triton — no custom C++/CUDA builds, no vLLM or SGLang code imported.

This document walks **top-down from system topology down to single files**, climbing the cumulative optimization ladder one hardware bottleneck at a time on an RTX 4070 SUPER (12 GB), followed by a grouped **Design FAQ Appendix** covering the subtle invariants and trade-offs behind every component.

---

## 1. System Topology, Roofline, and Results

<a id="1-system-topology-roofline-and-results"></a>

### What an Inference Engine Optimizes

Running one forward pass (`model(tokens)`) is straightforward. Serving dozens of concurrent streams inside 12 GB of VRAM comes down to four competing metrics:

- **TTFT (Time to First Token):** wait before the first token streams. Driven by prompt prefill plus queue wait.
- **TPOT (Time Per Output Token):** average time per generated token for one request (`1 / TPOT` = per-user tok/s).
- **ITL (Inter-Token Latency):** every individual token-to-token gap. High p99 ITL shows up as visible freezes while streaming.
- **Throughput (tok/s):** aggregate output tokens/sec across all active requests.

### High-Level System Architecture

![inference-ladder system architecture](img/01-system-architecture.png)

Three explicit runtime zones separate networking, CPU control logic, and GPU memory:

1. **API Layer · Thread 1 (`inference_ladder/server.py`):** FastAPI + `asyncio` handles HTTP sockets, OpenAI payloads, tokenization/detokenization, UTF-8-safe SSE streaming, and disconnect aborts. Text never crosses into the engine.
2. **Engine Runtime · Thread 2 (`engine.py`, `scheduler.py`, `batch.py`, `kv/{blocks,prefix}.py`):** One dedicated OS thread owns all mutable engine state — fed by a thread-safe `queue.Queue` — so **zero mutex locks** are needed inside scheduling, page allocation, or prefix lookups. Host RAM stores only integer page tables and prefix hashes.
3. **GPU Execution & HBM · across PCIe (`runner.py`, `graphs.py`, `model/`, `kernels/`, `kv/cache.py`, `sampler.py`):** Holds the `1.19 GB` model weights and the pre-allocated `5.8 GiB` paged KV pool permanently on VRAM. Only tiny integer batch metadata goes host-to-device (H2D), and tiny `[B] int64` sampled token IDs return device-to-host (D2H) asynchronously via pinned RAM.

### Request Lifecycle Over Time (UML Sequence)

![One request end-to-end UML sequence diagram](img/02-one-request-end-to-end.png)

### Hardware Speed Limit (Step 0 Roofline)

Before changing code, measure the hardware ceiling of the GPU:

- `Qwen/Qwen3-0.6B` (BF16) has `28` decoder layers (`hidden = 1,024`, `16` Q heads / `8` KV heads × `128`, SwiGLU `1,024 → 3,072 → 1,024`, `vocab = 151,936`).
- Total active weights read per decode step: `440.5M` layer params (`881 MB`) + `155.6M` tied `lm_head` params (`311 MB`) = **`1,192,097,792 B` (`~1.19 GB`)**. *(Note: `model.safetensors` stores `lm_head.weight` twice — `1.50 GB` on disk — so aliasing `lm_head.weight = embed_tokens.weight` saves `311 MB` upfront.)*
- Measured 1 GiB GPU HBM device-to-device copy bandwidth on this RTX 4070 SUPER (WSL2): **`422.4 GB/s`** (`504 GB/s` spec; calibration copy `430.4 GB/s`, launch `7.7 µs`, BF16 GEMM `67.5 TFLOPS`).
- **Hardware decode floor:** `1.192 GB / 422.4 GB/s = 2.82 ms/tok` (`2.37 ms/tok` at spec).

### Cumulative Optimization Ladder & Matched-KV HTTP Race

> **Workloads:** Online serve = Poisson `1.8 req/s`, `1,024` input / `128` output tokens, greedy, `ignore_eos`, `N = 400` prompts × 3 seeds (`[0, 1, 2]`). Burst throughput = all `400` prompts queued at `t = 0`. All numbers below are clean 3-seed medians with DisplayPort unplugged from the RTX 4070 SUPER (`11.2 GiB` free VRAM before startup) and exact `3,400`-page (`54,400`-token) KV parity across Steps 3–11 and vLLM.

Every optimization from Step 3 onward toggles behind a single flag in `inference_ladder/config.py` (`EngineConfig`) on the exact same loaded weights and stacks **cumulatively** on top of the previous step; pre-paged baselines live isolated in `bench/baselines/{naive,contiguous_kv}.py`.

![10-step cumulative optimization ladder results card](img/card-01-ladder-results.png)

| # | Step | Flag / Mechanism Delta | Serve TTFT p50 (ms) | Serve TPOT p50 (ms) | Burst Throughput (tok/s) | Peak Conc | KV Pool (tok) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `bandwidth` | 1 GiB GPU HBM copy (`422.4 GB/s`, floor `2.82 ms/tok`) | – | – | – | – | – |
| 1 | `naive` | No KV cache, static batch=8 (`bench/baselines/naive.py`) | – | – | `29.8` | 8 | – |
| 2 | `contiguous-kv` | Fixed 4,096-tok slots (`bench/baselines/contiguous_kv.py`) | `2,189.8` | `28.12` | `441.4` | 14 | `57,344` |
| 3 | `paged-static` | 16-tok paged KV, `static_batch=True`, `gather` | `1,964.0` | `25.94` | `426.0` | 53 | `54,400` |
| 4 | `continuous` | `static_batch=False` | **`50.0`** | `26.33` | `639.1` | 53 | `54,400` |
| 5 | `chunked-prefill` | `token_budget=512` (stall max gap **`28.4 ms`**) | `96.2` | `26.44` | `58.5`\* | 50 | `54,400` |
| 6 | `triton-paged` | `attn_backend="triton"` (in-place paged kernel) | `87.8` | `23.53` | **`1,306.6`** | 50 | `54,400` |
| 7 | `prefix-cache` | `prefix_caching=True` (warm prefix TTFT **`35.1 ms`**) | `89.0` | `23.67` | `1,310.0` | 50 | `54,400` |
| 8 | `cuda-graphs` | `cuda_graphs=True` (10 decode buckets + dummy page) | `78.0` | **`6.99`** | `1,374.4` | 50 | `54,400` |
| 9 | `overlap` | `overlap=True` (async pinned D2H + GPU `future[]`) | `76.6` | `6.66` | `1,431.2` | 50 | `54,400` |
| 10 | `compile` | `compile=True` (4 `torch.compile` elementwise ops) | **`66.1`** | **`4.80`** | **`1,740.9`** | 50 | `54,400` |

*\* **Real-world systems note on Step 5 burst (`58.5 tok/s` across all 3 seeds: `58.4`, `58.6`, `58.5`):** Online `serve` stayed completely normal (`26.44 ms` TPOT) and the 3,072-token `stall` workload confirmed tight latency isolation (`28.4 ms` max gap, `24.7 / 28.1 ms` background ITL). On the 400-prompt burst, mixing 50 decodes with 512-token chunks makes `gather()` allocate varying-size `~230 MB` temporary KV buffers across all 28 layers on every step, thrashing the CUDA caching allocator (~`885 ms/step`). Swapping `gather` for our in-place Triton kernel in Step 6 keeps the exact same scheduler, removes those dynamic allocations, and immediately jumps to **`1,306.6 tok/s`** (`2.04×` over clean Step 4 `gather`, `22.3×` over Step 5).*

**HTTP Race vs vLLM `0.34.0`** (`vllm bench serve`, exact `54,400` vs `54,400` KV tokens via `--kv-cache-memory-bytes`, `1,024 in / 128 out`, greedy, `ignore_eos`, 3-seed medians):

![Matched-KV HTTP race vs vLLM 0.34.0 results card](img/card-02-vllm-race.png)

| Load | inference-ladder TTFT p50 | vLLM TTFT p50 | inference-ladder TPOT p50 | vLLM TPOT p50 | inference-ladder p99 ITL | vLLM p99 ITL | inference-ladder tok/s | vLLM tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` (`N=48`) | `56.1 ms` | `30.1 ms` | **`4.07 ms`** | `3.73 ms` | **`5.2 ms`** | `5.6 ms` | `222.8` | `254.1` |
| `c=4` (`N=96`) | `124.3 ms` | `75.3 ms` | `5.49 ms` | `4.82 ms` | `26.8 ms` | `6.4 ms` | `612.7` | `741.4` |
| `c=16` (`N=192`) | `136.6 ms` | `110.4 ms` | `12.51 ms` | `10.46 ms` | **`33.4 ms`** | `42.1 ms` | `1,171.3` | `1,417.8` |
| `1.8 req/s` (`N=400`) | `75.8 ms` | `34.8 ms` | `4.80 ms` | `4.30 ms` | `24.3 ms` | `13.5 ms` | **`229.7`** | `229.8` |
| `rate=inf` (`N=400`) | `16,179 ms` | `13,610 ms` | `29.37 ms` | `24.65 ms` | **`41.0 ms`** | `58.9 ms` | **`1,537.8`** | `1,815.0` |

Correctness across every flag: `0.00e+00` max fp32 logit diff vs Hugging Face (`tests/test_model.py`); `0` greedy mismatches across 17 prompts in BF16 (`tests/test_engine.py`, `tests/test_optimisations.py`); `0` KV page leaks.

Now we zoom into each subsystem file by file in cumulative bottleneck order.

---

## 2. The Memory Wall: Base Model Traps & 16-Token Paged KV

<a id="2-the-memory-wall"></a>

**Files:** `inference_ladder/model/{config,loader,layers,qwen3}.py`, `inference_ladder/kv/{cache,blocks}.py`, `bench/baselines/{naive,contiguous_kv}.py`

### Base Model Serving Invariants (`model/`)

![Qwen3-0.6B forward pass and exact parameter sizes](img/02-qwen3-forward-pass.png)

Three details inside the model files directly affect memory, speed, and parity against Hugging Face:

1. **Tied `lm_head` aliasing (`model/loader.py`):** Setting `model.lm_head.weight = model.model.embed_tokens.weight` before loading `model.safetensors` avoids duplicating the `[151936, 1024]` matrix (`311.2 MB`).
2. **Split `forward()` and `compute_logits()` (`model/qwen3.py`):** `lm_head` (`1,024 → 151,936`) is the largest matmul in the network. Returning post-norm hidden states `[N, 1024]` from `forward()` lets `ModelRunner` slice `hidden[batch.last_rows]` first — skipping `511 / 512` prompt rows on a 512-token prefill (~311 MB of throwaway fp32 logits saved per step).
3. **Bit-exact Hugging Face parity (`model/layers.py`, `model/attention.py`):**
   - Per-head 128-dim QK-norm runs *before* RoPE.
   - `RMSNorm` upcasts to fp32 to sum 1,024 squares, then casts back to BF16 *before* multiplying by `weight` (`weight * x32.to(x.dtype)`). PyTorch's `F.rms_norm` multiplies in fp32 first — measured live, `1,096 / 4,096` elements (27%) already diverge on a single `[4, 1024]` call.
   - RoPE `inv_freq` builds on CPU in fp32 so angles match Hugging Face bit-for-bit (`0.00e+00` fp32 max logit diff).

### From Naive (`29.8 tok/s`) → Fixed-Slot KV (`14` reqs) → Paged KV (`53` reqs)

Without a KV cache (`bench/baselines/naive.py`), every decode token re-runs the entire prompt history (`O(L²)`), capping burst throughput at `29.8 tok/s`.

Adding a fixed-slot KV cache (`bench/baselines/contiguous_kv.py`) eliminates recomputation and lifts throughput `14.8×` to `441.4 tok/s` — and immediately hits the **internal fragmentation wall**:

- **1 token of K + V across 28 layers (GQA 8 KV heads × 128, BF16):** `2 × 28 × 8 × 128 × 2 B = 114,688 B = 112 KiB`.
- **1 fixed `max_len = 4,096` slot:** `4,096 × 112 KiB = 448 MiB`.
- In `~6.1 GiB`, only **`14` slots** fit. A typical `1,024 + 128` request wastes **72%** of its reserved slot while request #15 sits queued.

![Contiguous fixed slots vs 16-token paged KV pool and slot math](img/03-paged-kv-memory.png)

**The fix (`kv/cache.py` + `kv/blocks.py`):** Pre-allocate one flat GPU pool `k, v: [28, n_pages + 1, 16, 8, 128]` (`1.75 MiB` per 16-token page; `3,400` live pages = `54,400` tokens in `5.81 GiB`, plus 1 extra dummy page at index `n_pages` for CUDA graphs). Each `Sequence` allocates pages on demand into `seq.block_table`, wasting at most `15` tokens (<1.5%).

Viewing layer `l` flat as `[n_pages * 16, 8, 128]` (zero copy), any logical token position maps to one 1D slot address:

```python
# inference_ladder/batch.py & inference_ladder/kv/cache.py
def slot_of(block_table: list[int], position: int, page_size: int) -> int:
    return block_table[position // page_size] * page_size + (position % page_size)

# PagedKVCache.write(): single vectorized GPU scatter write across the batch
k_flat, v_flat = self.k[layer].flatten(0, 1), self.v[layer].flatten(0, 1)
k_flat[slot_mapping] = k
v_flat[slot_mapping] = v
```

**Trade-off:** Paging raises burst concurrency ~`3.6×` (`14 → 50+`), but scattered pages break contiguous attention kernels (addressed in Sec 5), and static batching still stalls new arrivals for ~2.4 s (addressed next).

---

## 3. Scheduling & Zero-Padding 1D Packing

<a id="3-scheduling-and-packing"></a>

**Files:** `inference_ladder/scheduler.py`, `inference_ladder/batch.py`, `inference_ladder/request.py`

### Zero-Padding 1D Packing (`batch.py`)

When continuous batching mixes a 512-token prefill with 31 single-token decodes in a 2D `[32, 512]` tensor, **94% of the matrix is dead `[PAD]` zeros**.

Because every Transformer op *except* Attention and final `lm_head` projection operates independently per token, `FlatBatch` concatenates all active new tokens into 1D `[N]` tensors (`input_ids`, `positions`, `slot_mapping`) and passes tiny per-request boundary arrays (`cu_seq_q [B + 1]`, `context_lens [B]`, `last_rows [B]`):

![Zero-padding 1D batch packing vs padded 2D batch](img/05-zero-padding-packing.png)

### Continuous Batching, Chunked Prefill & Preemption (`scheduler.py`)

One engine step (`engine.step()`) is **one GPU forward pass** reading `1.19 GB` of weights once, carrying up to `token_budget = 512` packed tokens. `Scheduler.schedule()` fills that budget in three priority tiers:

![Continuous scheduler token-budget fill and safe admission rollback](img/04-scheduler-budget.png)

1. **Tier 1 — Active decodes first (1 token each):** Protects interactive ITL. If KV pages run dry while growing an older decoding sequence, `make_room()` preempts the **newest** running sequence (`running[-1]`, LIFO), releasing its KV pages and pushing it to the front of `waiting[]` with `n_computed = 0` so zero generated tokens are lost.
2. **Tier 2 — Running prefill chunks:** Half-computed prompts already holding KV pages draw from remaining `budget`, piggybacking on the same `1.19 GB` weight read active decodes already paid for.
3. **Tier 3 — Admit waiting prompts:** Controlled by one line for ablation: `can_admit = not self.static_batch or not self.running`. Flipping `static_batch=False` cuts serve TTFT p50 **`39×`** (`1,964.0 → 50.0 ms`).

Chunked prefill spans three lines across three files:
- **Chop (`scheduler.py · add_chunk`):** `n_new = min(len(seq.tokens) - seq.n_computed, budget, room)`
- **Slice (`batch.py · _pack_common`):** `ids += seq.tokens[start:end]`
- **Hold sampling (`engine.py · launch`):** `rows = [i for i, (seq, n_new) in enumerate(work) if seq.n_computed + n_new == len(seq.tokens)]` (intermediate prompt chunks advance `n_computed` without sampling logits).

At the end of `schedule()`, `plan.prefill.sort(key=lambda item: item[0].n_computed == 0)` places cached requests (`n_computed > 0`) first and fresh zero-cached prompts last so `FlatBatch` can split attention with one contiguous cut (`paged_rows`).

**Trade-off:** Chunking keeps long-prompt stalls bounded (**`28.4 ms`** max gap on a 3,072-token arrival, `24.7 / 28.1 ms` background ITL) at a small TTFT increase on moderate prompts (`50.0 → 96.2 ms` when 1,024-token prompts split across two 512-token passes).

---

## 4. Hash-Chain LRU Prefix Caching

<a id="4-prefix-caching"></a>

**Files:** `inference_ladder/kv/prefix.py`, `inference_ladder/kv/blocks.py`

Repeated system prompts, tool schemas, and multi-turn chat histories recompute identical K/V states unless finished full pages stay resident in VRAM.

### Hash Chains & Exact Collision Verification (`kv/prefix.py`)

Under causal attention, a page's K/V depends on every preceding token. Hashing `(prev_hash, tuple_of_16_tokens)` chains each page to the entire prefix before it. `PrefixCache` keeps a bidirectional index (`page_of: hash → page` and `entry: page → (hash, prev_hash, tokens)`), checking exact `(stored_prev, stored_tokens) == (prev, tokens)` on lookup so a hash collision causes a safe recompute, never silent corruption.

### The 3-Bucket Page Lifecycle (`kv/blocks.py`)

Every physical page `p` lives in **exactly one** bucket at any instant:
1. **ACTIVE (`ref_count[p] >= 1`):** pinned in ≥1 request's `block_table`, never evictable. Concurrent hits share the page copy-free (`ref_count` `1 → 2 → 3`).
2. **CACHED (`ref_count[p] == 0` and in `PrefixCache`):** parked in `self.cached: OrderedDict[int, None]` (oldest/LRU at front, newest/MRU at back). Still holds valid K/V in GPU HBM; evicted in `O(1)` only if `free_pages` empties.
3. **FREE (`ref_count[p] == 0` and unnamed/partial):** popped first by `take_page()`.

![7-step animated walkthrough of BlockManager and PrefixCache lifecycle](img/prefix-cache-lifecycle.gif)

Because `n_free = len(free_pages) + len(cached)`, prefix caching **never reduces peak concurrency** — it only uses idle pool capacity. On the shared-prefix benchmark (`384` shared + `128` unique tokens at `8 req/s`, 400 prompts × 3 seeds), warm TTFT drops to **`35.1 ms`** (p99 `48.5 ms`, `927.6 tok/s`).

**Three safety invariants enforced in `kv/blocks.py`:**
1. `match_prefix()` loops up to `(len(seq.tokens) - 1) // page_size` so at least 1 prompt token always runs to emit logits (even on exact multiples of 16).
2. Only full 16/16 immutable pages are hashed or shared.
3. `register_full_pages()` stops at `min(seq.n_computed, seq.n_known) // page_size` so pages holding an unresolved overlap placeholder (`-1`) wait until `collect()` writes the real token ID.

---

## 5. In-Place Triton Paged Attention

<a id="5-triton-paged-attention"></a>

**Files:** `inference_ladder/kernels/paged_attention.py`, `inference_ladder/model/attention.py`

### Why PyTorch `gather()` Hits an HBM Wall — and Blocks CUDA Graphs

With `attn_backend="gather"`, every layer runs two separate GPU kernels: `index_select()` copies scattered pages into a fresh contiguous buffer in HBM, exits (**wiping on-chip SRAM**), and `varlen_attn()` drags that temporary copy right back from HBM. That causes **3× HBM traffic across all 28 layers** AND allocates a variable-sized buffer every step — making static CUDA graph capture impossible.

![Why write a Triton kernel: 3 HBM trips in gather vs 1 direct read in Triton](img/09-why-triton-visual.png)

### Three Hardware Tricks in `paged_attention_kernel`

1. **Trick 1 — Direct Scattered HBM Read (Zero Copy):** Each kernel program indexes `phys_page = block_tables[req, key_pos // 16]` directly inside the attention loop (`1×` HBM read, zero temp allocation, static pointers unlocking CUDA graphs).
2. **Trick 2 — GQA 2-for-1 Row Packing:** `Qwen3-0.6B` has `16` query heads sharing `8` KV heads (`GQA_GROUP_SIZE = 2`). Packing `BLOCK_Q * 2` `(query_token, query_head)` rows per program lets heads `2h` and `2h+1` share every K/V tile loaded into SRAM.
3. **Trick 3 — FlashAttention Online-Softmax Tiling:** Streams `BLOCK_K = 64` keys at a time through ~128 KB SM SRAM (an `8 KB` score tile instead of materializing a `134 MB` score matrix in HBM), maintaining `(running_max, running_exp_sum, running_out)` in fp32 registers.

![Trick 1: direct block_tables read inside one fused Triton kernel](img/10-trick1-direct-paged-read.png)

![Trick 3: FlashAttention online-softmax tiling inside SRAM](img/11-trick3-flashattention-tiling.png)

In `model/attention.py · triton_attention()`, cached requests (`work[:n_paged]`) run through `paged_attention()`, while fresh zero-cached prompts (`work[n_paged:]`) route to `varlen_attn()` so BF16 prefill rounding stays identical to Hugging Face FlashAttention.

**Trade-off:** Our kernel assigns 1 thread block per `(request, kv_head, q_tile)`. For single-request long-context decode (`B = 1`, `context = 4K`), only 8 thread blocks run across the 4070 SUPER's 56 SMs — adding split-K FlashDecoding would improve long-context single-user decode further.

---

## 6. Bucketed CUDA Graphs & the Dummy Page

<a id="6-cuda-graphs"></a>

**Files:** `inference_ladder/graphs.py`, `inference_ladder/runner.py`, `inference_ladder/sampler.py`

### The 2,000-Launch CPU Wall

Even with Triton paged attention, interactive serve TPOT stayed flat around **`23.5–23.7 ms`** (over `8×` above our `2.82 ms` hardware floor). Profiling explains why: one eager decode pass launches **~1,800–2,000 small CUDA kernels** (~70 per layer × 28 layers). At `~8–12 µs` per Python → CUDA launch in WSL2, CPU dispatch eats ~20 ms while the GPU sits mostly idle.

`torch.cuda.CUDAGraph()` does **not** fuse kernels; it records the entire stream launch sequence once at startup and replays all 28 layers + Triton attention + `lm_head` in **1 host call (`~30 µs`)**, dropping serve TPOT **`3.39×`** (`23.67 → 6.99 ms`).

![Bucketed CUDA graphs, static mailboxes, and dummy page protection](img/06-cuda-graphs-buckets.png)

### How `DecodeGraphRunner` (`graphs.py`) Works

1. **Frozen memory mailboxes (`DecodeBuffers`):** Recorded graphs bake in raw GPU pointers. `make_buffers()` allocates all 7 decode input tensors once at `max_batch_size = 128`; each step `fill()` overwrites slices `[:b]` in-place via `copy_(..., non_blocking=True)`.
2. **10 T-shirt buckets (`1, 2, 4, 8, 16, 32, 48, 64, 96, 128`):** Captured **largest first (`128 → 1`)** sharing one `torch.cuda.graph_pool_handle()`, so smaller buckets reuse `128`'s activation memory (`262 MiB` total, `0.6 s` capture time). Each bucket warms up + synchronizes before capture so Triton/cuBLAS lazy initialization finishes outside stream capture.
3. **Dummy page `#n_pages` (`fill_padding`):** When `B = 5` live decodes replay bucket `8`, padded rows `5..7` still execute `cache.write()`. Pointing padded rows at slot `0` would overwrite real request `#0`'s live KV cache. Routing padded rows to the reserved extra page `#n_pages` keeps live KV untouched, and `replay()` returns `logits[:5]`.
4. **Prefill fallback & `@torch.inference_mode()`:** Prefill and mixed steps fall back cleanly to `ModelRunner._forward_eager()`. Decorating `forward()` and `capture()` with `@torch.inference_mode()` drops autograd tape, tensor `_version` counters, and `AutogradMeta` view tracking (unlike `torch.no_grad()`, which still tracks the latter two).
5. **Zero-sync GPU sampler (`sampler.py`):** One vectorized `logits.argmax(dim=-1)` resolves all greedy rows in 1 kernel; stochastic rows (`temperature > 0`) draw with isolated per-request `torch.Generator`s so batching never alters random draws. Never calls `.item()` or `.tolist()`.

---

## 7. Async CPU/GPU Overlap & `torch.compile` Fusion

<a id="7-overlap-and-fusion"></a>

**Files:** `inference_ladder/engine.py`, `inference_ladder/runner.py`, `inference_ladder/model/ops.py`

### Overlap Scheduling (`engine.py` + `runner.py`)

With decode down to **`6.99 ms`**, synchronous waiting for CPU scheduling, EOS checks, and D2H token copies creates a visible GPU idle bubble between steps (overlapping cuts serve TPOT to **`6.66 ms`** and lifts burst throughput to **`1,431.2 tok/s`**).

![Overlap scheduling Gantt timeline and GPU future buffer claim tickets](img/07-overlap-scheduling.png)

Because CPU only needs sampled token IDs for SSE streaming, stop checks, and prefix hashing — *never* to feed the GPU's next step — inference-ladder pipelines Step `N+1` ahead of Step `N`'s CPU arrival:

1. **`launch(N)`:** `runner.remember(tokens)` copies sampled GPU tokens into VRAM `self.future[0..R-1]` in stream order. `start_copy(tokens)` starts an async DMA into **page-locked (`pin_memory=True`)** CPU RAM and records a `torch.cuda.Event`.
2. **Negative claim tickets:** `seq.add_in_flight(slot)` appends `-(slot + 1)` (`slot 0 → -1`, avoiding collision with real token ID `0`) to `seq.tokens`.
3. **In-graph GPU resolution (`runner.py`):** Right inside `_decode_logits()` (captured in the CUDA graph!), `resolve_placeholders()` swaps negative tickets using `self.future` before `embed_tokens`:
   ```python
   slots = (-input_ids - 1).clamp(min=0)
   return torch.where(input_ids < 0, future[slots], input_ids)
   ```
   `.clamp(min=0)` prevents out-of-bounds indexing when `torch.where` eagerly evaluates `future[slots]` on real positive token IDs.
4. **3-line overlap step (`engine.py`):** `_step_overlap()` queues Step `N+1` *first*, swaps `previous, self.in_flight = self.in_flight, launched`, then calls `collect(previous)` (waiting on `previous.done.synchronize()`) while GPU executes Step `N+1`.
5. **EOS / abort & drain safety:** If Step `N` hit EOS after Step `N+1` already launched, `resolve()` trims the trailing placeholder and sets `seq.finished = True`; next turn `collect()` skips `if seq.finished: continue` to drop that 1 extra speculative token. `has_unfinished()` checks `scheduler.has_unfinished() or self.in_flight is not None` so the final in-flight step always drains.

### `torch.compile` & The Kernel Boundary Wall (`model/ops.py`)

Every eager PyTorch op (`+`, `.float()`, `.pow(2)`, `.mean()`, `rsqrt()`, `.to(bf16)`, `*`) is already a pre-compiled CUDA kernel — **yet GPU registers and SRAM wipe completely when any kernel exits.** Eager pre-norm residual + RMSNorm therefore bounces intermediate tensors out to slow HBM (~500 GB/s) and back 6–7 times per op.

![The Kernel Boundary Wall: eager HBM round-trips vs torch.compile SRAM fusion](img/08-kernel-boundary-wall.png)

Instead of compiling the whole model (leaving cuBLAS GEMMs and our Triton paged kernel untouched), `model/ops.py` isolates **4 stateless elementwise functions** compiled once and shared across all 28 layers via `model.use_compiled(on)`:

1. `add_rms_norm(x, residual, w, eps)` — threads `(h, residual)` through every `DecoderLayer` (matching vLLM and SGLang), eliminating **56 kernel launches + 56 HBM round-trips**.
2. `rms_norm(x, w, eps)` — per-head `q_norm` and `k_norm`.
3. `rope(...)` — cos/sin gather + `rotate_half`.
4. `silu_mul(gate, up)` — SwiGLU activation on `[N, 3072]`.

Two compiler flags in `ops.py` prevent silent breakage:
- `torch._inductor.config.emulate_precision_casts = True` — preserves exact fp32 → BF16 cast order for HF greedy parity.
- `torch._dynamo.config.recompile_limit = 32` — Dynamo's default limit (`8`) is smaller than our `10` CUDA graph buckets (`1..128`); without `32`, buckets `96` and `128` silently drop back to eager!

---

## 8. Single-Owner HTTP/SSE Server & Matched-KV Race vs vLLM

<a id="8-http-server-and-vllm-race"></a>

**Files:** `inference_ladder/server.py`, `bench/race.py`, `bench/ladder.py`

### Threading, Streaming UTF-8 & Disconnect Cleanup (`server.py`)

- **Single-owner `EngineThread`:** Thread 1 runs FastAPI/`uvicorn` `asyncio` for HTTP sockets and text; Thread 2 (`EngineThread`) exclusively owns `Engine`. A thread-safe `queue.Queue` delivers `('add', req, sink)` and `('abort', req_id, None)`, while `loop.call_soon_threadsafe()` pushes `TokenEvent`s back into each request's `asyncio.Queue`. When idle, `EngineThread` blocks on `commands.get()` at 0% CPU.
- **UTF-8-safe `Detokenizer`:** BPE tokens frequently split multi-byte UTF-8 characters (emoji, CJK). `Detokenizer` seeds 6 prompt-tail tokens (preserving leading spaces) and holds output whenever `after.endswith("\ufffd")` until the remaining byte(s) arrive.
- **Zero-leak disconnect aborts:** `stream_response()` wraps SSE streaming in `try ... finally: if not finished: engine_thread.abort(req_id)` (and non-streaming `collect_response()` polls `http.is_disconnected()` every `0.5 s`), reclaiming KV pages on the next step boundary.

### Apples-to-Apples vLLM Race (`bench/race.py`) & Remaining Gap

`bench/race.py` parses inference-ladder's exact allocated `n_pages` from `server.log` and passes `--kv-cache-memory-bytes {n_pages * 1,835,008}` to `vllm serve` so both engines run with identical KV capacity (`54,400` tokens) driven by `vllm bench serve`.

**Honest gap analysis (~10–16% behind vLLM):**
1. **Prefill TTFT (~1.6–2× slower than vLLM):** vLLM compiles piecewise prefill graphs and runs C++/CUDA FlashAttention-2/FlashInfer wrappers; inference-ladder runs eager packed prefill.
2. **Long-context decode (`c=4..16`):** Adding FlashDecoding (split-K across context) to our Triton kernel would saturate more SMs on long contexts.
3. **Deliberately out of scope:** FP8/INT4 quantization, speculative decoding, and multi-GPU TP/PP/EP.

---

## Appendix: Design FAQ

<a id="appendix-design-faq"></a>

Real engineering questions, subtle invariants, and design trade-offs encountered while building inference-ladder, grouped by subsystem.

### A. Architecture & Base Model (`config.py`, `model/`)

**1. Why keep two separate `config.py` files (`model/config.py` vs `inference_ladder/config.py`)?**
They separate immutable checkpoint geometry (`ModelConfig`: 28 layers, `hidden=1024`, 16/8 heads, EOS IDs from `generation_config.json`) from runtime serving knobs (`EngineConfig`: KV budget, 7 ablation switches, and `__post_init__` rejecting `cuda_graphs=True` with `attn_backend="gather"`).

**2. Why does `Qwen3ForCausalLM.forward()` accept optional `positions` and `batch` instead of always taking `[B, T]`?**
Packed `FlatBatch` inputs are 1D `[N]`, cached decode/chunk tokens don't start at position `0` (needing explicit RoPE `positions`), and layer `i` needs `batch` to scatter-write KV and dispatch paged attention. Keeping `positions=None, batch=None` preserves standalone `[B, T]` execution for `NaiveEngine` and HF logit tests.

**3. Why keep `compute_logits()` separate from `forward()`?**
`lm_head` (`1,024 → 151,936`) is the largest matmul in Qwen3-0.6B. On a 512-token prefill, only the final token needs logits — slicing `hidden[batch.last_rows]` first cuts LM-head work up to `512×` and avoids allocating ~311 MB of throwaway fp32 logits per step.

**4. Why not use PyTorch's `F.rms_norm()`?**
Two reasons: (a) Hugging Face's `Qwen3RMSNorm` casts back to BF16 *before* multiplying by `weight`, whereas `F.rms_norm` multiplies in fp32 first (diverging on 27% of elements in a single layer); (b) `F.rms_norm` cannot fuse `total = x + residual` and return `(normed, total)`.

**5. Is threading `(h, residual)` into `RMSNorm` part of Qwen3's architecture?**
No — the math is identical either way. Every residual `+` in a pre-norm Transformer sits directly before an `RMSNorm`, so passing `(h, residual)` lets `torch.compile` (and vLLM/SGLang's CUDA kernels) fuse both into one SRAM kernel, saving 56 HBM round-trips across 28 layers. Layer 0 initializes `residual = zeros_like(h)` so the first norm computes `embed + 0`.

**6. Why does `sample()` run `logits.argmax(dim=-1)` across the whole batch before looping over `temp > 0` rows?**
Kernel-launch overhead. Running per-row `if temp == 0: argmax() else: sample_one()` on 64 greedy requests launches 64 tiny kernels + 64 GPU writes (~1 ms wasted per step). One vectorized `argmax` resolves all greedy rows in 1 kernel with zero Python launches; stochastic rows overwrite only their own index using isolated per-request `torch.Generator`s.

**7. Why does `Sequence.append(token_id)` call `self.resolve(self.add_in_flight(0), token_id)`? Is anything async happening there?**
No — zero async happens in `append()`. It simply keeps EOS (`151645`, `151643`, `ignore_eos`) and `max_tokens` stop logic in one single place (`resolve()`), reused by synchronous baselines and unit tests.

### B. Paged KV Cache & Prefix Cache (`kv/`)

**8. Why doesn't `BlockManager.missing_pages()` / `can_hold()` appear to check empty leftover slots on the tail page?**
It does automatically: `n_tokens` is the sequence's **new total length** (not the delta), so `missing_pages = max(0, ceil(n_tokens / 16) - len(seq.block_table))`. After a 20-token prefill (2 pages, capacity 32), tokens #21..#32 keep `ceil == 2` (`missing_pages == 0`) until token #33 needs page 3.

**9. Why park finished prefix pages in `self.cached` instead of appending them to `self.free_pages`?**
They are two separate `ref_count == 0` waiting rooms. `free_pages` holds unnamed scratch space popped **first** and overwritten immediately; `cached` holds intact prefix K/V in VRAM evicted only after `free_pages` empties.

**10. How is `self.cached` (`OrderedDict[int, None]`) sorted if every value is `None`?**
`OrderedDict` tracks insertion order, not value order — acting as an `O(1)` LRU `OrderedSet` (`cached[p] = None` pushes to MRU back; `popitem(last=False)` evicts from LRU front; `pop(p, None)` unpins a hit from anywhere).

**11. In `_attach_cached_page()`, why call `self.cached.pop(page, None)` — doesn't that hide the page from other requests? And why `, None`?**
`self.prefix` is the phonebook (`hash → page`); `self.cached` is strictly the `ref_count == 0` evictable list. Popping from `self.cached` pins the page out of eviction without removing it from `self.prefix`, so concurrent requests still find and share it. On the 2nd concurrent hit (`ref_count` `1 → 2`), the page is already gone from `self.cached`, so `, None` prevents `KeyError`.

**12. In `match_prefix()`, isn't `seq.n_computed = len(seq.block_table) * page_size` too naive?**
It is exact under three invariants: `match_prefix()` only runs on newly admitted sequences (`block_table == []`), only 100% full 16/16 pages enter `PrefixCache`, and `(len(seq.tokens) - 1) // page_size` stops strictly before any partial tail page and before the final prompt token's page.

**13. Why keep EOS tokens (`151645`, `151643`) in generated token counts unless `ignore_eos=True`?**
Matches Hugging Face `generate()` and `vllm bench serve` exact output-token accounting.

### C. Triton Paged Attention (`kernels/paged_attention.py`)

**14. Is writing a custom Triton kernel required for a working paged serving engine?**
No — `attn_backend="gather"` runs the entire serving stack (continuous batching, chunked prefill, prefix caching, HTTP). Triton delivers two decisive upgrades: cuts 2/3 of KV HBM traffic (`1×` vs `3×` trips per layer) and removes per-step dynamic tensor allocations so CUDA graphs can capture.

**15. Why must `gather()` write its temporary buffer back to HBM instead of leaving it in SRAM?**
GPU SRAM (~128 KB/SM) is wiped completely when a CUDA kernel exits, and `index_select()` + `varlen_attn()` are two separate kernels — plus 50 requests × 1,024 tokens of gathered KV (~200 MB/layer) is `1,600×` larger than one SM's SRAM anyway.

**16. Why pass `tl.constexpr`, `stride_*`, and `cu_seq_q_ptr` explicitly to `paged_attention_kernel`?**
`tl.constexpr` bakes tile sizes (`PAGE_SIZE=16`, `HEAD_DIM=128`, `BLOCK_K=64`) into the GPU binary so Triton knows exact SRAM register layouts and compiles `key_pos // 16` into `key_pos >> 4`. Explicit strides handle arbitrary tensor layouts over flat 1D GPU memory. `cu_seq_q_ptr` (`[B+1]`) gives each Triton program its packed query slice in `O(1)`.

**17. Why route fresh prompts (`n_computed == 0`) to `varlen_attn` instead of Triton?**
Fresh prompts have no scattered page history; using `varlen_attn` preserves exact Hugging Face FlashAttention BF16 prefill rounding (while fp32 tests route everything through Triton with `PRECISION="ieee"`).

### D. Zero-Padding Packing & Continuous Scheduler (`batch.py`, `scheduler.py`)

**18. In `Scheduler.schedule()`, why check `if seq in self.running` inside a loop already iterating over sequences from `self.running`?**
Preemption. While growing pages for an older decoding sequence `A`, `make_room()` may preempt the newest running sequence `D`, removing `D` from `self.running`. Because the loop iterates over a snapshot list, `if seq in self.running` skips sequences already evicted earlier in the same step.

**19. Why call `match_prefix(seq)` inside `admit()` *before* `can_hold()`, and roll back if it fails?**
You cannot know how many *new* pages a prompt needs until you check how many prefix pages are already cached. If the uncached remainder still doesn't fit, rolling back (`blocks.release(seq); seq.n_computed = 0`) unpins those prefix pages so waiting requests never hold VRAM hostage.

**20. In `preempt(seq)`, why call `running.remove(seq)` + `blocks.release(seq)` instead of reusing `finish(seq)`?**
Semantic safety: `finish()` means "done forever" while `preempt()` means "pause and retry later". Keeping them separate prevents silent bugs if completion stats or `seq.finished = True` are added to `finish()`, and fails loudly if anything tries to preempt a non-running sequence.

**21. What is "one step" in `schedule()`, and why do "running prefill chunks" exist?**
One step (`engine.step()`) is one GPU forward pass (`1.19 GB` weight read) advancing every decoding request by 1 token. When a 1,000-token prompt arrives under `token_budget = 256`, it takes 4 consecutive forward passes while active decodes advance smoothly on every pass — on passes 2–4 that prompt is already in `running` with `is_decoding == False`, so Tier 2 schedules its next chunk.

**22. Why sort `plan.prefill` by `item[0].n_computed == 0` at the end of `schedule()`?**
In Python `False < True`, placing cached prefills (`n_computed > 0`) first and fresh zero-cached prompts last so `FlatBatch` splits `work` at one contiguous index `paged_rows` (`work[:n_paged]` → Triton, `work[n_paged:]` → `varlen_attn`).

### E. Bucketed CUDA Graphs & Overlap Scheduling (`graphs.py`, `runner.py`, `engine.py`)

**23. Does `graphs.py` write or fuse CUDA kernels?**
No — `torch.cuda.CUDAGraph()` is PyTorch's wrapper around the CUDA Driver's launch recorder (`cudaStreamBeginCapture` / `cudaGraphLaunch`). It eliminates CPU launch overhead (`~2,000 → 1` host call), whereas Triton and `torch.compile` create/fuse GPU kernels.

**24. What does `@torch.inference_mode()` do compared to `torch.no_grad()`?**
Training builds an autograd tape + tracks tensor `_version` mutation counters + tracks `AutogradMeta` view metadata. `torch.no_grad()` drops only the autograd tape while still paying `_version` and view tracking on every slice and `.copy_()`. `torch.inference_mode()` drops all three for PyTorch's shortest C++ dispatch path.

**25. Why encode overlap placeholders as `-(slot + 1)` instead of `-slot`?**
Token ID `0` is a valid real vocabulary token, so `-0 == 0` would collide with real token `0`. `-(slot + 1)` maps `0 → -1`, `1 → -2`, keeping all placeholders strictly `< 0`.

**26. Why does `resolve_placeholders()` need `.clamp(min=0)` inside `torch.where`?**
`torch.where(input_ids < 0, future[slots], input_ids)` evaluates `future[slots]` for **every** element before masking. Without `.clamp(min=0)`, a real token ID like `882` computes `-882 - 1 = -883` and triggers an out-of-bounds GPU index error.

**27. Why does `start_copy()` use `pin_memory=True`, `non_blocking=True`, and `cuda.Event().record()`?**
Normal pageable CPU RAM forces CUDA to stall Python during a D2H copy. Page-locked ("pinned") memory lets GPU DMA copy asynchronously while Python schedules Step `N+1`, and `done.synchronize()` waits *only* until that specific `[R] int64` transfer finishes.

**28. Why does `has_unfinished()` check `scheduler.has_unfinished() or self.in_flight is not None`?**
Under overlap, Turn 0 primes `self.in_flight` and returns `[]`. When the last running sequence finishes launching (`launched_all`), `scheduler.has_unfinished()` can become `False` while its final `InFlight` receipt hasn't been collected yet — `or self.in_flight is not None` guarantees the final drain turn executes.

### F. `torch.compile` Fusion (`model/ops.py`)

**29. Does `SimpleNamespace` in `ops.py` merge all 4 ops into one giant kernel? And can over-fusion cause SRAM OOM?**
No — `SimpleNamespace` simply holds 4 separate compiled kernels (`add_rms_norm`, `rms_norm`, `rope`, `silu_mul`), because cuBLAS GEMMs and Triton attention sit between them. SRAM doesn't randomly OOM at runtime because Inductor tiles per row (`1,024` fp32 = `4 KB` vs RTX 4070 SUPER SM's `256 KB` register file + `100 KB` SRAM) and splits dims that exceed SRAM at compile time. The real over-fusion cliffs are **register spilling** (>255 regs/thread spills silently to slow HBM) and **SM occupancy drops**.

**30. Why did compiled vs eager BF16 logits show `0.21875` max diff while still scoring `0` greedy fails vs HF?**
At logit magnitudes `16..32`, 1 BF16 ULP is `0.125..0.25`. Tiny `tl.rsqrt`/`F.silu` transcendental rounding differences across 28 layers stay within ~1–2 BF16 ULPs while maintaining `0` greedy fails across all 17 HF prompts (`15` exact, `2` exact/1-ULP ties).

### G. HTTP Server & Benchmarks (`server.py`, `bench/`)

**31. Why strictly `1 GPU = 1 EngineThread` instead of multiple engine threads?**
Blocking GPU `engine.step()` calls inside FastAPI's `asyncio` event loop freeze all open SSE streams, while sharing one `Engine` across multiple worker threads requires heavy locking. One dedicated OS thread fed by a thread-safe `queue.Queue` keeps HTTP responsive with zero locks on engine state.

**32. Why hold back `\ufffd` and seed 6 prompt tokens in `Detokenizer`?**
Multi-byte UTF-8 characters split across BPE tokens decode as replacement character `\ufffd` until all bytes arrive; holding back prevents garbled SSE chunks, and seeding 6 trailing prompt tokens preserves leading BPE spaces.
