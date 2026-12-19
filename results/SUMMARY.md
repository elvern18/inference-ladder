# inference-ladder · Unified Ablation Ladder Summary

- **Mode:** full (3-seed median) (`seeds=[0, 1, 2]`)
- **GPU:** NVIDIA GeForce RTX 4070 SUPER · driver `610.88` · PyTorch `2.14.0+cu130` · Triton `3.8.0`
- **Calibration:** launch `7.7 µs` · copy `430.4 GB/s` · BF16 GEMM `67.5 TFLOPS`

- **Step 0 Bandwidth:** `422.4 GB/s` · decode step `1,192,097,792 B` · hardware floor **`2.82 ms/tok`** (`2.37 ms/tok` at 504 GB/s spec)

## Cumulative Ablation Ladder (in-process)

| # | Step | Delta from previous | serve TTFT p50 / p99 (ms) | serve TPOT p50 / p99 (ms) | throughput (tok/s) | peak conc | KV pool (tok) | Reference sanity target |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | `naive` | NaiveEngine (no KV, static batch=8) | – | – | 29.8 | 8 | – | ~30 tok/s · ~31.6 ms/step |
| 2 | `contiguous-kv` | ContiguousKVEngine (fixed 4096-tok slots, 6.5 GiB) | 2189.8 / 4111.6 | 28.12 / 29.73 | 441.4 | 14 | 57,344 | ~14 slots · serve TTFT ~2500 ms · TPOT ~27 ms · ~478 tok/s |
| 3 | `paged-static` | static_batch=True, token_budget=1M, gather | 1964.0 / 3717.8 | 25.94 / 27.95 | 426.0 | 53 | 54,416 | fits >14 concurrent reqs (~60K KV tokens) |
| 4 | `continuous` | static_batch=False | 50.0 / 81.7 | 26.33 / 28.14 | 639.1 | 53 | 54,416 | serve TTFT drops sharply (seconds -> ~70-100 ms) |
| 5 | `chunked-prefill` | token_budget=512 | 96.2 / 147.0 | 26.44 / 28.15 | 58.5 | 50 | 54,416 | stall max gap shrinks sharply on 3,072-tok arrival |
| 6 | `triton-paged` | attn_backend='triton' | 87.8 / 134.1 | 23.53 / 24.72 | 1306.6 | 50 | 54,416 | throughput jumps (~750 -> ~1,350 tok/s) |
| 7 | `prefix-cache` | prefix_caching=True | 89.0 / 133.4 | 23.67 / 24.29 | 1310.0 | 50 | 54,416 | prefix warm TTFT drops sharply |
| 8 | `cuda-graphs` | cuda_graphs=True | 78.0 / 129.7 | 6.99 / 9.51 | 1374.4 | 50 | 54,416 | serve TPOT ~26 -> ~7.4 ms (~3.5x faster decode) |
| 9 | `overlap` | overlap=True | 76.6 / 125.7 | 6.66 / 8.94 | 1431.2 | 50 | 54,416 | serve TPOT ~7.4 -> ~6.4 ms · ~1,533 tok/s |
| 10 | `compile` | compile=True (all ON = default EngineConfig()) | 66.1 / 148.0 | 4.80 / 6.93 | 1740.9 | 50 | 54,416 | serve TPOT ~6.4 -> ~4.7 ms · ~1,828 tok/s |

## Step 1 · Naive latency (batch=8, 128 in / 64 out)

- prefill p50: `26.8 ms` · decode step p50: `32.7 ms` · full batch p50: `2112.0 ms`

## Step 5 · Chunked prefill stall isolation (3,072-tok arrival at 1 s)

- background ITL p50 / p99: `24.7 / 28.1 ms` · max gap: **`28.4 ms`** · long prompt TTFT: `193.3 ms`

## Step 7 · Prefix cache workload (384 shared + 128 own, 8 req/s)

- TTFT p50 / p99: **`35.1 / 48.5 ms`** · TPOT p50: `23.6 ms` · output: `927.6 tok/s`

## Step 11 · HTTP Race vs vLLM 0.34.0 (`vllm bench serve`)

| Load | Server | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Output tok/s |
| --- | --- | --- | --- | ---: | ---: |
| `c1` | `inference-ladder` | 56.1 / 83.5 | 4.07 / 4.15 | 5.2 | 222.8 |
| `c1` | `vllm` | 30.1 / 42.2 | 3.73 / 3.87 | 5.6 | 254.1 |
| `c4` | `inference-ladder` | 124.3 / 212.6 | 5.49 / 6.06 | 26.8 | 612.7 |
| `c4` | `vllm` | 75.3 / 90.6 | 4.82 / 5.22 | 6.4 | 741.4 |
| `c16` | `inference-ladder` | 136.6 / 721.1 | 12.51 / 13.26 | 33.4 | 1171.3 |
| `c16` | `vllm` | 110.4 / 315.3 | 10.46 / 11.03 | 42.1 | 1417.8 |
| `rate1.8` | `inference-ladder` | 75.8 / 160.5 | 4.80 / 7.41 | 24.3 | 229.7 |
| `rate1.8` | `vllm` | 34.8 / 87.7 | 4.30 / 5.93 | 13.5 | 229.8 |
| `rateinf` | `inference-ladder` | 16179.0 / 31777.1 | 29.37 / 32.38 | 41.0 | 1537.8 |
| `rateinf` | `vllm` | 13609.5 / 26909.0 | 24.65 / 33.56 | 58.9 | 1815.0 |
