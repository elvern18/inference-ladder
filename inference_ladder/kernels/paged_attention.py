"""In-place Triton paged-attention kernel: reads K/V directly from scattered pool pages."""

import torch
import triton
import triton.language as tl
from torch import Tensor

@triton.jit
def paged_attention_kernel(
    q_ptr, k_pool_ptr, v_pool_ptr, out_ptr,           # q, out: [N, 16, 128]; pools: [n_pages, 16, 8, 128]
    block_tables_ptr, cu_seq_q_ptr, context_lens_ptr,  # [B, max_pages], [B+1], [B]
    scale,
    stride_q_tok, stride_q_head, stride_k_page, stride_k_off, stride_k_head, stride_bt_req,
    GQA_GROUP_SIZE: tl.constexpr, PAGE_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, PRECISION: tl.constexpr,
):
    """
    Optimised paged attention (rather than pytoch gather()) 

    One Triton program computes BLOCK_Q query tokens of one request x GQA_GROUP_SIZE query heads
    sharing a single KV head, reading scattered KV pages directly in place (zero gather copy).

    Packing (query_token, query_head) pairs along rows lets both query heads (2h, 2h+1) reuse
    every K and V tile loaded into fast on-chip SRAM.

    Steps: 
    1. Load Q once into fast on-chip SRAM  (both GQA query heads 2h & 2h+1 share 1 KV head)
    2. Loop over keys 64 at a time:
        - look up scattered page: page = block_tables[req, key // 16],  off = key % 16
        - load K and V directly from k_pool[page, off] (NO gather copy)
        - mask future keys (key <= q_pos)
        - update running max (m_i), sum (l_i), output (acc) (FlashAttention online softmax) 
    3. Divide out = acc / l_i and store to VRAM

    note:
    tl.constexpr marks a compile-time constant baked directgly into the compiled GPU binary
    trition requires tile/vector sizes 
    (GROUP=2, PAGE=16, HEAD_DIM=128, BLOCK_M, BLOCK_N) 
    to be tl.constexpr so the compiler knows exact SRAM register layouts before launching,
    and can turn keys // 16 into a fast bit-shift keys >> 4.

    Normal PyTorch Gather(): 
    theres usually 2 separate kernels in the (unoptimised) gather() that is ran on GPU 
    1. index_select() ie selecting the scatter pages into a continuguous array 
    2. compute_attention() 
    this means that theres 
    1. READ scatter pages to select_pages() 
    2. WRITE temp array of selected pages to HBM 
    3. READ temp array again to compute attention 
    => 3x HBM bandiwdth AND dynamic temp buffer blocks CUDA graph (cause need init size)

    With Trition Kernel (Paged attention kernel), 
    we combine both kernels into 1
    1. lookup address in-kernel 
    a. logical_page_idx = key_pos  // page_size 
    b. phyiscal_page_idx = block_table[logical_page_idx]
    c. offset = key_pos  % page_size 
    => thus can lookup address 
    2. compute attention immediately 
    Hence, this results in only 1 HBM trip of the initial read to select pages

    FlashAttention: 
    builds one tiny [32 x 64] score tile that stays on SRAM the entire time,
    instead of building one huge score matrix that overflows SRAM and thus require back and forth with HBM 
    to store the intermediate matrix (before we use it to softmax)
    Hence, flashattention uses online softmax (ie computing softmax on the fly) 
    with one tile on SRAM 
    => ie only writes final `out`, no intermediate HBM bound task (which is the bottleneck)

    """
    req_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    q_tile_idx = tl.program_id(2)

    q_start = tl.load(cu_seq_q_ptr + req_idx)
    q_len = tl.load(cu_seq_q_ptr + req_idx + 1) - q_start
    if q_tile_idx * BLOCK_Q >= q_len:
        return

    context_len = tl.load(context_lens_ptr + req_idx)
    packed_rows = tl.arange(0, BLOCK_Q * GQA_GROUP_SIZE)
    q_token_idx = q_tile_idx * BLOCK_Q + packed_rows // GQA_GROUP_SIZE  # which new token in this request
    q_head_idx = kv_head_idx * GQA_GROUP_SIZE + packed_rows % GQA_GROUP_SIZE  # which Q head (2h or 2h+1)
    valid_row = q_token_idx < q_len
    q_abs_pos = context_len - q_len + q_token_idx  # each query's absolute position in the sequence
    head_dims = tl.arange(0, HEAD_DIM)

    # 1. Load Q tile ONCE into on-chip SRAM: [BLOCK_Q * GQA_GROUP_SIZE, HEAD_DIM]
    q_ptrs = q_ptr + (q_start + q_token_idx)[:, None] * stride_q_tok + q_head_idx[:, None] * stride_q_head + head_dims[None, :]
    q_tile = tl.load(q_ptrs, mask=valid_row[:, None], other=0.0)

    # 2. Initialize FlashAttention online-softmax state in SRAM registers (fp32)
    running_max = tl.full([BLOCK_Q * GQA_GROUP_SIZE], float("-inf"), tl.float32)
    running_exp_sum = tl.zeros([BLOCK_Q * GQA_GROUP_SIZE], tl.float32)
    running_out = tl.zeros([BLOCK_Q * GQA_GROUP_SIZE, HEAD_DIM], tl.float32)

    # 3. Stream K and V from scattered pages BLOCK_K keys at a time (zero HBM temp copy)
    max_key_pos = context_len - q_len + tl.minimum((q_tile_idx + 1) * BLOCK_Q, q_len)
    for k_start in range(0, max_key_pos, BLOCK_K):
        key_pos = k_start + tl.arange(0, BLOCK_K)
        valid_key = key_pos < max_key_pos
        phys_page = tl.load(block_tables_ptr + req_idx * stride_bt_req + key_pos // PAGE_SIZE, mask=valid_key, other=0)
        kv_offset = phys_page * stride_k_page + (key_pos % PAGE_SIZE) * stride_k_off + kv_head_idx * stride_k_head

        k_tile = tl.load(k_pool_ptr + kv_offset[:, None] + head_dims[None, :], mask=valid_key[:, None], other=0.0)
        scores = tl.dot(q_tile, tl.trans(k_tile), input_precision=PRECISION) * scale
        causal_mask = (key_pos[None, :] <= q_abs_pos[:, None]) & valid_key[None, :]
        scores = tl.where(causal_mask, scores, float("-inf"))

        new_max = tl.maximum(running_max, tl.max(scores, axis=1))
        attn_weights = tl.exp(scores - new_max[:, None])
        rescale = tl.exp(running_max - new_max)
        running_exp_sum = running_exp_sum * rescale + tl.sum(attn_weights, axis=1)

        v_tile = tl.load(v_pool_ptr + kv_offset[:, None] + head_dims[None, :], mask=valid_key[:, None], other=0.0)
        running_out = running_out * rescale[:, None] + tl.dot(attn_weights.to(v_tile.dtype), v_tile, input_precision=PRECISION)
        running_max = new_max

    # 4. Divide once by final softmax denominator and store output back to VRAM
    final_out = running_out / running_exp_sum[:, None]
    out_ptrs = out_ptr + (q_start + q_token_idx)[:, None] * stride_q_tok + q_head_idx[:, None] * stride_q_head + head_dims[None, :]
    tl.store(out_ptrs, final_out.to(out_ptr.dtype.element_ty), mask=valid_row[:, None])



def paged_attention(
    q: Tensor,
    k_pool: Tensor, 
    v_pool: Tensor, 
    block_tables: Tensor, 
    cu_seq_q: Tensor,
    context_lens: Tensor, 
    max_q: int
) -> Tensor:
    """
    causal GQA over scattered KV pool pages 
    without copying pages into contiguous buffers.

    Args:
        q: [N, 16, 128] packed new queries across all requests in the batch.
        k_pool, v_pool: [n_pages, 16, 8, 128] one layer's paged KV pool.
        block_tables: [B, max_pages] int32 physical page ids per request.
        cu_seq_q: [B+1] int32 cumulative query offsets.
        context_lens: [B] int32 total keys (cached + new) per request.
        max_q: longest query length in the paged slice (sizes the Z grid axis).

    Returns:
        [N, 16, 128] attention outputs matching q's shape and dtype.

    """
    out = torch.empty_like(q)
    n_heads, head_dim = q.shape[1], q.shape[2]
    page_size, n_kv_heads = k_pool.shape[1], k_pool.shape[2]
    block_q = 16 if max_q > 1 else 8
    grid = (len(context_lens), n_kv_heads, triton.cdiv(max_q, block_q))
    paged_attention_kernel[grid](
        q, k_pool, v_pool, out, block_tables, cu_seq_q, context_lens, head_dim ** -0.5,
        q.stride(0), q.stride(1), k_pool.stride(0), k_pool.stride(1), k_pool.stride(2), block_tables.stride(0),
        GQA_GROUP_SIZE=n_heads // n_kv_heads, PAGE_SIZE=page_size, HEAD_DIM=head_dim,
        BLOCK_Q=block_q, BLOCK_K=64,
        PRECISION="ieee" if q.dtype == torch.float32 else "tf32",
    )
    return out

