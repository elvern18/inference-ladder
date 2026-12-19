"""Layer 3 tests: PagedKVCache write/gather, BlockManager refcounts/release, PrefixCache hash chain & LRU."""

import torch

from inference_ladder.kv.blocks import BlockManager
from inference_ladder.kv.cache import PagedKVCache, page_bytes
from inference_ladder.kv.prefix import PrefixCache, page_hash
from inference_ladder.model.config import ModelConfig
from inference_ladder.request import Request, Sequence
from tests.helpers import EOS_IDS


def small_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6,
                       rope_theta=10_000.0, max_position_embeddings=128, tie_word_embeddings=True)


def test_paged_kv_cache_write_gather_and_sizing():
    cfg = small_cfg()
    cache = PagedKVCache(cfg, n_pages=6, page_size=4, dtype=torch.float32, device=torch.device("cpu"))
    assert page_bytes(cfg, 4, torch.float32) == 2 * 2 * 4 * 2 * 8 * 4
    slots = torch.tensor([2 * 4 + 1, 5 * 4 + 3], dtype=torch.long)  # page 2 off 1; page 5 off 3
    k = torch.randn(2, 2, 8)
    v = torch.randn(2, 2, 8)
    cache.write(1, slots, k, v)
    gk, gv = cache.gather(1, torch.tensor([5, 2], dtype=torch.long))  # [8, 2, 8]
    torch.testing.assert_close(gk[3], k[1])  # page 5 offset 3 -> index 3
    torch.testing.assert_close(gv[4 + 1], v[0])  # page 2 offset 1 -> index 5


def test_block_manager_alloc_refcount_and_release():
    bm = BlockManager(n_pages=4, page_size=4, prefix_caching=False)
    a = Sequence(Request("a", list(range(6)), max_tokens=4), EOS_IDS)
    assert bm.pages_for(6) == 2 and bm.can_hold(a, 6)
    bm.grow(a, 6)
    assert len(a.block_table) == 2 and bm.n_free == 2
    assert all(bm.ref_count[p] == 1 for p in a.block_table)
    bm.release(a)
    assert a.block_table == [] and bm.n_free == 4 and all(r == 0 for r in bm.ref_count)


def test_prefix_hash_chain_and_collision_safety():
    pc = PrefixCache()
    h1 = page_hash(None, (1, 2, 3, 4))
    h2a = page_hash(h1, (5, 6, 7, 8))
    h2b = page_hash(page_hash(None, (9, 9, 9, 9)), (5, 6, 7, 8))
    assert h2a != h2b  # same tokens after different prefix hash differently
    pc.register(h1, None, (1, 2, 3, 4), page=0)
    assert pc.lookup(h1, None, (1, 2, 3, 4)) == 0
    assert pc.lookup(h1, None, (1, 2, 3, 9)) is None  # exact token check prevents false hit on collision
    pc.forget(0)
    assert not pc.knows(0) and pc.lookup(h1, None, (1, 2, 3, 4)) is None


def test_prefix_sharing_never_shares_last_token_and_evicts_lru():
    bm = BlockManager(n_pages=3, page_size=4, prefix_caching=True)
    # Request A: 8 tokens (2 full pages), computed & released -> pages stay cached in LRU order
    a = Sequence(Request("a", [1, 2, 3, 4, 5, 6, 7, 8], max_tokens=2), EOS_IDS)
    bm.grow(a, 8)
    a.n_computed = 8
    bm.register_full_pages(a)
    p0, p1 = a.block_table
    bm.release(a)
    assert bm.n_free == 3 and list(bm.cached) == [p0, p1]

    # Request B shares exact same 8 tokens: only page 0 (tokens 0..3) is shared, NOT page 1 (holds last token 7)
    b = Sequence(Request("b", [1, 2, 3, 4, 5, 6, 7, 8], max_tokens=2), EOS_IDS)
    bm.match_prefix(b)
    assert b.block_table == [p0] and b.n_computed == 4 and bm.ref_count[p0] == 1 and p0 not in bm.cached

    # Request C needs 2 pages: takes the 1 truly free page first, then evicts LRU cached page p1
    c = Sequence(Request("c", [9, 9, 9, 9, 9, 9, 9, 9], max_tokens=1), EOS_IDS)
    bm.grow(c, 8)
    assert p1 in c.block_table and not bm.prefix.knows(p1) and bm.n_free == 0
    bm.release(b)
    bm.release(c)
    assert bm.n_free == 3


def test_prefix_register_skips_in_flight_placeholder_page():
    bm = BlockManager(n_pages=4, page_size=4, prefix_caching=True)
    seq = Sequence(Request("a", [1, 2, 3], max_tokens=4), EOS_IDS)
    bm.grow(seq, 4)
    pos = seq.add_in_flight(0)  # token index 3 is placeholder -1
    seq.n_computed = 4
    bm.register_full_pages(seq)
    assert seq.page_hashes == []  # must NOT hash page containing placeholder -1
    seq.resolve(pos, 4)
    bm.register_full_pages(seq)
    assert len(seq.page_hashes) == 1
