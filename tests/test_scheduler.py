"""Layer 5a tests: Scheduler continuous vs static_batch, chunked prefill, preemption, and prefix reuse."""

import pytest

from inference_ladder.kv.blocks import BlockManager
from inference_ladder.request import Request, Sequence
from inference_ladder.scheduler import Scheduler
from tests.helpers import EOS_IDS


def make_seq(name: str, prompt_len: int, max_tokens: int = 8, start: int = 0) -> Sequence:
    return Sequence(Request(name, list(range(start, start + prompt_len)), max_tokens), EOS_IDS)


def test_static_batch_blocks_new_admissions_until_running_empties():
    sched = Scheduler(BlockManager(64, 16, prefix_caching=False), token_budget=1024, max_running=2, static_batch=True)
    a, b, c = make_seq("a", 8, 2), make_seq("b", 8, 4), make_seq("c", 8, 2)
    for seq in (a, b, c):
        sched.add(seq)
    plan1 = sched.schedule()
    assert [s.req.req_id for s, _ in plan1.prefill] == ["a", "b"]
    a.n_computed, b.n_computed = 8, 8
    a.append(100)
    b.append(101)
    sched.finish(a)  # a finishes, leaving b still running
    plan2 = sched.schedule()
    assert [s.req.req_id for s, _ in plan2.decode] == ["b"]
    assert plan2.prefill == []  # c MUST wait while b is still running!
    sched.finish(b)
    plan3 = sched.schedule()
    assert [s.req.req_id for s, _ in plan3.prefill] == ["c"]


def test_continuous_batch_admits_immediately_when_slot_opens():
    sched = Scheduler(BlockManager(64, 16, prefix_caching=False), token_budget=1024, max_running=2, static_batch=False)
    a, b, c = make_seq("a", 8, 2), make_seq("b", 8, 4), make_seq("c", 8, 2)
    for seq in (a, b, c):
        sched.add(seq)
    sched.schedule()
    a.n_computed, b.n_computed = 8, 8
    b.append(101)
    sched.finish(a)
    plan2 = sched.schedule()
    assert [s.req.req_id for s, _ in plan2.decode] == ["b"]
    assert [s.req.req_id for s, _ in plan2.prefill] == ["c"]  # c enters immediately alongside b's decode


def test_chunked_prefill_splits_long_prompt_and_prioritizes_decodes():
    sched = Scheduler(BlockManager(64, 16, prefix_caching=False), token_budget=10, max_running=4)
    d = make_seq("dec", 4, 8)
    long = make_seq("long", 25, 4)
    sched.add(d)
    sched.schedule()
    d.n_computed = 4
    d.append(50)
    sched.add(long)

    p1 = sched.schedule()
    assert p1.decode == [(d, 1)] and p1.prefill == [(long, 9)]  # 1 decode + 9 chunk = budget 10
    d.n_computed += 1
    d.append(51)
    long.n_computed += 9

    p2 = sched.schedule()
    assert p2.decode == [(d, 1)] and p2.prefill == [(long, 9)]
    long.n_computed += 9
    d.n_computed += 1
    d.append(52)

    p3 = sched.schedule()
    assert p3.decode == [(d, 1)] and p3.prefill == [(long, 7)]  # final 7 tokens


def test_preemption_evicts_newest_request_and_recomputes_later():
    bm = BlockManager(n_pages=4, page_size=4, prefix_caching=False)
    sched = Scheduler(bm, token_budget=32, max_running=4)
    a, b = make_seq("a", 8, 4), make_seq("b", 8, 4)
    sched.add(a)
    sched.add(b)
    sched.schedule()
    assert bm.n_free == 0
    a.n_computed, b.n_computed = 8, 8
    a.append(10)  # now 9 tokens -> needs a 3rd page!
    b.append(20)
    plan = sched.schedule()
    assert sched.n_preemptions == 1
    assert plan.decode == [(a, 1)] and b in sched.waiting and b.n_computed == 0 and b.block_table == []
    assert b.tokens[-1] == 20  # generated token is preserved for recomputation


def test_scheduler_prefix_reuse_skips_cached_pages():
    bm = BlockManager(n_pages=16, page_size=4, prefix_caching=True)
    sched = Scheduler(bm, token_budget=32, max_running=4)
    a = make_seq("a", 12, 2, start=0)
    sched.add(a)
    sched.schedule()
    a.n_computed = 12
    sched.computed(a)
    sched.finish(a)

    b = make_seq("b", 12, 2, start=0)
    sched.add(b)
    plan = sched.schedule()
    assert b.n_computed == 8 and plan.prefill == [(b, 4)] and bm.hit_tokens == 8


def test_scheduler_rejects_budget_smaller_than_max_running():
    with pytest.raises(ValueError, match="token_budget"):
        Scheduler(BlockManager(8, 4), token_budget=2, max_running=4)
