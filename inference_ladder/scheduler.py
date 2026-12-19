"""Scheduler: continuous or static batching, chunked prefill under a token budget, and preemption."""

from collections import deque
from dataclasses import dataclass, field

from .kv.blocks import BlockManager
from .request import Sequence


@dataclass
class Plan:
    """
    one step's scheduled work as `(Sequence, n_new_tokens)` pairs
    """

    prefill: list[tuple[Sequence, int]] = field(default_factory=list)
    decode: list[tuple[Sequence, int]] = field(default_factory=list)


def is_decoding(seq: Sequence) -> bool:
    """
    True when `seq` finished prefill and needs exactly one decode token computed
    """
    return seq.n_generated > 0 and len(seq.tokens) - seq.n_computed == 1


class Scheduler:
    """
    decide each step's work under `token_budget`, `max_running`, and the KV page pool:

    1. every running decode gets 1 token. If pages run out, preempt the newest running seq.
    2. running prompts (or preempted seqs recomputing) take chunks from remaining budget.
    3. admit waiting seqs while budget, pages, and max_running allow
        (when static_batch=True, only admit when `running` is empty).


    running = [A (decoding), B (chunked prefill, 150 prompt tokens left)]
    waiting = [C (fresh 400-token prompt)]

    """

    def __init__(self, blocks: BlockManager, token_budget: int, max_running: int, static_batch: bool = False):
        if token_budget < max_running:
            raise ValueError(
                f"token_budget {token_budget} must be >= max_running {max_running}"
            )

        self.blocks = blocks
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # oldest first
        self.token_budget = token_budget
        self.max_running = max_running
        self.static_batch = static_batch
        self.n_preemptions = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting) or bool(self.running)

    def computed(self, seq: Sequence) -> None: 
        '''
        registers any newly filled, computed and CPU-known pages in the prefix cache 
        '''
        self.blocks.register_full_pages(seq)

    def finish(self, seq: Sequence) -> None:
        ''' removes a completed / aborted seq and release its KV pages''' 
        if seq in self.running:
            self.running.remove(seq) 
        else:
            self.waiting.remove(seq) 
        self.blocks.release(seq) 

    def preempt(self, seq: Sequence) -> None:
        '''
        evict `seq`'s KV pages and re-queue it at the front of `waiting`
        '''
        self.running.remove(seq)
        self.blocks.release(seq) 

        seq.n_computed = 0 
        self.waiting.appendleft(seq) 
        self.n_preemptions += 1 

    def make_room(self, seq: Sequence, n_tokens: int) -> bool: 
        '''grow `seq` pages to `n_tokens`, preempting newest running seqs if needed''' 
        while not self.blocks.can_hold(seq, n_tokens):
            victim = next(seq for seq in reversed(self.running) \
                if not seq.launched_all) 
            self.preempt(victim) 

            if victim is seq:
                return False 

        self.blocks.grow(seq, n_tokens) 
        return True 

    def add_chunk(self, plan: Plan, seq: Sequence, budget: int) -> int: 
        '''
        schedule up to `budget` and avail-page room of `seq`'s uncomputed tokens 
        '''

        room = (len(seq.block_table) + self.blocks.n_free) * self.blocks.page_size - seq.n_computed
        n_new = min(len(seq.tokens) - seq.n_computed, budget, room) 
        if n_new <= 0:
            return budget 

        self.blocks.grow(seq, seq.n_computed + n_new) 
        plan.prefill.append((seq, n_new))
        return budget - n_new 

    def admit(self, budget: int) -> bool: 
        '''
        admit the oldest waiting seq if its uncached first chunk fits in the pool

        ''' 
        # peek at oldest waiter (ie next in line seq)
        seq = self.waiting[0] 
        self.blocks.match_prefix(seq)
        # first chunk memory 
        first_chunk = min(len(seq.tokens) - seq.n_computed, budget) 

        # if first chunk memory cant fit in free pages
        if not self.blocks.can_hold(seq, seq.n_computed + first_chunk):
            self.blocks.release(seq)
            seq.n_computed = 0
            return False
        self.running.append(self.waiting.popleft())
        return True



    def schedule(self) -> Plan:
        """
        build this step's Plan and allocate KV pages for all scheduled tokens.

        note: 
        fresh prompts (n_computed == 0) are sorted to the tail of `plan.prefill`
        so FlatBatch groups all cached requests first (Triton kernel) and fresh ones last.
        """
        plan = Plan()
        
        # if static_batch, then need to wait till all reqs in batch complete then can admit
        can_admit = not self.static_batch or not self.running 
        active = [seq for seq in self.running if not seq.launched_all]

        # priority 1: decode seqs 
        for seq in [s for s in active if is_decoding(s)]: 
            if seq in self.running and self.make_room(seq, len(seq.tokens)): 
                plan.decode.append((seq, 1))
        budget = self.token_budget - len(plan.decode) 

        # priority 2: current prefill chunks 
        for seq in [s for s in active if not is_decoding(s) and s in self.running]: 
            budget = self.add_chunk(plan, seq, budget) 

        # priority 3: waiting requests 
        while can_admit and budget > 0 and self.waiting and \
            len(self.running) < self.max_running and self.admit(budget): 
            budget = self.add_chunk(plan, self.running[-1], budget) 
        
        # sort cached requests first, fresh requests last 
        plan.prefill.sort(key = lambda item: item[0].n_computed == 0) 
        return plan 