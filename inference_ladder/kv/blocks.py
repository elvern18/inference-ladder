from collections import OrderedDict, deque

from ..request import Sequence
from . import prefix
import math 

class BlockManager:
    """Manage a fixed pool of `n_pages` KV pages of `page_size` tokens each.

        free_pages: deque of unreferenced unnamed pages (handed out first)
        cached:     OrderedDict of unreferenced prefix pages (LRU evicted only when free_pages empties)
        ref_count:  how many live requests currently point at each physical page

    Key point: requests hold only the pages they actually fill (at most page_size - 1
    wasted slots), and full prefix pages outlive finished requests for zero-cost reuse.
    """

    def __init__(self, n_pages: int, page_size: int, prefix_caching: bool = True):
        """
        Initialize pool of `n_pages` free pages; 
        enable PrefixCache when `prefix_caching=True
        """
        self.n_pages = n_pages 
        self.page_size = page_size
        self.prefix_caching = prefix_caching 
        self.ref_count = [0] * n_pages  
        self.cached: OrderedDict[int, None] = OrderedDict() # LRU at front, MRU at back, only refcount == 0 pages are here 
        self.free_pages: deque[int] = deque(range(n_pages))
        self.hit_tokens = 0 # cumulative prompt tokens used from cache 
        self.prefix = prefix.PrefixCache() if prefix_caching else None 

    @property
    def n_free(self) -> int:
        '''
        num allocatable pages: free pages + zero-ref cached prefix pages 
        '''
        return len(self.free_pages) + len(self.cached)

    def pages_for(self, n_tokens: int) -> int: 
        '''
        pages required to store `n_tokens` tokens 
        note that `n_tokens` is sequence new total length 
        ie len(seq.tokens)
        '''
        return math.ceil(n_tokens / self.page_size)

    def missing_pages(self, seq: Sequence, n_tokens: int) -> int: 
        '''
        additional pages `seq` needs for its block table to cover `n_tokens`
        '''
        return max(0, self.pages_for(n_tokens) - len(seq.block_table)) 

    def can_hold(self, seq: Sequence, n_tokens: int) -> bool:
        '''
        True if enough free or evictable pages exist for `seq` to reach `n_tokens` 
        '''
        return self.missing_pages(seq, n_tokens) <= self.n_free

    def take_page(self) -> int:
        '''
        pop a free page if avail, else evict LRU cached page 
        '''
        if self.free_pages:
            return self.free_pages.popleft()
        page, _ = self.cached.popitem(last = False) 
        self.prefix.forget(page)
        return page 

    
    def grow(self, seq: Sequence, n_tokens: int) -> None: 
        '''
        allocate and append pages to `seq.block_table` until it covers `n_tokens`
        '''
        for _ in range(self.missing_pages(seq, n_tokens)): 
            page = self.take_page() 
            self.ref_count[page] = 1 
            seq.block_table.append(page)

    def release(self, seq: Sequence) -> None:
        '''
        decrement refcounts for all of `seq`'s page
        zero-ref pages go to LRU cache or free list 
        ''' 

        for page in seq.block_table:
            self.ref_count[page] -= 1 
            if self.ref_count[page] > 0:
                continue 
            if self.prefix and self.prefix.knows(page): 
                self.cached[page] = None 
            else:
                self.free_pages.append(page) 
        seq.block_table = [] 
        seq.page_hashes = [] 
    
    def match_prefix(self, seq: Sequence) -> None: 
        if self.prefix is None:
            return
        max_shareable_pages = (len(seq.tokens) - 1) // self.page_size
        for page_idx in range(max_shareable_pages):
            page_tokens = self._page_tokens(seq, page_idx)
            prev_hash, curr_hash = self._next_page_hash(seq, page_tokens)
            cached_page = self.prefix.lookup(curr_hash, prev_hash, page_tokens)
            if cached_page is None:
                break
            self._attach_cached_page(seq, cached_page, curr_hash)
        seq.n_computed = len(seq.block_table) * self.page_size
        self.hit_tokens += seq.n_computed

    def _page_tokens(self, seq: Sequence, page_idx: int) -> tuple[int, ...]:
        start = page_idx * self.page_size
        return tuple(seq.tokens[start : start + self.page_size])

    def _next_page_hash(self, seq: Sequence, page_tokens: tuple[int, ...]) -> tuple[int | None, int]:
        prev_hash = seq.page_hashes[-1] if seq.page_hashes else None
        return prev_hash, prefix.page_hash(prev_hash, page_tokens)

    def _attach_cached_page(self, seq: Sequence, page: int, curr_hash: int) -> None:
        self.ref_count[page] += 1
        self.cached.pop(page, None)
        seq.block_table.append(page)
        seq.page_hashes.append(curr_hash)

    def register_full_pages(self, seq: Sequence) -> None:
        """
        register every full page of `seq` that is 
        both computed on GPU and known on CPU.

        note: 
        stops at `min(n_computed, n_known)` so a page holding an unresolved
        overlap placeholder (`-1`) waits until `resolve()` writes the 
        real token id.
        """
        if self.prefix is None:
            return
            
        n_ready_tokens = min(seq.n_computed, seq.n_known)
        n_ready_pages = n_ready_tokens // self.page_size
        first_unhashed = len(seq.page_hashes)

        for page_idx in range(first_unhashed, n_ready_pages):
            page_tokens = self._page_tokens(seq, page_idx)
            prev_hash, curr_hash = self._next_page_hash(seq, page_tokens)
            phys_page = seq.block_table[page_idx]
            self.prefix.register(curr_hash, prev_hash, page_tokens, phys_page)
            seq.page_hashes.append(curr_hash)
