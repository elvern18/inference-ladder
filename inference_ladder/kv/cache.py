"""PagedKVCache: pre-allocated [L, n_pages, page_size, 8, 128] K/V pool with slot writes."""

import torch
from torch import Tensor

from ..model.config import ModelConfig

class PagedKVCache:
    '''
    pre-allocated GPU pool holding all 28 layers of K and V in fixed sized pages

    num_kv_heads = 8 (GQA 2:1, 16 query heads share 8 kv heads)
    head_dim = 128 

    k, v: [num_layers, n_pages, page_size, num_kv_heads, head_dim] 
    = [28, n_pages, page_size, 8, 128] 

    viewed flat per layer as [n_pages * page_size, 8, 128],
    token slot = page * page_size + offset  (ie one index in the flattened array)

    for qwen3-0.6b bf16 with page_size = 16, 
    one page across all 28 layers costs 1.75MiB 
    
    bytes for 1 token (across 28 layers, both K and V): 
    token_bytes = 2 * num_layers * num_kv_heads * head_dim * bytes = 112KiB

    bytes for 1 page: 
    page_bytes = page_size * token_bytes = 1.75MiB

    bytes for whole paged pool:
    total_bytes = num_pages * page_bytes 
    '''

    def __init__(self, cfg: ModelConfig, n_pages: int,
        page_size:int, dtype: torch.dtype, device: torch.device): 
        """
        allocate both K and V pools up front so zero GPU allocations occur
        during serving 
        """
        shape = (
            cfg.num_hidden_layers,
            n_pages,
            page_size,
            cfg.num_key_value_heads,
            cfg.head_dim
        )
        self.k = torch.zeros(shape, dtype = dtype, device = device)
        self.v = torch.zeros(shape, dtype = dtype, device = device) 
        self.n_pages, self.page_size = n_pages, page_size 

    def write(self, layer: int, slot_mapping: Tensor, k: Tensor, v: Tensor) -> None: 
        '''
        scatter new K, V [N, 8, 128] into `layer`'s pool at 
        `slot_mapping` [N] int64
        '''
        k_flat, v_flat = self.flat(layer) 
        k_flat[slot_mapping] = k 
        v_flat[slot_mapping] = v 

    def flat(self, layer: int) -> tuple[Tensor, Tensor]: 
        '''
        convert 
        [n_pages, page_size, num_kv_heads, head_dim] 
        to 
        [n_pages * page_size, 8, 128] 
        for one layer `layer` in K and V caches 
        '''
        return self.k[layer].flatten(0, 1), self.v[layer].flatten(0, 1)

    def gather(self, layer: int, page_ids: Tensor) -> tuple[Tensor, Tensor]: 
        '''
        gather `page_ids: [P] int64` 
        into contiguous [P * page_size, 8, 128] K and V 
        '''
        k = self.k[layer].index_select(0, page_ids).flatten(0, 1)
        v = self.v[layer].index_select(0, page_ids).flatten(0, 1)
        return k, v 

    def describe(self) -> dict: 
        '''
        used for benchmarking 
        '''
        page = 2 * self.k[:, 0].numel() * self.k.element_size()

        return {
            "layout": "pages", 
            "n_pages": self.n_pages, 
            "page_size": self.page_size,
            "tokens": self.n_pages * self.page_size, 
            "page_mib": page / 2**20,
            "total_gib": self.n_pages * page / 2**30
        }
    
def page_bytes(cfg: ModelConfig, page_size: int, dtype: torch.dtype) -> int: 
    '''
    bytes per page across all layers
    '''
    itemsize = torch.empty(0, dtype=dtype).element_size()
    return 2 * cfg.num_hidden_layers * page_size * \
        cfg.num_key_value_heads * cfg.head_dim * itemsize 

def pages_that_fit(
    cfg: ModelConfig,
    page_size: int,
    dtype: torch.dtype, 
    budget_gib: float,
    free_fraction: float,
    device
) -> int: 
    '''
    num of pages that fit on device
    '''
    free_bytes, _ = torch.cuda.mem_get_info(device) 
    budget = min(budget_gib * 2 ** 30, free_bytes * free_fraction)
    return int(budget // page_bytes(cfg, page_size, dtype)) 