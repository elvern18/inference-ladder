from dataclasses import dataclass

import torch 

@dataclass(frozen = True) 
class Request: 
    req_id: int | str 
    prompt_ids: list[int]
    max_tokens: int 
    ignore_eos: bool = False 
    temperature: float = 0.0 
    top_p: float = 1.0 
    seed: int | None = None 

@dataclass(frozen = True) 
class TokenEvent:
    req_id: int | str 
    token_id: int 
    finished: bool 

def placeholder(slot: int) -> int: 
    '''
    we will need this for overlap scheduling ie letting hte cpu launch step N+1
    before GPU finsihes sending step N's sampled tokens back to CPU 
    '''
    return -(slot + 1)

class Sequence:
    """
    Live engine state for one request: 
    tokens, KV block table, prefix hashes, and stop state.

    tokens = [ prompt ids ......... | generated ids .... | -1 ]
                n_prompt               n_generated          in-flight placeholder
                [ K/V cached ................... | new ]
                n_computed


    FYI, in overlap scheduling, we want the communication
    between cpu and gpu to be concurrent so that they dont block each other,
    and that GPU doesnt sit on idle time 

    The flow (and what gets communicated between CPU and GPU) looks like this: 

   CPU (Scheduler + FlatBatch)                    GPU (Model + Sampler)
   ───────────────────────────                    ─────────────────────
   GIVES GPU (to launch Step N+1):
     1. input_ids    [B]   (which token to embed) ──▶  Embed → 28 layers → logits
     2. positions    [B]   (for RoPE angles)      ──▶  Sample next token IDs [B]
     3. slot_mapping [B]   (where to write K, V)  ──▶  Save copy in GPU future[]
     4. block_tables & context_lens (KV pages)    ──▶  Start async PCIe copy (D2H)
                                                               │
   COLLECTS FROM GPU (from Step N):                            │ (tiny [B] int64 array)
     • tokens [B] (e.g. [777, 151645])  ◀──────────────────────┘
       CPU needs these ONLY for 3 CPU-side jobs:
         (a) stream text to the user (TokenEvent / SSE)
         (b) check stop rules (EOS? max_tokens?) → free KV pages if done
         (c) hash full 16-token pages for PrefixCache
         
    """

    def __init__(self, req: Request, eos_ids: tuple[int, ...]):
        self.req = req 
        self.eos_ids = eos_ids 
        self.tokens = list(req.prompt_ids)
        self.n_prompt = len(req.prompt_ids)
        self.n_computed = 0 # leading tokens whose K and V are in cache 
        self.block_table: list[int] = [] # phyiscal page ids in logical order  
        self.page_hashes: list[int] = [] # prefix hash chain for leading full pages 
        self.n_in_flight = 0 # trailing placeholders awaiting CPU resolution 
        self.finished = False 
        self.generator: torch.Generator | None = None # lazy per-req RNG 

    @property
    def n_generated(self) -> int:
        '''
        total generated tokens so far, including any in flight placeholders
        '''
        return len(self.tokens) - self.n_prompt

    @property 
    def n_known(self) -> int:
        '''
        leading tokens whose real ids are known on CPU, 
        excluding inflight placeholders 
        '''
        return len(self.tokens) - self.n_in_flight

    @property
    def launched_all(self) -> bool: 
        return self.n_generated >= self.req.max_tokens
    
    def add_in_flight(self, slot: int) -> int:
        '''
        append placeholder for gpu future buffer `slot` 
        and return its token index 
        '''
        self.tokens.append(placeholder(slot)) 
        self.n_in_flight += 1 
        return len(self.tokens) - 1 

    def resolve(self, position: int, token_id: int) -> None: 
        '''
        replace placeholder at `position` with real `token_id` 
        and apply EOS / max_token  rules 

        any placeholder launched after a stopping token is trimmed away 
        '''
        self.tokens[position] = token_id 
        self.n_in_flight -= 1 
        hit_eos = token_id in self.eos_ids and not self.req.ignore_eos 
        self.finished = hit_eos or (
            position + 1 - self.n_prompt >= self.req.max_tokens
        )
        if self.finished: 
            del self.tokens[position + 1: ]
            self.n_in_flight = 0 
        
    def append(self, token_id: int) -> None:
        '''
        SYNCHRONOUS HELPER: appends one token and apply stop rules immediately 

        real engine `engine.py` would support actual overlap and should
        never use this method 
        '''
        pos = self.add_in_flight(0) # grow self.tokens by 1 slot (-1), n_in_flight increments by 1 
        self.resolve(pos, token_id) # immediately replace -1 with token_id, n_in_flight decrements by 1 ,
                                    
