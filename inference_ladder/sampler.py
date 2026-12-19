import torch
from torch import Tensor 

from .request import Sequence 

def sample(logits: Tensor, seqs: list[Sequence]) -> Tensor:
    '''
    sample one next token per request, keeping the result on `logits.device` 

    Args:
        logits: [B, 151936] fp32, row i corresponds to seqs[i] 
        seqs: B sequences supplying temperature, top_p, and lazy RNG state

    Returns:
        [B] int64 token ids on `logits.device` (zero host sync)

    note:
    1. we first resolve in one vectorized argmax for greedy rows (temp == 0) 
    2. then, iterate through rows to check if greedy.
    Else, sample based on seq settings / generator 


    '''

    tokens = logits.argmax(dim = -1)  # [B]
    for row, seq in enumerate(seqs): 
        if seq.req.temperature > 0:
            if seq.generator is None: 
                seq.generator = make_generator(seq.req.seed, logits.device)
            tokens[row] = sample_one(
                logits[row],
                seq.req.temperature,
                seq.req.top_p,
                seq.generator
            )
    return tokens 

def sample_one(
    logits: Tensor, temperature: float, top_p: float, generator: torch.Generator
) -> Tensor: 
    '''
    draw one 0-dim int64 token from top-p filtered softmax(logits / temperature) 

    torch.multinomial() randomly samples an index 
    according to the probabilities `probs`.
    '''
    probs = torch.softmax(logits / temperature, dim = -1) 
    probs = top_p_filter(probs, top_p) 
    return torch.multinomial(probs, 1, generator = generator)[0] 

def top_p_filter(probs: Tensor, top_p: float) -> Tensor:
    """
    1. compute cumsum 
    2. filter out probs that  (`cumsum - sorted_probs`) >= top_p 
    3. all filtered out probs get converted to 0 
    4. redistribute probs to remaining tokens by normalization

    Args:
        probs: [V] probabilities summing to 1.
        top_p: cutoff in (0, 1].

    note: computing (`cumsum - sorted_probs`)
    guarantees the top-1 token always survives even when top_p is tiny.

    if just filter(cumsum >= top_p), if top_p = 0, even the highest prob
    token will not be sampled 
    """
    sorted_probs, order = probs.sort(descending=True)
    mass_above = sorted_probs.cumsum(0) - sorted_probs
    sorted_probs = torch.where(mass_above >= top_p, 0.0, sorted_probs)
    kept = torch.zeros_like(probs).scatter(0, order, sorted_probs)
    return kept / kept.sum()

def make_generator(seed: int | None, device: torch.device) -> torch.Generator:
    '''
    create isolated RNG stream on `device` so batching never alters a req's draws
    '''
    generator = torch.Generator(device = device) 
    if seed is None:
        generator.seed() 
    else:
        generator.manual_seed(seed)
    return generator 
