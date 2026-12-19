def page_hash(prev_hash: int | None, tokens: tuple[int, ...]) -> int:
    '''
    hash a full page from its 16 token ids (page_size = 16) 
    and the previous page's hash 

    note:
    chaining hashses binds a page's identity to its entire preceding prefix 
    the same 17 tokens after a differnet prefix produce diff K V states 
    and must never collide with this entry 
    '''

    return hash((prev_hash, tokens))

class PrefixCache:
    '''
    bi-directional index between named prefix hashes and physical pool page ids 
    
    page_of: hash -> page 
    entry: page -> (hash, prev_hash, tokens) 
    '''

    def __init__(self): 
        self.page_of: dict[int, int] = {} 
        self.entry: dict[int, tuple[int, int | None, tuple[int, ...]]] = {} 

    def register(
        self, 
        h: int, 
        prev: int | None, 
        tokens: tuple[int, ...], 
        page: int
    ) -> None:
        '''
        map hash `h` to `page` unless another page already holds this prefix 
        '''
        if h in self.page_of:
            return 
        self.page_of[h] = page 
        self.entry[page] = (h, prev, tokens) 

    def lookup(
        self,
        h: int,
        prev: int | None,
        tokens: tuple[int, ...]
    ) -> int | None:
        '''
        return the physical page holding `(prev, tokens)` or None 

        note:
        verifies exact `(prev, tokens)` equality on hit so a hash collision 
        triggers a harmless recompute instead of corrupting attention outputs 
        '''
        page = self.page_of.get(h) 
        if page is None:
            return None 
        
        _, stored_prev, stored_tokens = self.entry[page] 
        return page if (stored_prev, stored_tokens) == (prev, tokens) else None

    def knows(self, page: int) -> bool:
        """
        True if `page` holds a registered prefix worth 
        retaining in LRU after release
        """
        return page in self.entry

    def forget(self, page: int) -> None:
        """
        remove `page` from the index right before its contents are overwritten
        """
        h = self.entry.pop(page)[0]
        del self.page_of[h]

        
            