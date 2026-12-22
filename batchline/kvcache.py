"""Paged KV-cache block manager (simulator).

Models the block-table idea behind paged attention: a sequence's KV cache is
split into fixed-size blocks that need not be contiguous. Full blocks are
content-addressed by a chained prefix hash, so identical prefixes share blocks
(prefix caching). Blocks carry reference counts; unreferenced cached blocks are
evicted least-recently-used first when space is needed.

This is a CPU-side accounting model. It allocates no GPU memory and runs no
attention kernel; it exists to make allocation, sharing, fragmentation and
eviction behaviour inspectable and testable.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field


class CacheExhausted(RuntimeError):
    """Raised when no block can be allocated or evicted."""


def _prefix_hash(parent: str, tokens: tuple[int, ...]) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(parent.encode())
    for tok in tokens:
        h.update(tok.to_bytes(4, "little", signed=False))
    return h.hexdigest()


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    content_hash: str | None = None  # set only for full, cacheable blocks
    token_count: int = 0
    last_used_tick: int = 0


@dataclass
class Allocation:
    request_id: str
    block_ids: list[int]
    token_count: int
    cache_hits: int = 0  # blocks reused via prefix cache
    cache_misses: int = 0

    @property
    def hit_ratio(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total else 0.0


@dataclass
class CacheStats:
    total_blocks: int
    used_blocks: int
    cached_blocks: int  # unreferenced but retained for prefix reuse
    free_blocks: int
    evictions: int
    prefix_hits: int
    prefix_misses: int
    internal_fragmentation_tokens: int

    @property
    def hit_ratio(self) -> float:
        total = self.prefix_hits + self.prefix_misses
        return self.prefix_hits / total if total else 0.0

    @property
    def utilization(self) -> float:
        return self.used_blocks / self.total_blocks if self.total_blocks else 0.0


class KVCacheManager:
    """Fixed-size block allocator with prefix caching and LRU eviction."""

    def __init__(self, total_blocks: int, block_size: int = 16) -> None:
        if total_blocks <= 0:
            raise ValueError("total_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.total_blocks = total_blocks
        self.block_size = block_size
        self._blocks = [Block(i) for i in range(total_blocks)]
        self._free: list[int] = list(range(total_blocks - 1, -1, -1))
        # content_hash -> block_id, ordered LRU -> MRU
        self._cache: OrderedDict[str, int] = OrderedDict()
        self._allocations: dict[str, Allocation] = {}
        self._tick = 0
        self._evictions = 0
        self._hits = 0
        self._misses = 0

    # -- internals ---------------------------------------------------------
    def _touch(self, block: Block) -> None:
        self._tick += 1
        block.last_used_tick = self._tick
        if block.content_hash is not None and block.content_hash in self._cache:
            self._cache.move_to_end(block.content_hash)

    def _obtain_block(self) -> Block:
        """Return a free block, evicting an unreferenced cached block if needed."""
        if self._free:
            return self._blocks[self._free.pop()]
        for content_hash, block_id in list(self._cache.items()):
            block = self._blocks[block_id]
            if block.ref_count == 0:
                del self._cache[content_hash]
                block.content_hash = None
                block.token_count = 0
                self._evictions += 1
                return block
        raise CacheExhausted(
            f"all {self.total_blocks} KV blocks are referenced; cannot allocate"
        )

    def blocks_needed(self, token_count: int) -> int:
        if token_count < 0:
            raise ValueError("token_count must be >= 0")
        return -(-token_count // self.block_size)

    def can_allocate(self, tokens: list[int]) -> bool:
        """True if allocation would succeed (counting prefix-cache reuse)."""
        needed_new = 0
        parent = ""
        for start in range(0, len(tokens), self.block_size):
            chunk = tuple(tokens[start : start + self.block_size])
            if len(chunk) == self.block_size:
                parent = _prefix_hash(parent, chunk)
                if parent in self._cache:
                    continue
            needed_new += 1
        evictable = sum(
            1 for bid in self._cache.values() if self._blocks[bid].ref_count == 0
        )
        return needed_new <= len(self._free) + evictable

    # -- public API --------------------------------------------------------
    def allocate(self, request_id: str, tokens: list[int]) -> Allocation:
        """Allocate blocks for ``tokens``, reusing cached prefix blocks.

        Atomic: on exhaustion every partial allocation is rolled back.
        """
        if request_id in self._allocations:
            raise ValueError(f"request {request_id!r} already has an allocation")
        if any(t < 0 for t in tokens):
            raise ValueError("token ids must be non-negative")
        alloc = Allocation(request_id=request_id, block_ids=[], token_count=len(tokens))
        parent = ""
        try:
            for start in range(0, len(tokens), self.block_size):
                chunk = tuple(tokens[start : start + self.block_size])
                full = len(chunk) == self.block_size
                chunk_hash = _prefix_hash(parent, chunk) if full else None
                if full:
                    parent = chunk_hash  # type: ignore[assignment]
                if chunk_hash is not None and chunk_hash in self._cache:
                    block = self._blocks[self._cache[chunk_hash]]
                    block.ref_count += 1
                    self._touch(block)
                    alloc.block_ids.append(block.block_id)
                    alloc.cache_hits += 1
                    self._hits += 1
                    continue
                block = self._obtain_block()
                block.ref_count = 1
                block.token_count = len(chunk)
                block.content_hash = chunk_hash
                if chunk_hash is not None:
                    self._cache[chunk_hash] = block.block_id
                self._touch(block)
                alloc.block_ids.append(block.block_id)
                alloc.cache_misses += 1
                self._misses += 1
        except CacheExhausted:
            for block_id in alloc.block_ids:
                self._release_block(self._blocks[block_id])
            raise
        self._allocations[request_id] = alloc
        return alloc

    def append_token(self, request_id: str, token: int) -> int:
        """Append one decoded token; returns the block id now holding it.

        When the tail block fills up it becomes cacheable, but its content is
        not known to this manager token-by-token for hashing purposes beyond
        the append path, so appended blocks are hashed from their token list
        tracked here.
        """
        alloc = self._allocations.get(request_id)
        if alloc is None:
            raise KeyError(f"unknown request {request_id!r}")
        if token < 0:
            raise ValueError("token id must be non-negative")
        tail_full = alloc.token_count % self.block_size == 0
        if not alloc.block_ids or tail_full:
            block = self._obtain_block()
            block.ref_count = 1
            block.token_count = 0
            block.content_hash = None
            alloc.block_ids.append(block.block_id)
        block = self._blocks[alloc.block_ids[-1]]
        # Copy-on-write: a shared tail block must not be mutated in place.
        if block.ref_count > 1:
            new_block = self._obtain_block()
            new_block.ref_count = 1
            new_block.token_count = block.token_count
            new_block.content_hash = None
            block.ref_count -= 1
            alloc.block_ids[-1] = new_block.block_id
            block = new_block
        block.token_count += 1
        alloc.token_count += 1
        self._touch(block)
        return block.block_id

    def _release_block(self, block: Block) -> None:
        block.ref_count -= 1
        if block.ref_count < 0:  # pragma: no cover - invariant guard
            raise RuntimeError("block ref_count underflow")
        if block.ref_count == 0 and block.content_hash is None:
            block.token_count = 0
            self._free.append(block.block_id)
        # Referenced->0 cached blocks stay in _cache for prefix reuse.

    def free(self, request_id: str) -> None:
        alloc = self._allocations.pop(request_id, None)
        if alloc is None:
            raise KeyError(f"unknown request {request_id!r}")
        for block_id in alloc.block_ids:
            self._release_block(self._blocks[block_id])

    def allocation(self, request_id: str) -> Allocation | None:
        return self._allocations.get(request_id)

    def stats(self) -> CacheStats:
        used = sum(1 for b in self._blocks if b.ref_count > 0)
        cached = sum(
            1 for b in self._blocks if b.ref_count == 0 and b.content_hash is not None
        )
        fragmentation = 0
        seen: set[int] = set()
        for alloc in self._allocations.values():
            capacity = len(alloc.block_ids) * self.block_size
            # Shared blocks are counted once to avoid double-charging.
            shared = [b for b in alloc.block_ids if b in seen]
            seen.update(alloc.block_ids)
            fragmentation += capacity - alloc.token_count - len(shared) * self.block_size
        return CacheStats(
            total_blocks=self.total_blocks,
            used_blocks=used,
            cached_blocks=cached,
            free_blocks=len(self._free),
            evictions=self._evictions,
            prefix_hits=self._hits,
            prefix_misses=self._misses,
            internal_fragmentation_tokens=max(0, fragmentation),
        )
