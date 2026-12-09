"""CPU metadata model for atomic, compatible hybrid prefix recovery."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class Prefix:
    model_version: str
    layout: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class Component:
    """A verified logical component; allocations can be shared by prefixes.

    The producer attests the component covers this exact prefix. For KV this
    means all needed ranges; for recurrent state it means the exact endpoint.
    """
    prefix: Prefix
    role: str
    allocation: str
    nbytes: int


class PrefixCache:
    def __init__(self, required_roles):
        self.required_roles = frozenset(required_roles)
        if not self.required_roles:
            raise ValueError("at least one component role is required")
        self._entries = {}
        self._pins = Counter()
        self._refs = Counter()
        self._sizes = {}
        self._lock = RLock()

    def publish(self, prefix, components):
        """Validate every dependency before making a complete bundle visible."""
        items = tuple(components)
        if (not prefix.tokens or len(items) != len(self.required_roles)
                or {c.role for c in items} != self.required_roles
                or any(c.prefix != prefix or type(c.nbytes) is not int or c.nbytes <= 0
                       or not isinstance(c.allocation, str) or not c.allocation
                       for c in items)):
            raise ValueError("incomplete or incompatible prefix bundle")
        sizes = {}
        for c in items:
            if sizes.setdefault(c.allocation, c.nbytes) != c.nbytes:
                raise ValueError("conflicting allocation sizes")
        with self._lock:
            if prefix in self._entries:
                raise ValueError("prefix already published")
            if any(self._sizes.get(a, n) != n for a, n in sizes.items()):
                raise ValueError("conflicting allocation sizes")
            self._sizes.update(sizes)
            self._refs.update(sizes.keys())
            self._entries[prefix] = items

    @contextmanager
    def pin_longest(self, request):
        """Pin the longest compatible published boundary, or yield None."""
        with self._lock:
            hit = max(
                (p for p in self._entries
                 if p.model_version == request.model_version
                 and p.layout == request.layout
                 and request.tokens[:len(p.tokens)] == p.tokens),
                key=lambda p: len(p.tokens), default=None,
            )
            if hit is not None:
                self._pins[hit] += 1
            result = (hit, self._entries[hit]) if hit is not None else None
        try:
            yield result
        finally:
            if hit is not None:
                with self._lock:
                    self._pins[hit] -= 1
                    if not self._pins[hit]:
                        del self._pins[hit]

    def reclaim(self, prefix):
        """Remove an unpinned bundle and return physically reclaimable bytes."""
        with self._lock:
            if self._pins[prefix]:
                raise RuntimeError("prefix is pinned")
            items = self._entries.pop(prefix, ())
            freed = 0
            for allocation in {c.allocation for c in items}:
                self._refs[allocation] -= 1
                if not self._refs[allocation]:
                    del self._refs[allocation]
                    freed += self._sizes.pop(allocation)
            return freed
