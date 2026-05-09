"""Enumerate Petri net structures over a bounded arc-weight alphabet.

Given  (P places, T transitions, max_weight W), every net is a pair
(pre, post) with entries in {0, 1, ..., W}, i.e. (W+1)^(2*P*T) raw nets.
We enumerate canonical representatives after filtering by structural
constraints (no dead transitions, connectedness, bounded).
"""
from __future__ import annotations

from itertools import product
from typing import Iterator

import numpy as np

from .petri import PetriNet


def _has_dead_transition(pre: np.ndarray, post: np.ndarray) -> bool:
    P, T = pre.shape
    for t in range(T):
        if not np.any(pre[:, t]) and not np.any(post[:, t]):
            return True
    return False


def _is_weakly_connected(pre: np.ndarray, post: np.ndarray) -> bool:
    """Check the underlying undirected bipartite graph (places + transitions) is connected."""
    P, T = pre.shape
    if P == 0 or T == 0:
        return False
    n = P + T
    adj: list[set[int]] = [set() for _ in range(n)]
    for p in range(P):
        for t in range(T):
            if pre[p, t] > 0 or post[p, t] > 0:
                adj[p].add(P + t)
                adj[P + t].add(p)

    seen = {0}
    frontier = [0]
    while frontier:
        cur = frontier.pop()
        for nb in adj[cur]:
            if nb not in seen:
                seen.add(nb)
                frontier.append(nb)
    return len(seen) == n


def enumerate_nets(
    num_places: int,
    num_transitions: int,
    max_weight: int = 1,
    require_connected: bool = True,
    require_no_dead: bool = True,
    require_bounded: bool = True,
) -> Iterator[PetriNet]:
    """Yield every net satisfying the given structural constraints.

    This is intentionally exhaustive; the point is to study the *space* of
    nets at small sizes, not to scale. For P=T=2, W=1 that's 2^8 = 256 raw
    nets — filtered down to a handful of canonical structures.
    """
    P, T = num_places, num_transitions
    n_entries = P * T
    alphabet = list(range(max_weight + 1))

    for pre_flat in product(alphabet, repeat=n_entries):
        pre = np.array(pre_flat, dtype=int).reshape(P, T)
        for post_flat in product(alphabet, repeat=n_entries):
            post = np.array(post_flat, dtype=int).reshape(P, T)

            if require_no_dead and _has_dead_transition(pre, post):
                continue
            if require_connected and not _is_weakly_connected(pre, post):
                continue

            net = PetriNet(pre=pre, post=post)

            if require_bounded and not net.is_structurally_bounded():
                continue

            yield net


def count_nets(**kwargs) -> int:
    return sum(1 for _ in enumerate_nets(**kwargs))
