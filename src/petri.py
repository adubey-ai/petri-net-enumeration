"""Petri net representation with incidence-matrix semantics and token-game execution."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PetriNet:
    """A place/transition net represented by two non-negative integer matrices.

    Attributes
    ----------
    pre : (P, T) matrix where pre[p, t] = arc weight from place p into transition t.
    post : (P, T) matrix where post[p, t] = arc weight from transition t back to place p.

    The *incidence matrix* is  C = post - pre.
    Firing transition t from marking m yields  m' = m + C[:, t]  when enabled (m >= pre[:, t]).
    """

    pre: np.ndarray
    post: np.ndarray
    place_names: list[str] = field(default_factory=list)
    transition_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pre = np.asarray(self.pre, dtype=int)
        self.post = np.asarray(self.post, dtype=int)
        if self.pre.shape != self.post.shape:
            raise ValueError("pre and post must have the same shape")
        p, t = self.pre.shape
        if not self.place_names:
            self.place_names = [f"p{i}" for i in range(p)]
        if not self.transition_names:
            self.transition_names = [f"t{j}" for j in range(t)]

    @property
    def num_places(self) -> int:
        return self.pre.shape[0]

    @property
    def num_transitions(self) -> int:
        return self.pre.shape[1]

    @property
    def incidence(self) -> np.ndarray:
        return self.post - self.pre

    def enabled(self, marking: np.ndarray) -> list[int]:
        m = np.asarray(marking, dtype=int)
        return [t for t in range(self.num_transitions) if np.all(m >= self.pre[:, t])]

    def fire(self, marking: np.ndarray, t: int) -> np.ndarray:
        m = np.asarray(marking, dtype=int)
        if np.any(m < self.pre[:, t]):
            raise ValueError(f"transition {t} is not enabled at {m.tolist()}")
        return m + self.incidence[:, t]

    def reachable(self, marking: np.ndarray, max_states: int = 10_000) -> set[tuple[int, ...]]:
        """Breadth-first reachability set; caps at ``max_states`` to bound unbounded nets."""
        start = tuple(int(x) for x in marking)
        seen: set[tuple[int, ...]] = {start}
        frontier = [start]
        while frontier and len(seen) < max_states:
            cur = frontier.pop()
            m = np.array(cur, dtype=int)
            for t in self.enabled(m):
                nxt = tuple(int(x) for x in self.fire(m, t))
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append(nxt)
        return seen

    def is_structurally_bounded(self) -> bool:
        """True iff there exists y > 0 with y^T C <= 0 (positive place invariant dominating)."""
        C = self.incidence
        from itertools import product

        P = self.num_places
        for coeffs in product(range(1, 3), repeat=P):
            y = np.array(coeffs, dtype=int)
            if np.all(y @ C <= 0):
                return True
        return False
