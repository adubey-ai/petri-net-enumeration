# Petri Net Enumeration via the Incidence Matrix

A small research codebase for **exhaustively enumerating Petri net structures**
over a bounded arc-weight alphabet, with classical token-game semantics
implemented directly on the incidence matrix.

## Background

A place/transition Petri net is specified by two non-negative integer matrices:

- `pre[p, t]`  — arc weight from place *p* into transition *t*
- `post[p, t]` — arc weight from transition *t* back to place *p*

The **incidence matrix** is `C = post - pre`. Firing a transition *t* from
marking *m* yields `m' = m + C[:, t]`, provided *t* is enabled (`m >= pre[:, t]`).

Fixing `(P, T, W)` — places, transitions, max arc weight — the raw space of
nets has size `(W+1)^(2·P·T)`. Filtering by structural predicates (connected,
no dead transitions, structurally bounded) cuts this down to the meaningful
canonical families.

## What's here

- `src/petri.py` — `PetriNet` class: firing, reachability, structural boundedness.
- `src/enumerate.py` — generator over `(pre, post)` pairs with configurable filters.
- `scripts/enumerate_demo.py` — prints counts for small `(P, T, W)`.
- `tests/test_petri.py` — end-to-end checks (producer/consumer, incidence algebra, enumeration sanity).

## Run

```bash
python -m tests.test_petri            # run all tests
python scripts/enumerate_demo.py      # print enumeration summary
```

No dependencies beyond `numpy`.

## Example

The two-place producer/consumer net:

```
pre  = [[1, 0],     post = [[0, 1],     C = [[-1,  1],
        [0, 1]]             [1, 0]]          [ 1, -1]]
```

has reachable set `{(1, 0), (0, 1)}` from the initial marking `(1, 0)` — the
token oscillates between "buffer empty" and "buffer full".
