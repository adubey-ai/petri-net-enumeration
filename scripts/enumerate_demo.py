"""Enumerate small Petri nets and print summary statistics."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import enumerate_nets


def main() -> None:
    print("Enumerating nets for small (P, T, W)…\n")
    print(f"{'P':>2} {'T':>2} {'W':>2}  {'count':>8}")
    print("-" * 22)

    for P in (2, 3):
        for T in (2, 3):
            for W in (1, 2):
                if P * T > 4 and W > 1:
                    continue  # skip largest combos
                nets = list(enumerate_nets(num_places=P, num_transitions=T, max_weight=W))
                print(f"{P:>2} {T:>2} {W:>2}  {len(nets):>8}")

    print("\nFirst 3 nets for (P=2, T=2, W=1):\n")
    for i, net in enumerate(enumerate_nets(num_places=2, num_transitions=2, max_weight=1)):
        if i == 3:
            break
        print(f"  net #{i}")
        print(f"    pre  = {net.pre.tolist()}")
        print(f"    post = {net.post.tolist()}")
        print(f"    C    = {net.incidence.tolist()}")


if __name__ == "__main__":
    main()
