"""Self-contained tests. Run with: python -m tests.test_petri"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import PetriNet, count_nets, enumerate_nets


def test_producer_consumer_reachability():
    """Classic 2-place producer/consumer. Incidence = [[-1, 1], [1, -1]]."""
    pre = np.array([[1, 0], [0, 1]])
    post = np.array([[0, 1], [1, 0]])
    net = PetriNet(pre, post, place_names=["buf_empty", "buf_full"])
    reach = net.reachable(np.array([1, 0]))
    assert reach == {(1, 0), (0, 1)}, reach
    print("  producer/consumer: reachability = {(1,0),(0,1)} ✓")


def test_fire_changes_marking():
    pre = np.array([[1], [0]])
    post = np.array([[0], [1]])
    net = PetriNet(pre, post)
    m = np.array([1, 0])
    assert net.enabled(m) == [0]
    m2 = net.fire(m, 0)
    assert tuple(m2) == (0, 1)
    assert net.enabled(m2) == []
    print("  firing semantics: [1,0] --t0--> [0,1], then deadlocked ✓")


def test_incidence_is_post_minus_pre():
    pre = np.array([[2, 0], [0, 1]])
    post = np.array([[0, 3], [1, 0]])
    net = PetriNet(pre, post)
    expected = np.array([[-2, 3], [1, -1]])
    assert np.array_equal(net.incidence, expected)
    print("  incidence matrix: C = post - pre ✓")


def test_enumeration_small():
    n_all = count_nets(num_places=2, num_transitions=2, max_weight=1,
                       require_connected=False, require_no_dead=False, require_bounded=False)
    n_filtered = count_nets(num_places=2, num_transitions=2, max_weight=1)
    assert n_all == 256, n_all  # 2^(2*2*2) = 256 raw nets
    assert 0 < n_filtered < n_all
    print(f"  enumeration P=T=2 W=1: raw={n_all} filtered={n_filtered} ✓")


def test_structurally_bounded():
    pre = np.array([[1, 0], [0, 1]])
    post = np.array([[0, 1], [1, 0]])
    assert PetriNet(pre, post).is_structurally_bounded()

    pre = np.array([[1]])
    post = np.array([[2]])
    assert not PetriNet(pre, post).is_structurally_bounded()
    print("  structural boundedness check ✓")


if __name__ == "__main__":
    print("Running Petri net tests…")
    test_fire_changes_marking()
    test_incidence_is_post_minus_pre()
    test_producer_consumer_reachability()
    test_structurally_bounded()
    test_enumeration_small()
    print("All tests passed.")
