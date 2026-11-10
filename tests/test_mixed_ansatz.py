"""r3.10m.1 (draft): the mixed-order ansatz -- a GradedSet z-bound whose `low` monomials carry
theta-terms of order below the search's order only (theta^1 and theta^0 at order 2), so that an
order-2 search can keep its symbol on a small set and spread its lower-order part wider.

The driver tests use the tetraquadric (P1)^4[2,2,2,2] as test_targeted_sets.py does: the
GKZ box operator of z_1 left out of the seeds, the two other order-2 operators given as known
operators, and the missing operator on {1, z_1}, with theta^2-terms on both monomials."""
import pytest

import toricpf.ideal as _ideal
from toricpf.driver import solve
from toricpf.ideal import Ansatz, GradedSet, PFOperator, ansatz_size, graded_monomials

TQ = [[-2] + [1 if j // 2 == a else 0 for j in range(8)] for a in range(4)]
O = (0, 0, 0, 0)
E = [tuple(int(i == j) for j in range(4)) for i in range(4)]


def test_graded_set_equality_and_parts():
    g = GradedSet({O, E[0]}, {E[1], E[0]})
    assert set(g) == {O, E[0], E[1]} and g.low == {E[1]} and g.top == {O, E[0]}
    assert g != frozenset(g) and GradedSet(g, ()) == frozenset(g)
    assert hash(GradedSet({O}, ())) == hash(frozenset({O}))
    assert {g: 1}[GradedSet({E[0], O}, {E[1]})] == 1
    assert graded_monomials({O}, {E[0]}) == GradedSet({O}, {E[0]})
    import pickle
    assert pickle.loads(pickle.dumps(g)) == g


def test_ansatz_on_a_graded_set():
    h = 4
    g = GradedSet({O}, {E[0], E[1]})
    V = Ansatz(h, 2, g)
    mon = V.monomials()
    assert len(mon) == len(V) == 15 + 2 * 5 == ansatz_size(h, 2, g)
    assert (O, (2, 0, 0, 0)) in V and (E[0], (1, 0, 0, 0)) in V and (E[0], O) in V
    assert (E[0], (2, 0, 0, 0)) not in V and (E[0], (1, 1, 0, 0)) not in V
    assert all(sum(b) <= 1 for a, b in mon if a != O)
    assert ansatz_size(h, 2, frozenset(g)) == 3 * 15
    with pytest.raises(ValueError):
        Ansatz(h, (2, 2, 2, 2), g)                  # a box order and a graded set do not mix


def test_product_fits_respects_the_low_monomials():
    I = _ideal.PFIdeal.__new__(_ideal.PFIdeal)        # _product_fits reads no state
    # theta_1^2 + z_1 theta_1: theta^2 on 1, theta^1 on z_1
    g = PFOperator({(O, (2, 0, 0, 0)): 1, (E[0], (1, 0, 0, 0)): 1}, h=4)
    V = Ansatz(4, 2, GradedSet({O, E[1]}, {E[0], (1, 1, 0, 0)}))
    assert _ideal.PFIdeal._product_fits(I, g, O, O, V)
    # shifted by z_2 its theta^2-term lands on z_2 (top) and its theta^1-term on z_1 z_2 (low)
    assert _ideal.PFIdeal._product_fits(I, g, E[1], O, V)
    # shifted by z_1 its theta^2-term lands on z_1, which is low: no
    assert not _ideal.PFIdeal._product_fits(I, g, E[0], O, V)
    # theta^2 on z_1 itself does not fit
    h2 = PFOperator({(O, (1, 0, 0, 0)): 1, (E[0], (2, 0, 0, 0)): 1}, h=4)
    assert not _ideal.PFIdeal._product_fits(I, h2, O, O, V)


@pytest.fixture(scope="module")
def full():
    I = solve(charges=TQ, mori_rays=TQ, verbose=False)
    cz = I.setup["cz"]
    known = [g for g, o in zip(cz["unreduced_basis"], cz["found_on"]) if o != "GKZ seed"]
    assert len(known) == 2
    return cz, known


@pytest.fixture
def one_seed_left_out(monkeypatch):
    orig = _ideal.gkz_operators

    def gkz(*a, **k):
        return [g for g in orig(*a, **k) if E[0] not in {m for m, _ in g.terms}]
    monkeypatch.setattr(_ideal, "gkz_operators", gkz)


def _solve(full, zset):
    _, known = full
    I = solve(charges=TQ, mori_rays=TQ, rungs=[("mixed", zset)],
              known_ops=[(g, "known") for g in known], verbose=False)
    return I, I.setup["cz"]


def test_a_mixed_rung_finds_the_missing_operator(full, one_seed_left_out):
    cz0, _ = full
    I, cz = _solve(full, GradedSet({O, E[0]}, {E[1], E[2], (1, 1, 0, 0)}))
    assert cz["complete"] and cz["filled"] and cz["fingerprint"] == cz0["fingerprint"]
    assert I.setup["ladder"][0]["monomials"] == 5


def test_a_mixed_rung_without_its_symbol_monomial_does_not(full, one_seed_left_out):
    # the missing operator has theta^2-terms on z_1, which is low here
    I, cz = _solve(full, GradedSet({O}, {E[0], E[1]}))
    assert not cz["filled"]
    assert I.setup["ladder"][0]["dims"][2][0] < I.setup["ladder"][0]["dims"][2][1]


def test_an_empty_low_part_is_the_plain_search(full, one_seed_left_out):
    cz0, _ = full
    _, cz = _solve(full, GradedSet({O, E[0]}, ()))
    _, cz2 = _solve(full, frozenset({O, E[0]}))
    assert cz["fingerprint"] == cz2["fingerprint"] == cz0["fingerprint"]
