"""Targeted sets: a search on a given rung with the operators of an earlier run as known
operators -- what a targeted search does with a target found by other means (the development
tools' box route, say).  Public solve() options only (charges=, rungs=, known_ops=).

The tetraquadric (P1)^4[2,2,2,2] with the GKZ box operator of z_1 left out of the seeds and the
two other order-2 operators given as known operators: five of six order-2 operators, the missing
one on {1, z_1}.  55ba90d91e04 (h11 = 5, tests/box_55ba90d91e04.json): the class no ladder
closed by 31 Oct, its record's ten operators, and the minimal S of its axis box
[1, 1, 4, 3, 2] (16 monomials, degree 11) that holds the missing order-2 direction."""
import itertools
import json
from fractions import Fraction
from pathlib import Path

import pytest

import toricpf.ideal as _ideal
from toricpf.driver import solve
from toricpf.ideal import Ansatz, CzBasis, PFOperator

TQ = [[-2] + [1 if j // 2 == a else 0 for j in range(8)] for a in range(4)]
O = (0, 0, 0, 0)
E = [tuple(int(i == j) for j in range(4)) for i in range(4)]
RUNGS = [("step 1", frozenset({O})), ("step 2", frozenset({O, E[0]})),
         ("step 3", frozenset({O, E[0], E[1]})), ("step 4", frozenset({O, *E}))]

# the minimal S of 55ba90d91e04's axis box [1, 1, 4, 3, 2] (r3.11.2): 16 monomials, degree 11
S_55BA = [(0, 0, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 1, 1, 1), (0, 0, 4, 2, 2), (0, 1, 4, 2, 2),
          (1, 0, 0, 2, 1), (1, 0, 1, 1, 1), (1, 0, 1, 2, 1), (1, 0, 2, 2, 1), (1, 0, 2, 3, 2),
          (1, 0, 3, 2, 2), (1, 0, 3, 3, 2), (1, 0, 4, 3, 2), (1, 1, 2, 3, 2), (1, 1, 3, 3, 2),
          (1, 1, 4, 3, 2)]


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


def _box_55ba():
    """55ba90d91e04's fixture: (h, charges, Mori rays, the ten known operators)."""
    d = json.loads((Path(__file__).parent / "box_55ba90d91e04.json").read_text())
    h, Q = d["h11"], d["charges"]
    rays = [[sum(int(c) * Q[i][j] for i, c in enumerate(coef)) for j in range(len(Q[0]))]
            for coef in d["mori_coords"]]
    known = [(PFOperator({(tuple(a), tuple(b)): Fraction(c) for a, b, c in t}, h=h), "known")
             for t in d["basis_terms"]]
    return h, Q, rays, known


def _mori(h):
    zero = (0,) * h
    return frozenset([zero] + [tuple(int(i == j) for j in range(h)) for i in range(h)])


def test_given_rungs_find_the_missing_seed_on_step_2(full, one_seed_left_out):
    cz0, known = full
    I = solve(charges=TQ, mori_rays=TQ, rungs=RUNGS, known_ops=[(g, "known") for g in known],
              verbose=False)
    cz = I.setup["cz"]
    assert cz["complete"] and cz["filled"] and cz["fingerprint"] == cz0["fingerprint"]
    assert cz["closing_rung"] == "step 2"
    assert [e["searched_orders"] for e in I.setup["ladder"]] == [[2], [2]]


def test_the_box_target_proves_55ba90d91e04():
    """From the 31 Oct record's ten operators, the box route's target S as a rung after the Mori
    rung proves the class with the filtration filled (about 5 s)."""
    h, Q, rays, known = _box_55ba()
    I = solve(charges=Q, mori_rays=rays, known_ops=known, goal="proof", verbose=False,
              rungs=[("Mori degree <= 1", _mori(h)), ("box S", frozenset(S_55BA))])
    cz = I.setup["cz"]
    assert cz["complete"] and cz["filled"] and cz["dims"][2] == (10, 10)
    assert cz["closing_rung"] == "box S"


@pytest.mark.slow
def test_a_targeted_set_keeps_its_operator_after_a_larger_table():
    """r3.11.4: a search on a set that does not contain the earlier ones is gauged by its own
    products.  55ba90d91e04's box S holds the missing order-2 direction; after the order's table
    has grown over the rest of the box (the known operators' products only, no search), the
    search on S still finds it.  Until r3.11.4 the union's pivots gauged 58 of S's 336 columns
    (S's own products gauge 12) and the search found nothing -- how the box route, run from the
    ladder's '+ graver' rung, missed it on 4 Nov."""
    h, Q, rays, known = _box_55ba()
    mori = _mori(h)
    S = frozenset(S_55BA)
    box = frozenset(itertools.product(*[range(x + 1) for x in (1, 1, 4, 3, 2)]))
    I = solve(charges=Q, mori_rays=rays, known_ops=known, rungs=[("Mori degree <= 1", mori)],
              goal="proof", verbose=False)
    T = I._table(2)
    T.extend(I, Ansatz(h, 2, mori | (box - S)))
    rows = len(T.rows)
    new = I.search(2, S)
    assert I.steps[-1].own_gauge and len(I._table(2).rows) == rows
    B = CzBasis(I, 2)
    B.offer_all([g for g, _ in known if g.order <= 2])
    assert B.dim(2) == 9
    assert B.offer_all(new) == 1 and B.dim(2) == B.target(2) == 10
