"""r3.10g: the rank route once order 3 is filled while order 2 is still short.

S_3 = dim I_<=3 means the certified basis spans I_<=3 over C(z); the ideal is generated in
orders <= 3 (Corollary 'cz'), so the basis generates it and the rank bound is 2h + 2 at
K = 3, whatever S_2 says.  The long pass over h11 = 5's survivors found such a class
(01f8c4bfbf02: S_2 9/10, S_3 44/44 when its hour ran out); before r3.10g the ladder checked
the bound only once order 2 was filled, so the class searched on for its missing order-2
operator and the timeout lost the proof.

On the octic (h = 2: t_2 = 1, t_3 = 4) the ideal is spanned at order <= 3 by its order-2
operator L, theta_0 L, theta_1 L and its order-3 operator M.  Four order-3 members of the
ideal -- theta_0 L, theta_0 L + L, theta_1 L, M -- fill S_3 while S_2 stays 0/1.

Also r3.10g: a chart number past the census says so (solve(basis=K), solve_one.py
--chart-number K)."""
import pytest

import toricpf.ideal as pf
from toricpf import driver
from toricpf.driver import solve
from toricpf.examples import EXAMPLES, operators
from toricpf.ideal import CzBasis, PFIdeal


def _order_three_members():
    L, M = operators("OCTIC")
    assert (L.order, M.order) == (2, 3)
    return [L.theta_mul(0), L.theta_mul(0) + L, L.theta_mul(1), M]


def test_order_3_filled_gives_the_rank_bound_without_order_2():
    ex = EXAMPLES["OCTIC"]
    I = PFIdeal.from_charges(ex["mum_charges"], mori_rays=ex["mori_rays"])
    B = CzBasis(I)
    for g in _order_three_members():
        assert B.offer(g)
    assert (B.dim(2), B.target(2), B.dim(3), B.target(3)) == (0, 1, 4, 4)
    assert B.filled(3) and not B.filled(2)
    assert I.holonomic_rank_bound(ops=B.ops)[0] == 2 * 2 + 2
    assert driver._rank_check_due(2, B, None)
    assert not driver._rank_check_due(2, B, "rung 1")            # once proven, not again
    assert not driver._rank_check_due(1, B, None)
    # three of the four leave S_3 short: no check while order 2 is short too
    B3 = CzBasis(I)
    for g in _order_three_members()[:3]:
        B3.offer(g)
    assert not B3.filled(3) and not driver._rank_check_due(2, B3, None)


@pytest.mark.parametrize("goal", ["proof", "basis"])
def test_solve_proves_by_rank_once_order_3_is_filled(goal, monkeypatch, capsys):
    """solve() with the four order-3 members as its only seeds and searches that find
    nothing: proven by the rank bound on the first rung, short at order 2.  With
    goal="proof" the ladder stops there; with goal="basis" it goes on (and runs out)."""
    ex = EXAMPLES["OCTIC"]

    def seed(self, relations=None, certify=True, check_contained=False, **kw):
        return [self.add(g) for g in _order_three_members()]

    def nothing(self, order, zdeg, **kw):
        self.last_uncertified, self.last_certified_search = [], []
        return []
    monkeypatch.setattr(PFIdeal, "seed_gkz", seed)
    monkeypatch.setattr(PFIdeal, "search_certified", nothing)
    rungs = [[(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]]
    I = solve(charges=ex["mum_charges"], mori_rays=ex["mori_rays"], rungs=rungs, goal=goal,
              verbose=True)
    cz = I.setup["cz"]
    assert cz["route"] == "rank" and cz["proven_rung"] == "rung 1"
    assert cz["complete"] and cz["filled"] is False
    assert cz["dims"][2] == (0, 1) or list(cz["dims"][2]) == [0, 1]
    ran = [r["rung"] for r in I.setup["ladder"]]
    assert ran == (["rung 1"] if goal == "proof" else ["rung 1", "rung 2"])
    out = capsys.readouterr().out
    assert "proven on 'rung 1' by the rank bound (6 = 2h+2)" in out
    assert ("the ladder goes on for the filtered basis" in out) == (goal == "basis")


def test_chart_number_past_the_census():
    ex = EXAMPLES["P1FOUR"]
    with pytest.raises(ValueError, match="the census has only 1 MUM chart"):
        pf.mum_setup(ex["charges"], ex["mori_rays"], basis=1)
