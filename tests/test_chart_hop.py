"""The chart hop (r3.10j): z-degrees in another chart read off the exponents, the choice of chart
from the operators found so far, operators handed to solve() as known, the hop's decision in
solve() (X30, with a stand-in for the second solve), and (slow) that a basis moved back into
another chart has the fingerprint of the run made there."""
import pytest

import toricpf.ideal as pf
from toricpf.driver import solve
from toricpf.examples import EXAMPLES, operators
from toricpf.ideal import CzBasis, PFOperator, chart_change_matrix, charges_with_origin, mum_bases

OCTIC = [[-4, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, -2]]


def _moved(ops, Q_old, Q_new):
    N = chart_change_matrix(charges_with_origin(Q_old), charges_with_origin(Q_new))
    return [g.change_chart(N).strip_content() for g in ops]


def test_moved_z_degree_is_change_chart():
    """moved_z_degree reads off the exponents what change_chart(N).strip_content() gives: X30's
    eleven operators of its LLL chart, moved into each census chart and into the MUM chart."""
    ex = EXAMPLES["X30"]
    Q = charges_with_origin(ex["charges"])
    for L in [L for _, L in mum_bases(ex["mum_charges"], ex["mori_rays"])] + [ex["mum_charges"]]:
        N = chart_change_matrix(Q, charges_with_origin(L))
        for g in operators("X30"):
            assert pf.moved_z_degree(g, N) == g.change_chart(N).strip_content().z_degree


def test_chart_hop_choice_on_x30():
    """X30's operators are smaller in its second census chart -- largest z-degree 15 -> 9, total
    68 -> 44, support rays 180 -> 112 -- and from there no chart is smaller."""
    ex = EXAMPLES["X30"]
    mum = charges_with_origin(ex["mum_charges"])
    bases = mum_bases(mum, ex["mori_rays"])
    ops0 = _moved(operators("X30"), ex["charges"], mum)
    k, here, scores = pf.chart_hop_choice(ops0, mum, bases)
    assert (k, here, scores) == (1, (15, 68, 180), [(15, 68, 180), (9, 44, 112)])
    L1 = bases[1][1]
    assert pf.chart_hop_choice(_moved(ops0, mum, L1), L1, bases) == (None, (9, 44, 112), scores)
    assert pf.chart_hop_choice(ops0, mum, []) == (None, here, [])


def test_known_ops():
    """known_ops: certified, offered before the ladder, recorded by their label; given in the
    coordinates of charges= and moved into the chart of the search when that is another (here
    the census chart, since the given rows are not a MUM chart); one that does not annihilate
    the period is an error; they need charges=."""
    I = solve(charges=OCTIC, mori_rays=OCTIC, verbose=False)
    ops = list(I.setup["cz"]["basis"])
    J = solve(charges=OCTIC, mori_rays=OCTIC, known_ops=[(g, "known") for g in ops], verbose=False)
    assert J.setup["cz"]["complete"] and J.setup["cz"]["fingerprint"] == I.setup["cz"]["fingerprint"]
    assert "known" in J.setup["cz"]["found_on"]
    other = [[a + b for a, b in zip(OCTIC[0], OCTIC[1])], OCTIC[1]]      # Q1 + Q2, Q2: not MUM
    K0 = solve(charges=other, mori_rays=OCTIC, verbose=False)
    K = solve(charges=other, mori_rays=OCTIC, known_ops=_moved(ops, OCTIC, other), verbose=False)
    assert [list(r) for r in K.setup["charges"]] != other
    assert K.setup["cz"]["complete"] and K.setup["cz"]["fingerprint"] == K0.setup["cz"]["fingerprint"]
    assert "given" in K.setup["cz"]["found_on"]
    with pytest.raises(ValueError, match="does not annihilate"):
        solve(charges=OCTIC, mori_rays=OCTIC, verbose=False,
              known_ops=[PFOperator({((0, 0), (2, 0)): 1}, h=2)])
    with pytest.raises(ValueError, match="need charges="):
        solve(points=[[1, 0, 0, 0]], known_ops=ops, verbose=False)


@pytest.mark.filterwarnings("ignore:the rank certificate")      # theta_1^2 in the basis, below
def test_known_certify_proof():
    """known_certify="proof" (r3.11.18): the known operators are certified only when a proof
    is claimed and they are in the basis -- the same proof as "entry"; a solve that proves
    nothing certifies none of them; an operator that does not annihilate the period is no
    error on entry, and no proof (it is under not_certified) when it is in the basis."""
    I = solve(charges=OCTIC, mori_rays=OCTIC, verbose=False)
    ops = list(I.setup["cz"]["basis"])
    J = solve(charges=OCTIC, mori_rays=OCTIC, known_ops=[(g, "known") for g in ops],
              known_certify="proof", verbose=False)
    cz = J.setup["cz"]
    assert cz["complete"] and cz["fingerprint"] == I.setup["cz"]["fingerprint"]
    assert not cz["not_certified"] and "known" in cz["found_on"]      # certified: in the basis
    assert cz["known_uncertified"] == len(ops) - cz["found_on"].count("known")   # the others not
    rung = [("nothing", frozenset({(0, 0)}))]
    entry = solve(charges=OCTIC, mori_rays=OCTIC, known_ops=ops[:1], rungs=rung, goal="proof",
                  last_resort="never", verbose=False).setup["cz"]
    proof = solve(charges=OCTIC, mori_rays=OCTIC, known_ops=ops[:1], rungs=rung, goal="proof",
                  last_resort="never", known_certify="proof", verbose=False).setup["cz"]
    assert not entry["complete"] and not proof["complete"]
    assert proof["known_uncertified"] == 1 and proof["n_certified"] == entry["n_certified"] - 1
    bogus = PFOperator({((0, 0), (2, 0)): 1}, h=2)                  # theta_1^2: no annihilator
    K = solve(charges=OCTIC, mori_rays=OCTIC, known_ops=[bogus], known_certify="proof",
              verbose=False).setup["cz"]
    assert not K["complete"] and len(K["not_certified"]) == 1
    with pytest.raises(ValueError, match="known_certify"):
        solve(charges=OCTIC, mori_rays=OCTIC, known_ops=ops, known_certify="never", verbose=False)


def test_chart_hop_values():
    """chart_hop: None, False and "off" are off, True is "graver"; anything else is an error.
    A class closed on the toric rungs never hops (the octic, on its first rung)."""
    with pytest.raises(ValueError, match="chart_hop"):
        solve(charges=OCTIC, mori_rays=OCTIC, chart_hop="boxes", verbose=False)
    for v in (None, False, "off", True, "graver", "markov"):
        I = solve(charges=OCTIC, mori_rays=OCTIC, chart_hop=v, verbose=False)
        assert I.setup["cz"]["complete"] and I.setup.get("chart_choice") is None


@pytest.mark.slow
def test_fingerprint_moved_back_across_charts():
    """What a hop records as fingerprint_first_chart: FIVE_RAY solved in census charts 1 and 2,
    its basis moved back into chart 0 and offered to a CzBasis there, has chart 0's
    fingerprint."""
    ex = EXAMPLES["FIVE_RAY"]
    I0 = solve(charges=ex["charges"], mori_rays=ex["mori_rays"], verbose=False)
    for b in (1, 2):
        J = solve(charges=ex["charges"], mori_rays=ex["mori_rays"], basis=b, verbose=False)
        B0 = CzBasis(I0, kmax=3, seed=1)
        for g in sorted((g for g in J.setup["cz"]["unreduced_basis"] if g.order <= 3),
                        key=lambda g: (g.order, g.z_degree, len(g))):
            B0.offer(_moved([g], J.setup["charges"], I0.setup["charges"])[0])
        assert B0.fingerprint() == I0.setup["cz"]["fingerprint"]


def test_chart_hop_decision_x30(monkeypatch):
    """X30 from its census chart 0, with the Markov set from the box scan (as without 4ti2): after
    + Markov the three operators found have largest z-degree 6 and total 16 there, 4 and 10 in
    census chart 1 (support rays 180 -> 112), so the search hops before the first lattice power
    -- here into a stand-in for the second solve, which gets that chart, the three operators
    (labelled) and arguments solve() accepts.  4ti2's Markov basis, where it is installed, makes
    other toric rungs, and X30 did not hop on the development machine (r3.10j.1): so it is taken
    out."""
    import inspect
    from types import SimpleNamespace

    import toricpf.driver as drv
    monkeypatch.setattr(pf, "markov_basis_4ti2", lambda *a, **k: None)
    real = drv.solve
    seen = {}

    def second(**kw):
        seen.update(kw)
        ops = [g for g, _ in kw["known_ops"]]
        return SimpleNamespace(setup={"charges": kw["charges"],
                                      "cz": {"unreduced_basis": ops, "seconds": 0.0,
                                             "setup_seconds": 0.0, "ladder_seconds": 0.0}})
    monkeypatch.setattr(drv, "solve", second)
    ex = EXAMPLES["X30"]
    J = real(charges=ex["mum_charges"], mori_rays=ex["mori_rays"], chart_hop="graver", verbose=False)
    ch = J.setup["chart_choice"]
    assert ch["method"] == "hop" and ch["index"] == 1 and ch["considered"] == 2 and ch["moved"] == 3
    assert ch["at_rung"] == "+ markov^2 deg<=2"
    assert ch["degrees_before"] == [6, 16, 180] and ch["degrees_after"] == [4, 10, 112]
    assert [e["rung"] for e in ch["ladder_before"]] == ["Mori degree <= 1", "+ Markov"]
    assert ch["first_charges"] == [list(r) for r in charges_with_origin(ex["mum_charges"])]
    assert ch["fingerprint_first_chart"]            # the three, moved there and back
    assert seen["charges"] == [tuple(r) for r in mum_bases(ex["mum_charges"], ex["mori_rays"])[1][1]]
    assert all(lab.endswith("(before the hop)") for _, lab in seen["known_ops"])
    assert "chart_hop" not in seen and seen["verbose"] is False
    inspect.signature(real).bind(**seen)          # the second solve's arguments are solve()'s
