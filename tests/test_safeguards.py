"""Safeguards on the proofs (r3.11.76-77):
- a failed consistency check (more C(z)-independent annihilators in an order than Theorem 'cz'
  allows, or a holonomic rank bound below 2h+2) stops the solve, so no proof is claimed past it;
- a checkpoint states no route while a known operator in the basis lacks its certificate;
- a coefficient is never truncated;
- Fourier-Motzkin is the default certificate geometry, so no proof rests on Normaliz.

That an error record never becomes proven from its checkpoint is tested in
test_scripts.test_partial_records, and the merge's refusals in test_scripts.test_merge_ledgers_*."""
from fractions import Fraction

import pytest

from toricpf.driver import _dims_tripwire, _rank_tripwire, solve
from toricpf.examples import EXAMPLES
from toricpf.ideal import Certificate, PFIdeal, PFOperator, _fz, certify_annihilation

OCTIC = EXAMPLES["OCTIC"]
TQ = [[-2] + [1 if j // 2 == a else 0 for j in range(8)] for a in range(4)]


def _octic(**kw):
    return solve(charges=OCTIC["mum_charges"], mori_rays=OCTIC["mori_rays"], verbose=False, **kw)


def test_the_rank_tripwire():
    assert _rank_tripwire(None, 2, "x") is None
    assert _rank_tripwire(6, 2, "x") == 6 and _rank_tripwire(9, 2, "x") == 9
    with pytest.raises(RuntimeError, match=r"holonomic rank bound 4 < 2h\+2 = 6 on the basis"):
        _rank_tripwire(4, 2, "the basis")


def test_the_dimension_tripwire():
    class B:
        def __init__(self, d, t):
            self.d, self.t = d, t

        def dim(self, k):
            return self.d[k]

        def target(self, k):
            return self.t[k]

    _dims_tripwire(B({2: 1, 3: 4}, {2: 1, 3: 4}), (2, 3), "x")
    _dims_tripwire(B({2: 0, 3: 2}, {2: 1, 3: 4}), (2, 3), "x")
    with pytest.raises(RuntimeError, match=r"2 C\(z\)-independent annihilators of order <= 2 "
                                           r"where Theorem 'cz' allows 1 \(x\)"):
        _dims_tripwire(B({2: 2, 3: 4}, {2: 1, 3: 4}), (2, 3), "x")


def test_a_false_operator_past_a_faulty_certificate_stops_the_solve(monkeypatch):
    """With every certificate passing (a simulated fault), a false order-2 known operator on the
    octic used to be proven -- S_2 2 of 1, rank bound 4 < 6, a warning only.  Now the solve
    stops, and nothing is claimed."""
    import toricpf.multimodular as mm
    F = PFOperator({((0, 0), (1, 1)): 1}, h=2)              # theta_0 theta_1: no annihilator
    assert not certify_annihilation(F, OCTIC["mum_charges"]).ok
    mm.install()                         # solve() installs the backend's certify on first use
    monkeypatch.setattr(PFIdeal, "certify",
                        lambda self, op, stop_on_failure=False: Certificate(True, []))
    with pytest.raises(RuntimeError, match="no proof is claimed"):
        _octic(known_ops=[F])


def test_tripwires_wait_for_the_known_operators_certificates(monkeypatch):
    """With known_certify="proof" a known operator is certified only once a proof is claimed, and
    a false one is caught there: no proof, the operator under not_certified (as designed in
    r3.11.18; test_chart_hop.test_known_certify_proof).  So a trip while such operators await
    their certificates is kept, not raised; it is raised after the ladder if their
    certificates all pass, as they do here through the simulated fault."""
    import toricpf.multimodular as mm
    bogus = PFOperator({((0, 0), (2, 0)): 1}, h=2)          # theta_1^2: no annihilator
    cz = _octic(known_ops=[bogus], known_certify="proof").setup["cz"]
    assert not cz["complete"] and len(cz["not_certified"]) == 1
    mm.install()
    monkeypatch.setattr(PFIdeal, "certify",
                        lambda self, op, stop_on_failure=False: Certificate(True, []))
    with pytest.raises(RuntimeError, match="awaited their certificates, which then all passed"):
        _octic(known_ops=[bogus], known_certify="proof")


def test_a_rank_bound_below_2h_plus_2_stops_the_solve(monkeypatch):
    """A proven upper bound below 2h+2 cannot occur for annihilators of the period; the rank
    route took it as a proof, and the filtration route only warned."""
    monkeypatch.setattr(PFIdeal, "holonomic_rank_bound", lambda self, *a, **kw: (4, []))
    with pytest.raises(RuntimeError, match=r"holonomic rank bound 4 < 2h\+2 = 6"):
        _octic()


def test_the_octic_still_proves_with_the_tripwires():
    cz = _octic().setup["cz"]
    assert cz["complete"] and cz["route"] == "filtration" and cz["rank_bound"] == 6
    assert cz["confirm_mismatch"] is None


def test_no_route_in_a_checkpoint_while_known_operators_lack_certificates():
    """known_certify="proof" certifies the known operators only after the ladder.  A
    checkpoint before that stated the route, so a timeout there would have made the class
    proven with operators nobody had certified.  Now the route waits for the
    certificates, and one more state follows them."""
    I0 = solve(charges=TQ, mori_rays=TQ, verbose=False)
    cz0 = I0.setup["cz"]
    g = next(op for op, where in zip(cz0["unreduced_basis"], cz0["found_on"])
             if op.order == 2 and where != "GKZ seed")
    states = []
    I = solve(charges=[list(r) for r in I0.setup["charges"]], mori_rays=TQ, verbose=False,
              known_ops=[g], known_certify="proof", checkpoint=states.append)
    cz = I.setup["cz"]
    assert cz["complete"] and states
    assert any(s["uncertified_in_basis"] for s in states)
    assert all(s["route"] is None for s in states if s["uncertified_in_basis"])
    assert states[-1]["route"] == cz["route"] and states[-1]["uncertified_in_basis"] == 0
    assert states[-1]["rung"] == "the known operators' certificates"


def test_coefficients_are_never_truncated():
    assert _fz(Fraction(6, 2)) == 3 and _fz(2.0) == 2 and _fz("-5") == -5 and _fz(7) == 7
    assert _fz(True) == 1
    for bad in (Fraction(7, 2), 2.5, "2.5"):
        with pytest.raises(ValueError):
            _fz(bad)
    with pytest.raises(ValueError, match="non-integer coefficient"):
        PFOperator({((0,), (1,)): Fraction(7, 2)}, h=1)
    assert PFOperator({((0,), (1,)): Fraction(8, 2)}, h=1) == PFOperator({((0,), (1,)): 4}, h=1)
    np = pytest.importorskip("numpy")
    assert _fz(np.int64(-3)) == -3 and _fz(np.float64(5.0)) == 5
    with pytest.raises(ValueError):
        _fz(np.float64(0.5))


def test_fm_is_the_default_geometry():
    """r3.11.77: Fourier-Motzkin is the default coset geometry -- the module's GEOMETRY and
    generate_pf.py's default and flag -- so that no proof rests on Normaliz.  Read from
    the sources, since the tests change GEOMETRY as they go."""
    import inspect
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import generate_pf as gp
    import toricpf.multimodular as mm
    assert '\nGEOMETRY = "fm"\n' in inspect.getsource(mm)
    assert 'geometry="fm"' in inspect.getsource(gp.run)
    assert '"--geometry", choices=("auto", "fm", "normaliz", "both"), default="fm"' in inspect.getsource(gp.main)


# ---- 1.0.0rc1, Reviewer C: condition (a), favorability on cy=, and two inputs recorded

L1, L2 = (-2, 1, 1, 0, 0, 0, 0), (-4, 0, 0, 1, 1, 1, 1)              # P^1 x P^3 [2, 4]
LEAKY = [tuple(a + b for a, b in zip(L1, L2)), L2]                    # rows l_1 + l_2, l_2


def test_condition_a_is_tested_not_the_dimension():
    """B4: in the rows l_1 + l_2, l_2 the support cone meets the orthant in dimension 2 = h but
    leaves it (n = (1, -1) is l_1), so the orthant sum drops c(1, 0) = 2 of the period.  The
    class API refused only a support of dimension < h; it now tests condition (a)."""
    from toricpf.ideal import _orthant_escape, star_condition, support_dimension, support_in_orthant
    assert support_dimension(LEAKY) == 2 and not support_in_orthant(LEAKY)
    assert _orthant_escape(LEAKY) == (1, None, (1, -1))
    with pytest.raises(ValueError, match=r"condition \(a\) fails in this chart"):
        PFIdeal.from_charges(LEAKY)
    assert support_in_orthant([L1, L2]) and star_condition([L1, L2])
    assert PFIdeal.from_charges([L1, L2]).h == 2


OCT1, OCT2 = (-4, 0, 0, 1, 1, 1, 1), (0, 1, 1, 0, 0, 0, -2)          # P(1,1,2,2,2)[8]


def test_star_condition():
    """Condition (*) of Theorem 'the interior identity in a nef chart', from the charges alone.
    It holds in the MUM charts of the examples (nef charts) and implies condition (a).  In the
    octic's chart 2 l_1 + l_2, l_1 the support is the whole orthant, so (a) holds, but the
    point n = (1, -1) has x_j(n) < 0 in the exceptional column only: (*) fails, as it may in a
    chart that is not nef."""
    from toricpf.ideal import _orthant_escape, star_condition, support_in_orthant
    n = 0
    for name, ex in EXAMPLES.items():
        Q, neg = ex.get("mum_charges"), tuple(ex.get("negative") or (0,))
        if Q and neg == (0,):
            assert support_in_orthant(Q) and star_condition(Q), name
            n += 1
    assert n >= 2
    assert support_in_orthant([OCT1, OCT2]) and star_condition([OCT1, OCT2])
    dense = [tuple(2 * a + b for a, b in zip(OCT1, OCT2)), OCT1]
    assert support_in_orthant(dense) and not star_condition(dense)
    i, j, pt = _orthant_escape(dense, spare=True)
    x = [sum(pt[a] * dense[a][k] for a in range(2)) for k in range(7)]
    assert pt[i] < 0 and j == 6 and [k for k in range(1, 7) if x[k] < 0] == [6]
    assert not star_condition(LEAKY) and _orthant_escape(LEAKY, spare=True)[1] is None
    assert star_condition([(-5, 1, 1, 1, 1, 1)])


def test_kappa_is_concise():
    """The input of Lemma 'the indicial ideal': kappa concise, dim Ann(kappa)_2 = C(h, 2)."""
    from toricpf.ideal import c3_from_kappa, kappa_is_concise
    octic = {(0, 0, 0): 8, (0, 0, 1): 4}                    # 4 xi_1^2 (2 xi_1 + 3 xi_2)
    assert kappa_is_concise(octic, 2) and c3_from_kappa(octic, 2)["dim Ann2"] == 1
    assert kappa_is_concise({(0, 0, 0): 5}, 1)
    assert not kappa_is_concise({(0, 0, 0): 1}, 2)          # xi_1^3 needs one variable only
    assert not kappa_is_concise({}, 1)


def test_solve_records_star_and_kappa():
    cz = _octic(kappa={(0, 0, 0): 8, (0, 0, 1): 4}).setup["cz"]
    assert cz["star"] is True and cz["kappa_concise"] is True
    assert _octic().setup["cz"]["kappa_concise"] is None


class _Poly:
    def __init__(self, favorable):
        self.favorable = favorable

    def is_favorable(self, lattice):
        assert lattice == "N"
        return self.favorable


class _CY:
    def __init__(self, favorable):
        self.p = _Poly(favorable)

    def polytope(self):
        return self.p


def test_cy_inputs_are_checked_for_favorability():
    """B5: solve(cy=) and from_cytools check favorability, as solve(points=) did."""
    from toricpf.ideal import from_cytools, require_favorable
    with pytest.raises(ValueError, match="non-favorable polytope"):
        solve(cy=_CY(False), verbose=False)
    with pytest.raises(ValueError, match="non-favorable polytope"):
        from_cytools(_CY(False))
    require_favorable(_CY(True))
    with pytest.warns(RuntimeWarning, match="favorability not checked"):
        require_favorable(object())


def test_an_unknown_keyword_is_named_as_such():
    """D6.1: with the multimodular backend as solve()'s default, the TypeError no longer says
    that backend options need method='multimodular'."""
    with pytest.raises(TypeError, match=r"\['max_unknown'\]: not keywords of solve\(\)"):
        solve(charges=[[-5, 1, 1, 1, 1, 1]], mori_rays=[[-5, 1, 1, 1, 1, 1]], verbose=False,
              max_unknown=5)


def test_require_favorable_with_cytools():
    """B5 on a real CalabiYau (where CYTools is installed): its polytope is read and checked, with
    no warning that favorability went unchecked."""
    import warnings
    cytools = pytest.importorskip("cytools")
    from toricpf.ideal import require_favorable
    t = cytools.Polytope(EXAMPLES["QUINTIC"]["points"]).triangulate()
    cy = t.cy() if hasattr(t, "cy") else t.get_cy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        require_favorable(cy)
