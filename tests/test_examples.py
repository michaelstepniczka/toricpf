"""The documented answers for every model in toricpf.examples (formerly integration_test.py),
and the reader for the Kreuzer-Skarke lists in data/."""
import pytest

import toricpf.ideal as pf
from toricpf.driver import solve
from toricpf.examples import EXAMPLES, SIMPLICIAL, ks_polytopes, operators, read_polys, simplicial_test
from toricpf.ideal import (GLSMPeriod, PFIdeal, PFOperator, box_monomials, discriminant_meets_origin,
                           four_ti_2_available, mum_bases, mum_setup, support_dimension,
                           support_points)


def solve_example(name, **kw):
    ex = EXAMPLES[name]
    return solve(charges=ex["charges"], mori_rays=ex["mori_rays"],
                 negative=ex.get("negative", (0,)), verbose=False, **kw)


def test_points_match_charges():
    """Every stored polytope is consistent with its charge matrix: each row is a relation
    among the points, the origin first (sum_j Q_j (1, p_j) = 0)."""
    for name, ex in EXAMPLES.items():
        if "points" not in ex:
            continue
        pts = [(1,) + tuple(p) for p in ex["points"]]
        for row in ex["charges"]:
            assert len(row) == len(pts), name
            assert all(sum(q * p[i] for q, p in zip(row, pts)) == 0 for i in range(5)), name


def test_solve_uses_the_multimodular_backend_with_identity_rows_by_default():
    """solve() defaults to the multimodular backend with series-free rows, in one process (so
    that solves can run side by side); method="modular" is the original path."""
    I = solve_example("QUINTIC")
    assert I.method == "multimodular" and I.mm.rows == "identity" and I.mm.workers == 0
    assert I.setup["cz"]["complete"]
    J = solve_example("QUINTIC", workers=2)
    assert J.mm.rows == "identity" and J.mm.workers == 2
    assert solve_example("QUINTIC", method="modular").method == "modular"


@pytest.mark.parametrize("name", ["QUINTIC", "P5_33"])
def test_one_parameter_models_reproduce_their_operator(name):
    I = solve_example(name)
    cz = I.setup["cz"]
    assert cz["complete"] and [g.order for g in cz["basis"]] == [4]
    known = operators(name)
    assert all(I.certify(g).ok for g in known)
    assert I.compare_cz(cz["basis"], known, kmax=4)[4] == (1, 1, 1)


def test_quintic_build():
    I = PFIdeal(GLSMPeriod(EXAMPLES["QUINTIC"]["charges"]))
    I.build(4, 1)
    assert [g.order for g in I] == [4]
    assert I.rank_certificate()["complete"]
    assert I.hilbert_function() == [1, 1, 1, 1, 0]


def test_octic_build():
    I = PFIdeal(GLSMPeriod(EXAMPLES["OCTIC"]["charges"]))
    I.build(3, 1)
    assert sorted(g.order for g in I) == [2, 3]
    assert I.rank_certificate()["complete"]
    assert I.hilbert_function() == [1, 2, 2, 1, 0]
    c = I.cz_generator_counts()
    assert c["order2"] == (1, 1) and c["order3"] == (1, 1)


def test_octic_published_pair():
    """The published pair (CDFKM; HKTY App. A) is ours on the nose: D2 = L1 and D1 = -L2."""
    e = EXAMPLES["OCTIC"]
    L1, L2 = operators("OCTIC")
    D1 = PFOperator.from_string("theta1^2*(theta1 - 2*theta0)"
                                " - 4*z1*(4*theta1+3)*(4*theta1+2)*(4*theta1+1)", 2, index_base=0)
    D2 = PFOperator.from_string("theta0^2 - z0*(2*theta0 - theta1 + 1)*(2*theta0 - theta1)",
                                2, index_base=0)
    assert (D2 - L1).is_zero() and (D1 + L2).is_zero()
    J = PFIdeal.from_charges(e["mum_charges"])
    for g in (L1, L2):
        J.add(g)
    assert not J.certify_all()
    assert J.rank_certificate()["rank_bound"] == 6
    assert J.hilbert_function() == [1, 2, 2, 1, 0]
    S = solve(charges=e["mum_charges"], mori_rays=e["mori_rays"], verbose=False)
    assert S.compare_cz(S.setup["cz"]["basis"], [L1, L2]) == {2: (1, 1, 1), 3: (4, 4, 4)}


def test_p1_four_published_model():
    J = solve_example("P1FOUR", box_max=1)
    assert sorted(g.order for g in J) == [2] * 12
    assert J.rank_certificate()["complete"]
    assert J.hilbert_function() == [1, 4, 4, 1, 0]
    c = J.cz_generator_counts()
    assert c["order2"] == (6, 6) and c["order3"] == (0, 0)
    assert len(J.setup["ladder"]) == 1


def test_hulek_verrill_from_a_scrambled_basis():
    ex = EXAMPLES["HULEK_VERRILL"]
    P = GLSMPeriod(ex["charges"], negative=ex["negative"])
    assert P.coeff((1, 1, 0, 0, 0)) == 4 and P.coeff((2, 1, 1, 0, 0)) == 144
    I = solve(charges=ex["scrambled_charges"], mori_rays=ex["mori_rays"], negative=ex["negative"],
              verbose=False)
    cz = I.setup["cz"]
    assert cz["complete"] and sorted(g.order for g in cz["basis"]) == [2] * 10


def _hv_frobenius():
    """examples/hv_frobenius.py (standard library only), imported by its path."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "examples" / "hv_frobenius.py"
    spec = importlib.util.spec_from_file_location("hv_frobenius", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hulek_verrill_frobenius_solutions():
    """Of the 32 Frobenius solutions of the box operators (Candelas, de la Ossa, Kuusela and
    McGovern, arXiv:2111.02440, (3.12)-(3.14)), the closed form annihilates exactly the span of
    their 12 periods (3.27): modulo eps_i^2, L_{e,P_e} varpi^eps = P_e(eps) z^eps and B_k varpi^eps
    = 0.  The basis solve() finds from a scrambled lattice basis annihilates the same 12."""
    hvf = _hv_frobenius()
    boxes = [hvf.box(k) for k in range(5)]
    crosses = [hvf.cross(e) for e in range(5)]
    per = [x for _, x in hvf.periods()]
    for e, L in enumerate(crosses):
        assert L == hvf.cross_general(hvf.P_e(e))
        for q in hvf.exps(3):
            assert hvf.E_q(boxes[e], q) == {}
            assert hvf.E_q(L, q) == (hvf.peval_A(hvf.P_e(e), hvf.Z0) if not any(q) else {})
    ideal, _, _, _ = hvf.check_algebra(boxes + crosses, 3)
    assert len(ideal) == 20 and len(hvf.nullspace(ideal)) == 12
    assert all(sum(a * b for a, b in zip(x, r)) == 0 for x in per for r in ideal.values())
    ns, _ = hvf.check_direct(boxes + crosses, 1)
    assert len(ns) == 12 and hvf.rank(ns + per) == 12
    ex = EXAMPLES["HULEK_VERRILL"]
    J = solve(charges=ex["scrambled_charges"], mori_rays=ex["mori_rays"], negative=ex["negative"],
              verbose=False)
    ns, _ = hvf.check_direct([hvf.from_terms(g._t) for g in J.setup["cz"]["basis"]], 1)
    assert len(ns) == 12 and hvf.rank(ns + per) == 12


@pytest.fixture(scope="module")
def h5():
    e5 = EXAMPLES["H5"]
    ops5 = operators("H5")
    I5 = PFIdeal.from_charges(e5["charges"], mori_rays=e5["mori_rays"])
    return e5, ops5, I5, I5.reduce_presentation(ops5)


@pytest.mark.slow
def test_h5_reduce_presentation(h5):
    e5, ops5, I5, R5 = h5
    assert sorted(g.z_degree for g in R5) == sorted([1, 1, 1, 1, 3, 2, 2, 2, 4, 3])
    assert I5.compare_cz(ops5, R5, kmax=3) == {2: (10, 10, 10), 3: (44, 44, 44)}
    J5 = PFIdeal.from_charges(e5["charges"], mori_rays=e5["mori_rays"])
    for g in R5:
        J5.add(g)
    assert not J5.certify_all() and J5.holonomic_rank_bound()[0] == 12


def test_h5_chart_kept_and_graver():
    e5 = EXAMPLES["H5"]
    st = pf.mum_setup(e5["charges"], e5["mori_rays"], prefer_input=True, lazy=True)
    assert [list(r) for r in st["charges"]] == e5["charges"]
    assert st["markov_monomials"] is None and st["graver_monomials"] is None
    assert len(pf.graver_monomials(e5["charges"])) == 61


@pytest.mark.slow
def test_h5_solve_by_filtration(h5):
    e5, ops5 = h5[0], h5[1]
    Z12 = frozenset(a for g in ops5 for a, _ in g.support)
    S5 = solve(charges=e5["charges"], mori_rays=e5["mori_rays"], rungs=[Z12], verbose=False)
    cz = S5.setup["cz"]
    assert cz["complete"] and cz["route"] == "filtration" and cz["c3"] == 0
    assert sorted(g.order for g in cz["basis"]) == [2] * 10 and cz["rank_bound"] == 12
    assert all(3 not in r["searched_orders"] for r in S5.setup["ladder"])
    assert S5.cz_minimal() == cz["basis"]


@pytest.mark.slow
def test_thin5_false_operators_fail_deep():
    e6 = EXAMPLES["THIN5"]
    I6 = PFIdeal.from_charges(e6["charges"], mori_rays=e6["mori_rays"])
    F6 = [PFOperator.from_string(s, 5, index_base=0) for s in e6["false_operators"]]
    assert I6.failure_depth(F6[0]) == 82
    assert [I6.failure_depth(g, 60) for g in F6] == [82, 83, 82, 82]


def test_thin5_support_chart():
    e6 = EXAMPLES["THIN5"]
    sc = pf.support_chart(e6["charges"])
    assert sc is not None and sorted(sc[1]) == sorted(e6["support_rays"])
    Id = PFIdeal.from_charges(sc[0])
    assert [len(Id._pv.support_layer(M)) for M in range(4)] == [1, 5, 15, 35]
    assert Id.unisolvent_depth(2) == 2


def test_support_enumerator_is_lazy():
    """The support cone's Fourier-Motzkin projections are computed on the first layer()
    (r3.11.18), not when PFIdeal is built; the layers are the support points either way -- with
    the projections, and with the brute-force filter when a step passes max_ineqs
    (_fm_eliminate(..., limit) is then None, the rest of the step not computed)."""
    from toricpf.ideal import _fm_eliminate, _SupportEnumerator, exponents_of_degree
    Q = EXAMPLES["THIN5"]["charges"]
    assert PFIdeal.from_charges(Q)._pv.enumerator._ok is None
    E, F = _SupportEnumerator(Q), _SupportEnumerator(Q, max_ineqs=3)
    assert E._ok is None and E.ok and not F.ok
    for M in range(9):
        brute = [n for n in exponents_of_degree(len(Q), M) if E.in_support(n)]
        assert E.layer(M) == F.layer(M) == sorted(brute)
    ineqs = E.proj[-1]
    assert _fm_eliminate(ineqs, len(Q) - 1, limit=3) is None
    assert _fm_eliminate(ineqs, len(Q) - 1, limit=10 ** 6) == _fm_eliminate(ineqs, len(Q) - 1)


@pytest.mark.slow
def test_thin5_search_certified_deepens_past_false_operators():
    e6 = EXAMPLES["THIN5"]
    mori6 = frozenset({(0,) * 5} | {tuple(int(i == a) for i in range(5)) for a in range(5)})
    J6 = PFIdeal.from_charges(e6["charges"], mori_rays=e6["mori_rays"])
    J6.seed_gkz(relations=e6["mori_rays"], check_contained=False)
    got = J6.search_certified(2, mori6 | {(0, 1, 2, 1, 0)})
    assert all(J6.certify(g).ok for g in got)
    assert any(nbad for _, _, nbad in J6.last_certified_search)
    assert J6.last_certified_search[-1][2] == 0


@pytest.mark.slow
def test_x30_chart_change_and_saturation():
    ex = EXAMPLES["X30"]
    I = PFIdeal.from_charges(ex["charges"])
    for g in operators("X30"):
        I.add(g)
    I.setup["kappa"] = ex["kappa"]
    assert I.holonomic_rank_bound()[0] == 10
    c = I.cz_generator_counts()
    assert c["order2"] == (6, 6) and c["order3"] == (3, 3) and c["c3"] == 3
    assert I.hilbert_function() != [1, 4, 4, 1, 0]            # the LLL chart is not MUM
    Jm = I.change_chart(ex["mum_charges"])
    assert Jm.hilbert_function() == [1, 4, 4, 2, 1]
    assert len(Jm.saturate()) == 1
    assert Jm.hilbert_function() == [1, 4, 4, 1, 0]
    assert Jm.check_indicial(Jm.setup["kappa"])["complete"]
    assert Jm.rank_certificate()["complete"]


def test_charts_and_geometry():
    fr = EXAMPLES["FIVE_RAY"]
    setup = mum_setup(fr["charges"], fr["mori_rays"])
    assert setup["n_bases"] is None                    # not counted unless asked
    assert mum_setup(fr["charges"], fr["mori_rays"], count=True)["n_bases"] == 3
    # the chart search stops at the first chart, which is the first of the full list
    full = mum_bases(fr["charges"], fr["mori_rays"])
    assert len(full) == 3 and mum_bases(fr["charges"], fr["mori_rays"], limit=1) == full[:1]
    assert setup["charges"] == full[0][1]
    assert all(min(m) >= 0 for m in setup["mori_coords"])
    assert not discriminant_meets_origin(setup["charges"])[0]
    assert discriminant_meets_origin(fr["charges"])[0]
    assert support_dimension(fr["charges"]) < 4
    ex = EXAMPLES["X30"]
    assert not mum_bases(ex["charges"], ex["mori_rays"], parallelepiped=False, descent=False)
    assert mum_setup(ex["charges"], ex["mori_rays"], count=True)["n_bases"] == 2
    assert (mum_setup(ex["charges"], ex["mori_rays"])["charges"]
            == mum_bases(ex["charges"], ex["mori_rays"])[0][1])
    assert all(not support_points(ex["mum_charges"], d) for d in range(1, 15))
    assert box_monomials(4, 1, {(2, 0, 1, 1)}) <= box_monomials(4, 2, {(2, 0, 1, 1)})
    assert set(four_ti_2_available()) == {"markov_exe", "graver_exe"}


# the only MUM chart of the thin h11 = 5 class 55ba90d91e04 (rows: the Mori generators)
THIN_55BA = [(0, 0, 0, 1, 0, 0, 1, 0, 0, -2), (0, 0, 1, 0, 0, 0, 0, 1, 0, -2),
             (-1, 0, 0, 0, -1, 1, 0, 0, 1, 0), (-1, 0, -1, -1, 1, 0, 0, 0, 1, 1),
             (-1, 1, 1, 1, 1, 0, 0, 0, -3, 0)]


def test_min_degree_mum_chart():
    """mum_chart="min_degree" (r3.10i): of the census charts, all MUM charts, the one of
    smallest degree on the period's support.  X30 has two: chart 0 has no support point below
    |n| = 15 (rays of degrees 15, 38, 47, 80), chart 1 one at |n| = 9 (9, 24, 29, 50).
    FIVE_RAY's chart 0 is already the smallest; 55ba90d91e04 has one chart, whose support cone
    has rays of degrees 4, 9, 9, 14, 16."""
    ex = EXAMPLES["X30"]
    bases = mum_bases(ex["charges"], ex["mori_rays"])
    k, degrees = pf.min_degree_mum_chart(bases)
    assert degrees == [sum(sum(r) for r in pf.support_rays(L)) for _, L in bases] == [180, 112]
    assert k == 1
    st = mum_setup(ex["charges"], ex["mori_rays"], chart_method="min_degree")
    assert st["charges"] == bases[1][1] and all(min(m) >= 0 for m in st["mori_coords"])
    assert st["chart_choice"] == {"method": "min_degree", "index": 1, "considered": 2,
                                  "limit": pf.MIN_DEGREE_LIMIT, "ray_degree": 112,
                                  "ray_degree_chart0": 180}
    assert next(d for d in range(1, 40) if support_points(st["charges"], d)) == 9
    assert next(d for d in range(1, 40) if support_points(bases[0][1], d)) == 15
    with pytest.raises(ValueError):
        mum_setup(ex["charges"], ex["mori_rays"], chart_method="min_degree", basis=1)
    fr = EXAMPLES["FIVE_RAY"]
    assert mum_setup(fr["charges"], fr["mori_rays"], chart_method="min_degree")["chart_choice"]["index"] == 0
    assert [sum(r) for r in pf.support_rays(THIN_55BA)] == [4, 9, 9, 14, 16]
    assert [len(support_points(THIN_55BA, d)) for d in range(13)] == [1, 0, 0, 0, 1, 0, 0, 0, 1, 2, 0, 0, 1]


def test_min_degree_chart_in_solve():
    """solve(mum_chart="min_degree") on a class with one MUM chart: that chart, recorded."""
    ex = EXAMPLES["HULEK_VERRILL"]
    I = solve(charges=ex["scrambled_charges"], mori_rays=ex["mori_rays"], negative=ex["negative"],
              mum_chart="min_degree", verbose=False)
    ch = I.setup["chart_choice"]
    assert ch["method"] == "min_degree" and ch["index"] == 0 and ch["considered"] == 1
    assert I.setup["cz"]["complete"] and sorted(g.order for g in I.setup["cz"]["basis"]) == [2] * 10


def test_default_mum_chart():
    """solve(mum_chart=None), the release's default: min_degree's chart for a polytope or a
    CalabiYau with basis 0, at every h11 since release patch 4 (B5); census chart 0 for
    charges= (the caller's coordinates) and with basis=; the chart taken is in params."""
    from toricpf.driver import MIN_DEGREE_FROM_H11, default_mum_chart
    assert MIN_DEGREE_FROM_H11 == 1
    assert [default_mum_chart(h, from_polytope=True) for h in (1, 2, 5, 6, 7, 14)] == \
        ["min_degree"] * 6
    assert [default_mum_chart(h, from_polytope=False) for h in (1, 5, 6)] == ["census"] * 3
    assert default_mum_chart(5, from_polytope=True, basis=2) == "census"
    ex = EXAMPLES["OCTIC"]
    I = solve(charges=ex["charges"], mori_rays=ex["mori_rays"], verbose=False)
    assert I.setup["cz"]["params"]["mum_chart"] == "census" and I.setup["chart_choice"] is None
    with pytest.raises(ValueError, match="mum_chart must be"):
        solve(charges=ex["charges"], mori_rays=ex["mori_rays"], mum_chart="chart0", verbose=False)


def test_rank_certificate_keyword():
    """solve(rank_certificate=...), the second proof's new name (the release): recorded in
    params; the old solve(confirm=True/False) still works, with a DeprecationWarning, and a
    string confirm= now reaches the backend (MMConfig(confirm=...))."""
    ex = EXAMPLES["OCTIC"]
    kw = dict(charges=ex["charges"], mori_rays=ex["mori_rays"], verbose=False)
    I = solve(rank_certificate=False, **kw)
    assert I.setup["cz"]["params"]["rank_certificate"] is False and I.setup["cz"]["complete"]
    with pytest.warns(DeprecationWarning, match="rank_certificate"):
        J = solve(confirm=False, **kw)
    assert J.setup["cz"]["params"]["rank_certificate"] is False
    assert J.setup["cz"]["fingerprint"] == I.setup["cz"]["fingerprint"]
    K = solve(confirm="canonical", **kw)
    assert K.mm.confirm == "canonical" and K.setup["cz"]["params"]["rank_certificate"] is True


@pytest.mark.slow
def test_simplicial_p2_x_f2_graver_closes():
    assert "P2 x F2" in SIMPLICIAL
    K = simplicial_test("P2 x F2")
    assert K.hilbert_function() == [1, 3, 3, 1, 0] and K.rank_certificate()["complete"]


def test_read_polys_formats(tmp_path):
    f = tmp_path / "polys1.txt"
    f.write_text("# h11=1 h21=101 vertices=5 points=6 favorable=True index=1\n"
                 "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n-1 -1 -1 -1\n"
                 "# h11=1 h21=21 vertices=5 points=6 favorable=False index=2\n"
                 "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n-1 -1 -1 -1\n\n"
                 "[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-1, -1, -1, -1]]\n")
    polys = list(read_polys(f))
    assert len(polys) == 3 and polys[0]["vertices"] == [list(v) for v in EXAMPLES["QUINTIC"]["vertices"]]
    assert polys[0]["h21"] == 101 and polys[0]["favorable"] is True and polys[0]["n_points"] == 6
    assert [p.get("favorable", True) for p in ks_polytopes(1, data_dir=tmp_path)] == [True, True]
    assert len(ks_polytopes(1, data_dir=tmp_path, favorable_only=False)) == 3
    with pytest.raises(FileNotFoundError):
        ks_polytopes(7, data_dir=tmp_path)


@pytest.mark.cytools
def test_cytools_from_points():
    pytest.importorskip("cytools")
    for name in ("QUINTIC", "OCTIC"):
        I = solve(points=EXAMPLES[name]["vertices"], verbose=False)
        assert I.setup["cz"]["complete"] and len(I.setup["charges"]) == len(EXAMPLES[name]["charges"])


# Slow because its Mori rung does not close: with 4ti2 the next rung is a Markov basis,
# without it the larger Graver set, so the running time depends on an optional program.
@pytest.mark.slow
@pytest.mark.cytools
def test_cytools_five_ray_from_points():
    pytest.importorskip("cytools")
    I = solve(points=EXAMPLES["FIVE_RAY"]["vertices"], verbose=False)
    assert I.setup["cz"]["complete"] and len(I.setup["charges"]) == 4
