"""toricpf.analysis: the change of basis, the Yukawa couplings, the discriminant locus and the
Riemann symbol, against published results (quintic, P^5[3,3], X_8(1,1,2,2,2), Apery's operator)
and against each other (the operator route and the series route, a chart and its image)."""
from fractions import Fraction

import pytest

import toricpf
from toricpf import analysis as A
from toricpf.examples import EXAMPLES, operators
from toricpf.ideal import chart_change_matrix, kappa_change_chart

QUINTIC_OP = "theta^4 - 5*z*(5*theta + 1)*(5*theta + 2)*(5*theta + 3)*(5*theta + 4)"
OCTIC = EXAMPLES["OCTIC"]
# HKTY's basis (J1 = H, J2 = L): J1^3 = 8, J1^2 J2 = 4, the rest 0
OCTIC_KAPPA = {(0, 0, 0): 8, (0, 0, 1): 4, (0, 1, 1): 0, (1, 1, 1): 0}
# Delta = (1 - 256 x)^2 - 2^18 x^2 y (HKTY, CDFKM)
OCTIC_DELTA = {(0, 0): 1, (1, 0): -512, (2, 0): 65536, (2, 1): -262144}


@pytest.fixture(scope="module")
def octic():
    return toricpf.solve(charges=OCTIC["charges"], mori_rays=OCTIC["mori_rays"], verbose=False,
                         kappa=OCTIC_KAPPA)


# ------------------------------------------------------------------ one parameter

def test_quintic_series_and_symbol():
    s = A.yukawa_series(charges=[[-5, 1, 1, 1, 1, 1]], kappa={(0, 0, 0): 5}, degree=5)
    assert s[(0, 0, 0)] == {(n,): Fraction(5 * 3125 ** n) for n in range(6)}
    R = A.riemann_symbol(QUINTIC_OP)
    ex = [P["exponents"] for P in R.points]
    assert ex == [[0, 0, 0, 0], [0, 1, 1, 2], [Fraction(k, 5) for k in (1, 2, 3, 4)]]
    assert R.points[1]["point"] == Fraction(1, 3125)
    assert [P["type"] for P in R.points][:2] == ["MUM", "conifold"]
    assert "1/3125" in str(R) and "4/5" in str(R)


def test_quintic_yukawa_both_routes():
    Y = A.yukawa_from_operator(QUINTIC_OP, 5)
    assert Y.checks["ode"] is True
    assert Y[0, 0, 0] == A.RationalFunction({(0,): 5}, {(0,): 1, (1,): -3125})
    I = toricpf.solve(charges=[[-5, 1, 1, 1, 1, 1]], mori_rays=[(-5, 1, 1, 1, 1, 1)], verbose=False)
    Y1 = A.yukawa_couplings(I, kappa=5)                      # the operator route
    Y2 = A.yukawa_couplings(I, kappa={(0, 0, 0): 5}, operator=False)
    assert Y1[0, 0, 0] == Y2[0, 0, 0] == Y[0, 0, 0]
    assert A.yukawa_couplings(I)[0, 0, 0](0) == 1           # kappa unknown: K(0) = 1


def test_complete_intersection_p5_33():
    ex = EXAMPLES["P5_33"]
    D = A.discriminant_locus(charges=ex["charges"], negative=(0, 1))
    assert D.polynomials == [{(0,): 1, (1,): -729}]
    Y = A.yukawa_couplings(charges=ex["charges"], negative=(0, 1), kappa={(0, 0, 0): 9})
    assert Y[0, 0, 0] == A.RationalFunction({(0,): 9}, {(0,): 1, (1,): -729})
    R = A.riemann_symbol(operators("P5_33")[0])
    assert R.points[-1]["exponents"] == [Fraction(1, 3), Fraction(1, 3), Fraction(2, 3), Fraction(2, 3)]


def test_irrational_singular_points():
    """Apery's operator for zeta(3): exponents 0, 1/2, 1 at the roots of z^2 - 34 z + 1."""
    R = A.riemann_symbol("theta^3 - z*(2*theta+1)*(17*theta^2+17*theta+5) + z^2*(theta+1)^3")
    mid = R.points[1]
    assert mid["point"] is None and mid["factor"] == [1, -34, 1]
    assert mid["exponents"] == [0, Fraction(1, 2), 1]
    assert R.points[-1]["exponents"] == [1, 1, 1]


def test_reducible_factor_is_split():
    R = A.riemann_symbol("(1-3*z+2*z^2)*theta^4 + z*theta^3 - z*theta")
    assert sorted(P["point"] for P in R.points[1:-1]) == [Fraction(1, 2), 1]


def test_parse_one_parameter_spellings():
    L = A.parse_one_parameter(QUINTIC_OP)
    assert L == A.parse_one_parameter(QUINTIC_OP.replace("theta", "θ"))
    assert L == A.parse_one_parameter(QUINTIC_OP.replace("theta", "theta0").replace("z", "z0"))
    assert L == operators("QUINTIC")[0]


# ------------------------------------------------------------------ two parameters: X_8(1,1,2,2,2)

def test_octic_discriminant():
    D = A.discriminant_locus(charges=OCTIC["charges"])
    assert D.polynomials == [OCTIC_DELTA, {(0, 0): 1, (0, 1): -4}]
    assert [c["kind"] for c in D.components] == ["principal", "face"]
    assert D.components[1]["face"] == (1, 2, 6)


def test_octic_yukawa(octic):
    Y = A.yukawa_couplings(octic)
    RF = A.RationalFunction
    D1 = {(0, 0): 1, (0, 1): -4}
    assert Y[0, 0, 0] == RF({(0, 0): 8}, OCTIC_DELTA)
    assert Y[0, 0, 1] == RF({(0, 0): 4, (1, 0): -1024}, OCTIC_DELTA)
    # the rest from the order-2 operator's symbol (1 - 4y) K_xyy + 4y K_xxy - y K_xxx = 0, ...
    assert Y[0, 1, 1] == RF({(1, 1): 4096, (0, 1): -8}, A._pmul(OCTIC_DELTA, D1))
    assert Y.exponents[(1, 1, 1)] == (1, 2)                  # a double pole along 1 - 4y
    assert Y.checks["symbols"] is True and Y.checks["pde"] is True
    assert Y.verified_to >= 9
    assert all(Y[k](0, 0) == OCTIC_KAPPA[k] for k in OCTIC_KAPPA)


def test_transversality_octic_and_x30():
    assert A.transversality_defect(charges=OCTIC["charges"], kappa=OCTIC_KAPPA, degree=6) == {}
    ex = EXAMPLES["X30"]
    kap = kappa_change_chart(ex["kappa"], chart_change_matrix(ex["charges"], ex["mum_charges"]))
    assert A.transversality_defect(charges=ex["mum_charges"], kappa=kap, degree=3) == {}
    wrong = dict(kap)
    wrong[(0, 0, 0)] += 1
    assert A.transversality_defect(charges=ex["mum_charges"], kappa=wrong, degree=3) != {}


# ------------------------------------------------------------------ change of basis

def test_change_basis_matches_the_stored_chart(octic):
    B = A.change_basis(octic, OCTIC["mum_charges"])
    assert B.N == [[0, 1], [1, 0]]
    assert sorted(map(str, B.operators)) == sorted(str(g.normalized()) for g in operators("OCTIC"))
    assert B.kappa == {(0, 0, 0): 0, (0, 0, 1): 0, (0, 1, 1): 4, (1, 1, 1): 8}
    Y = A.yukawa_couplings(octic)
    K = B.transform_yukawa(Y)
    Y2 = A.yukawa_couplings(charges=OCTIC["mum_charges"], kappa=B.kappa)
    assert all(Y2[k] == K[k] for k in K)


def test_change_basis_to_a_non_mum_chart(octic):
    Q = OCTIC["charges"]
    T = [[a + b for a, b in zip(Q[0], Q[1])], Q[1]]
    B = A.change_basis(octic, T)
    assert B.N == [[1, -1], [0, 1]] and B.theta_map == [[1, 0], [1, 1]]
    back = [g.change_chart(_inverse(B.N)).strip_content() for g in B.operators]
    assert all(octic.certify(g).ok for g in back)            # the round trip still annihilates
    with pytest.raises(ValueError):                          # no period lives in this chart's orthant
        B.ideal()
    K = B.transform_yukawa(A.yukawa_couplings(octic))
    # K is a tensor: back at a point, the transformed values are N-contractions of the old ones
    Y = A.yukawa_couplings(octic)
    z_new = (Fraction(1, 7), Fraction(1, 11))
    z_old = (z_new[0] / z_new[1], z_new[1])                  # z_old,a = prod_b z_new,b^N_ab
    old = {k: Y[k](*z_old) for k in OCTIC_KAPPA}
    for b in K:
        val = sum(B.N[a1][b[0]] * B.N[a2][b[1]] * B.N[a3][b[2]] * old[tuple(sorted((a1, a2, a3)))]
                  for a1 in range(2) for a2 in range(2) for a3 in range(2))
        assert K[b](*z_new) == val


class _FakeCY:
    """What change_basis reads from a CYTools CalabiYau: the GLSM charge matrix (identity on the
    divisor basis columns) and the intersection numbers in that basis."""

    def __init__(self, Q, basis, kappa):
        self.Q, self.basis, self.kappa = Q, basis, kappa

    def glsm_charge_matrix(self, include_origin=True):
        assert include_origin
        return self.Q

    def divisor_basis(self):
        return self.basis

    def intersection_numbers(self, in_basis=True):
        assert in_basis
        return self.kappa


def test_change_basis_to_cytools(octic):
    # divisor basis D_1, D_6: Q_cy = M^-1 Q with M the columns (1, 6) of Q; D_1 = J2, D_6 = J1 - 2 J2
    cy = _FakeCY([[-8, 1, 1, 2, 2, 2, 0], [-4, 0, 0, 1, 1, 1, 1]], [1, 6],
                 {(0, 0, 0): 0, (0, 0, 1): 0, (0, 1, 1): 4, (1, 1, 1): -16})
    B = A.change_basis(octic, cy)
    assert B.N == [[0, 1], [1, -2]]
    assert B.kappa_agrees() is True
    for g in B.operators:                                    # still annihilate in that chart's terms:
        assert octic.certify(g.change_chart(_inverse(B.N)).strip_content()).ok
    perm = [0, 2, 1, 3, 4, 5, 6]                             # the same points listed in another order
    cy2 = _FakeCY([[r[c] for c in perm] for r in cy.Q], [2, 6], cy.kappa)
    assert A.change_basis(octic, cy2, columns=perm).N == B.N


def _inverse(N):
    from toricpf.linalg import inv_q
    return [[int(x) for x in r] for r in inv_q(N)]


def test_change_basis_errors(octic):
    with pytest.raises(ValueError):
        A.change_basis(octic, [[-8, 0, 0, 2, 2, 2, 2], [0, 1, 1, 0, 0, 0, -2]])   # index 2
    with pytest.raises(ValueError):
        A.change_basis(operators("OCTIC"), OCTIC["charges"])                      # no source
    B = A.change_basis(operators("OCTIC"), OCTIC["charges"], source=OCTIC["mum_charges"])
    assert sorted(map(str, B.operators)) == sorted(str(g) for g in octic.setup["cz"]["basis"])


def test_rational_function_helpers():
    f = A.RationalFunction({(0, 0): 1, (1, 1): 2}, {(0, 0): 1, (1, 0): -3})
    assert f(1, 2) == Fraction(5, -2)
    s = f.series(3)
    assert s[(1, 0)] == 3 and s[(1, 1)] == 2 and s[(2, 1)] == 6
    assert A._pdiv_exact(A._pmul({(1, 0): 2, (0, 1): 1}, {(0, 0): 1, (1, 1): -1}),
                         {(0, 0): 1, (1, 1): -1}) == {(1, 0): 2, (0, 1): 1}
    assert A._pdiv_exact({(1, 0): 1, (0, 0): 1}, {(0, 1): 1}) is None


def test_three_parameters_p1_p1_p2():
    """X in P1 x P1 x P2 (bidegree (2,2,3)): kappa from the ambient (J1 J2 J3 = 3, J1 J3^2 = J2 J3^2
    = 2), the principal discriminant of degree 6 (no face carries a relation), Yukawa couplings
    with simple poles along it, symmetric under the swap of the two P^1's, and the symbols of the
    three order-2 operators annihilating the cubic."""
    from toricpf.examples import SIMPLICIAL, product
    Q, _ = product(*SIMPLICIAL["P1 x P1 x P2"])
    kap = {(0, 1, 2): 3, (0, 2, 2): 2, (1, 2, 2): 2}
    I = toricpf.solve(charges=Q, mori_rays=Q, verbose=False, kappa=kap)
    D = A.discriminant_locus(I)
    assert [c["kind"] for c in D.components] == ["principal"] and D.components[0]["degree"] == 6
    Y = A.yukawa_couplings(I, components=D.polynomials)
    assert Y.checks == {"symbols": True, "pde": True} and Y.verified_to >= 12
    assert all(e == (1,) for e in Y.exponents.values())
    swap = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    K = Y.couplings
    assert K[(0, 0, 0)].substitute_monomials(swap) == K[(1, 1, 1)]
    assert K[(0, 2, 2)].substitute_monomials(swap) == K[(1, 2, 2)]
    assert {k: K[k](0, 0, 0) for k in K} == {k: kap.get(k, 0) for k in K}


def test_gv_invariants_against_the_literature(octic):
    """Genus-0 Gopakumar-Vafa invariants from the mirror map and the flat Yukawa couplings: the
    quintic (CDGP), P^5[3,3] (Libgober-Teitelbaum) and the octic (CDFKM, HKTY table)."""
    assert A.gv_invariants(charges=[[-5, 1, 1, 1, 1, 1]], kappa={(0, 0, 0): 5}, degree=4) == {
        (1,): 2875, (2,): 609250, (3,): 317206375, (4,): 242467530000}
    assert A.gv_invariants(charges=[[-5, 1, 1, 1, 1, 1]], kappa=5, degree=2) == {(1,): 2875, (2,): 609250}
    with pytest.raises(ValueError):                          # a number is kappa only for h = 1
        A.yukawa_series(charges=OCTIC["charges"], kappa=8)
    ex = EXAMPLES["P5_33"]
    assert A.gv_invariants(charges=ex["charges"], negative=(0, 1), kappa={(0, 0, 0): 9}, degree=3) == {
        (1,): 1053, (2,): 52812, (3,): 6424326}
    n = A.gv_invariants(octic, degree=4)                     # kappa from the solve
    assert n == {(0, 1): 4, (1, 0): 640, (1, 1): 640, (2, 0): 10032, (2, 1): 72224, (2, 2): 10032,
                 (3, 0): 288384, (3, 1): 7539200, (4, 0): 10979984}
    rep = A.report(octic)
    assert "1 - 4*z1" in rep and "n[1, 0] = 640" in rep


def test_gv_from_an_operator_alone():
    """The operator lists' route: the Frobenius solutions of the operator for the mirror map and
    its own Yukawa coupling -- the same numbers as the GLSM route, and X(2,2,2,2) in P^7."""
    assert A.gv_from_operator(QUINTIC_OP, 5, degree=4) == A.gv_invariants(
        charges=[[-5, 1, 1, 1, 1, 1]], kappa={(0, 0, 0): 5}, degree=4)
    assert A.gv_from_operator(QUINTIC_OP, degree=2) == {(1,): 575, (2,): 121850}   # n_d / kappa
    assert A.gv_from_operator("theta^4 - 16*z*(2*theta + 1)^4", 16, degree=3) == {
        (1,): 512, (2,): 9728, (3,): 416256}
    with pytest.raises(ValueError):                          # not a MUM point at z = 0
        A.gv_from_operator("(theta^2 - 1)*theta^2 - z*(theta + 1)^4")


def test_the_pde_check_sees_what_the_symbols_do_not(octic):
    """A common factor (1 + x) K satisfies every symbol identity; the first-order system the
    ideal implies (sum_cyc theta K = 2 <Pi, theta^4 Pi>) rejects it, and a changed entry too."""
    import copy
    ops = octic.setup["cz"]["basis"]
    Y = A.yukawa_couplings(octic)
    scaled = copy.deepcopy(Y)
    for k in scaled.numerators:
        scaled.numerators[k] = A._pmul(scaled.numerators[k], {(0, 0): 1, (1, 0): 1})
    assert A._symbol_check(scaled, ops) is True and A._pde_check(scaled, ops) is False
    bent = copy.deepcopy(Y)
    bent.numerators[(1, 1, 1)] = A._padd(bent.numerators[(1, 1, 1)], {(1, 1): 1})
    assert A._pde_check(bent, ops) is False


def test_four_and_five_parameters():
    """(P^1)^4[2,2,2,2] and Hulek-Verrill (P^1)^5[(1,..,1),(1,..,1)] (a complete intersection
    solved from a scrambled basis): kappa_abc = 2 for distinct a, b, c, the period map
    transversal, and integral GV invariants with the fibre counts n_{e_a} = 3! 2^3 = 48 (three
    equations of tridegree (2,2,2) on (P^1)^3) and 4! = 24 (four multilinear equations on
    (P^1)^4); change_basis(I, "input") returns to the scrambled basis and back."""
    import itertools
    from toricpf.linalg import inv_q
    ex = EXAMPLES["P1FOUR"]
    kap4 = {t: 2 for t in itertools.combinations(range(4), 3)}
    n = A.gv_invariants(charges=ex["charges"], kappa=kap4, degree=3)
    assert n[(1, 0, 0, 0)] == n[(0, 0, 0, 1)] == 48 and n[(1, 1, 0, 0)] == 160 and n[(1, 1, 1, 0)] == 2432
    assert all(isinstance(v, int) for v in n.values())
    hv = EXAMPLES["HULEK_VERRILL"]
    I = toricpf.solve(charges=hv["scrambled_charges"], mori_rays=hv["mori_rays"],
                      negative=hv["negative"], verbose=False)
    kap5 = {t: 2 for t in itertools.combinations(range(5), 3)}
    assert A.transversality_defect(I, kappa=kap5, degree=3) == {}
    n = A.gv_invariants(I, kappa=kap5, degree=2)
    assert set(n.values()) == {24} and len(n) == 15
    B = A.change_basis(I, "input")
    Ninv = [[int(x) for x in r] for r in inv_q(B.N)]
    assert all(I.certify(g.change_chart(Ninv).strip_content()).ok for g in B.operators)


# ------------------------------------------------------------------ curve classes, cygv

def test_transform_curves(octic):
    """Curve classes in another basis, d -> N^T d: the GV invariants moved to the chart of the
    published operators are those computed there, and in a CYTools basis (the charge matrix the
    identity on the divisor basis's columns) a class's coordinates are its intersections with
    the basis divisors."""
    from toricpf.ideal import charges_with_origin
    n = A.gv_invariants(octic, degree=4)
    B = A.change_basis(octic, OCTIC["mum_charges"])
    assert B.transform_curves(n) == A.gv_invariants(charges=OCTIC["mum_charges"], kappa=B.kappa,
                                                    degree=4)
    assert B.transform_curves((1, 0)) == (0, 1)
    assert B.transform_curves([(1, 0), (2, 1)]) == [(0, 1), (1, 2)]
    cy = _FakeCY([[-8, 1, 1, 2, 2, 2, 0], [-4, 0, 0, 1, 1, 1, 1]], [1, 6],
                 {(0, 0, 0): 0, (0, 0, 1): 0, (0, 1, 1): 4, (1, 1, 1): -16})
    Bc = A.change_basis(octic, cy)
    Q = charges_with_origin(octic.setup["charges"])
    classes = sorted(n)
    for d, c in zip(classes, Bc.transform_curves(classes)):
        assert list(c) == [sum(d[a] * Q[a][j] for a in range(2)) for j in cy.basis]
    with pytest.raises(ValueError):
        B.transform_curves((1, 0, 0))


def test_cygv_input_and_compare_gv():
    from toricpf.ideal import charges_with_origin
    assert A.cygv_input(charges=[[-5, 1, 1, 1, 1, 1]], kappa=5) == {
        "generators": [[1]], "grading_vector": [1], "q": [[1, 1, 1, 1, 1]], "intnums": {(0, 0, 0): 5}}
    a = A.cygv_input(charges=OCTIC["charges"], kappa=OCTIC_KAPPA)
    assert a["intnums"] == {(0, 0, 0): 8, (0, 0, 1): 4}
    assert a["q"] == [list(r[1:]) for r in charges_with_origin(OCTIC["charges"])]
    assert a["generators"] == [[1, 0], [0, 1]] and a["grading_vector"] == [1, 1]
    with pytest.raises(ValueError):                          # a complete intersection
        A.cygv_input(charges=EXAMPLES["P5_33"]["charges"], negative=(0, 1), kappa=9)
    with pytest.raises(ValueError):                          # no kappa
        A.cygv_input(charges=OCTIC["charges"])
    r = A.compare_gv({(1,): 2875, (2,): 609250, (3,): 1},
                     {(1,): 2875, (2,): 609250, (3,): 2, (4,): 5, (5,): 0})
    assert r["both"] == 3 and r["agree"] == 2 and r["differ"] == [((3,), 1, 2)]
    assert r["only_ours"] == [] and r["only_theirs"] == [((4,), 5)]


def test_gv_against_cygv():
    """cygv (the HKTY procedure in Rust, which CYTools' compute_gvs calls) on the same classes:
    the quintic, the octic and (P^1)^4[2,2,2,2].  Skipped without cygv (pip install cygv)."""
    import itertools
    cygv = pytest.importorskip("cygv")
    cases = [(dict(charges=[[-5, 1, 1, 1, 1, 1]], kappa=5), 4),
             (dict(charges=OCTIC["charges"], kappa=OCTIC_KAPPA), 4),
             (dict(charges=EXAMPLES["P1FOUR"]["charges"],
                   kappa={t: 2 for t in itertools.combinations(range(4), 3)}), 2)]
    for kw, deg in cases:
        a = A.cygv_input(**kw)
        theirs = dict(cygv.compute_gv(a["generators"], a["grading_vector"], a["q"], a["intnums"],
                                      max_deg=deg))
        r = A.compare_gv(A.gv_invariants(degree=deg, **kw), theirs)
        assert r["both"] and not r["differ"] and not r["only_ours"] and not r["only_theirs"], r


@pytest.mark.slow
def test_four_parameter_yukawa_couplings():
    """(P^1)^4[2,2,2,2]: the Yukawa couplings as rational functions with one denominator, the
    principal component (degree 8), both checks against the operators; moved to another MUM
    chart (rows l1, l2 - l1, l3, l4 - l3) they equal the series computed there."""
    import itertools
    ex = EXAMPLES["P1FOUR"]
    kap4 = {t: 2 for t in itertools.combinations(range(4), 3)}
    I = toricpf.solve(charges=ex["charges"], mori_rays=ex["mori_rays"], kappa=kap4, verbose=False)
    Y = A.yukawa_couplings(I)
    assert Y.checks == {"symbols": True, "pde": True}
    assert len(Y.components) == 1 and A._pdeg(Y.components[0]) == 8 and Y.lcm_exponents == (1,)
    Q = ex["charges"]
    T = [list(Q[0]), [b - a for a, b in zip(Q[0], Q[1])], list(Q[2]), [b - a for a, b in zip(Q[2], Q[3])]]
    B = A.change_basis(I, T)
    K = B.transform_yukawa(Y)
    S = A.yukawa_series(charges=T, kappa=B.kappa, degree=5)
    assert all(K[w].series(5) == {m: c for m, c in S[w].items() if sum(m) <= 5} for w in S)
