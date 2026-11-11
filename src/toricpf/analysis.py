"""toricpf.analysis -- what follows from the Picard-Fuchs ideal once it is known: the ideal in
another basis of the charge lattice (CYTools' basis, say), the Yukawa couplings, the discriminant
locus, the genus-0 Gopakumar-Vafa invariants, and for one parameter the Riemann symbol of the
operator.

A provisional API (1.0): the functions and what they compute stay, but their tuning keywords
(extra_degree, margin, max_pole, max_degree, operator, max_unknowns) may change in 1.x without
a deprecation.  Nothing in the search or the proofs calls this module.

    import toricpf
    from toricpf import analysis
    I = toricpf.solve(charges=Q, mori_rays=rays)           # the MUM chart of the proof
    B = analysis.change_basis(I, cy)                        # CYTools' basis (or any charge matrix)
    B.operators, B.kappa, B.N                               # the generators there, kappa, the matrix
    Y = analysis.yukawa_couplings(I, kappa=kappa)           # K_ijk = P_ijk / Q_ijk, K(0) = kappa
    D = analysis.discriminant_locus(I)                      # the components of the GKZ discriminant
    print(analysis.riemann_symbol(I))                       # h = 1: the Riemann symbol of L
    analysis.gv_invariants(I, kappa=kappa, degree=4)        # genus-0 instanton numbers n_d
    B.transform_curves(n)                                   # the classes in the other basis

Conventions.  The coordinates are those of a charge matrix Q (origin column first): z^l =
(-1)^{l_0} a^l for a relation l, as in HKTY, so that the fundamental period is sum c(n) z^n with
c(n) > 0.  theta_a = z_a d/dz_a.  The Yukawa couplings are K_ijk(z) = <Pi, theta_i theta_j
theta_k Pi> in the logarithmic derivatives, normalized by K(0) = kappa (the classical triple
intersection numbers in the basis J_a dual to the rows of Q); in ordinary derivatives they are
K_ijk / (z_i z_j z_k).

How they are computed.
  * change_basis: Q_old = N Q_new with N unimodular; z_old,a = prod_b z_new,b^N_ab and
    theta_old,a = sum_b (N^-1)_ba theta_new,b (PFOperator.change_chart); kappa and the Yukawa
    couplings transform as symmetric 3-tensors with N (kappa_change_chart).
  * Yukawa couplings: the Frobenius method in the ring A = Q[J]/Ann(kappa) (H^{2*} of the mirror
    as far as H^2 generates it): Psi(z) = sum_{n >= 0} c(n + J)/c(J) z^n, the period vector is
    z^J Psi(z), and with the pairing (u, v) = int u^* v (u^* = (-1)^k on degree 2k), which is
    flat and makes the period map transversal, K_ijk = (Psi, D_i D_j D_k Psi), D_a = J_a +
    theta_a.  The series is computed modulo primes; the rational functions are reconstructed
    with the discriminant components as the candidate denominators (the smallest powers that
    make the products terminate), and checked: the series agree to the degree computed (a few
    degrees beyond the reconstruction, modulo a fresh prime), and the symbols of the order-2 and
    order-3 operators annihilate the cubic exactly (sum_b c_b(z) K_{t+b} = 0 for each order-2
    operator sum_b c_b theta^b + ..., sum_b c_b(z) K_b = 0 for order 3), and the closed forms
    satisfy the first-order system the ideal implies (theta_a K_bcd + ... + theta_d K_abc =
    2 <Pi, theta_a theta_b theta_c theta_d Pi>, from normal forms modulo I) at random points
    modulo a prime -- which with the series' constant term determines K; for h = 1 the coupling
    comes exactly from the operator, theta K = -(A_3 / 2 A_4) K, checked by substitution.
  * Discriminant: the principal A-determinant of the GKZ system -- one component for each face
    of the point configuration whose points satisfy a relation (the faces from the Gale dual of
    Q): the Horn-Kapranov parametrization z(lambda) = (s_a prod_j (l_j . lambda)^{l_j^(a)})_a of
    the face's discriminant, implicitized by interpolation modulo primes and lifted to Q, and
    checked on fresh points.  It contains the singular locus of the Picard-Fuchs system away
    from the coordinate hyperplanes.  For h = 1 the leading coefficient A_4 of the operator
    gives the singular points directly (and shows apparent singularities, which are not in it).
  * Riemann symbol (h = 1): the local exponents at 0, at the roots of each factor of A_4 (in
    Q[x]/(f), splitting f where an inverse fails) and at infinity.
  * Gopakumar-Vafa invariants (genus 0): the mirror map from the same ring (t_a = log z_a +
    Psi_1,a / varpi_0), the Yukawa couplings in flat coordinates, and the multiple-cover
    formula, modulo primes.  They reproduce the published numbers (quintic, octic), which
    checks the normalization and the sign conventions of everything above end to end.  For a
    one-parameter operator alone (no GLSM data, as the operator lists give it): the Frobenius
    solutions of the operator for the mirror map and the operator's own Yukawa coupling.
    cygv_input gives cygv (the HKTY procedure in Rust, which CYTools' compute_gvs calls) the same
    classes, and compare_gv compares two lists; BasisChange.transform_curves moves the classes
    to another basis (CYTools': d -> N^T d).
"""
from __future__ import annotations

import itertools
import random
from fractions import Fraction
from math import comb, gcd, isqrt

from . import linalg as _la
from .ideal import (PFIdeal, PFOperator, chart_change_matrix, charges_with_origin, exponents_upto,
                    kappa_change_chart)

__all__ = ["BasisChange", "Discriminant", "RationalFunction", "RiemannSymbol", "Yukawa",
           "change_basis", "discriminant_locus", "riemann_symbol", "yukawa_couplings",
           "yukawa_series", "yukawa_from_operator", "transversality_defect"]


# ======================================================================================
# polynomials in z: dicts {exponent tuple: coefficient}, coefficients int or Fraction
# ======================================================================================

def _q(x) -> Fraction:
    """A coefficient as a Fraction (python-flint's fmpz is not a numbers.Rational)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    return Fraction(int(x)) if hasattr(x, "__int__") and str(x).lstrip("-").isdigit() else Fraction(str(x))


def _clean(P) -> dict:
    return {e: c for e, c in P.items() if c}


def _padd(P, Q, c=1) -> dict:
    out = dict(P)
    for e, v in Q.items():
        out[e] = out.get(e, 0) + c * v
    return _clean(out)


def _pmul(P, Q, trunc=None) -> dict:
    out = {}
    for e, a in P.items():
        de = sum(e)
        for f, b in Q.items():
            if trunc is not None and de + sum(f) > trunc:
                continue
            g = tuple(x + y for x, y in zip(e, f))
            out[g] = out.get(g, 0) + a * b
    return _clean(out)


def _ppow(P, k, h, trunc=None) -> dict:
    out = {(0,) * h: 1}
    for _ in range(k):
        out = _pmul(out, P, trunc)
    return out


def _pdeg(P) -> int:
    return max((sum(e) for e in P), default=-1)


def _peval(P, point):
    s = 0
    for e, c in P.items():
        t = c
        for x, k in zip(point, e):
            if k:
                t = t * x ** k
        s += t
    return s


def _pmod(P, p) -> dict:
    out = {}
    for e, c in P.items():
        c = _q(c)
        v = c.numerator * pow(c.denominator, -1, p) % p
        if v:
            out[e] = v
    return out


def _primitive_poly(P) -> dict:
    """Denominators cleared, content divided out, the sign fixed: the coefficient of the smallest
    exponent (total degree, then reverse-lexicographic) positive."""
    if not P:
        return {}
    keys = sorted(P, key=lambda e: (sum(e), tuple(-x for x in e)))
    vals = [_q(P[e]) for e in keys]
    w = _la.primitive(vals)
    s = -1 if w[0] < 0 else 1
    return {e: s * x for e, x in zip(keys, w) if x}


def _strip_monomial(P) -> dict:
    if not P:
        return P
    h = len(next(iter(P)))
    m = tuple(min(e[i] for e in P) for i in range(h))
    if not any(m):
        return dict(P)
    return {tuple(x - y for x, y in zip(e, m)): c for e, c in P.items()}


def _pdiv_exact(P, D) -> dict | None:
    """P / D when D divides P exactly (lexicographic leading terms), else None."""
    if not D:
        raise ZeroDivisionError("division by the zero polynomial")
    lt = max(D)
    c = _q(D[lt])
    R = {e: _q(v) for e, v in P.items()}
    out = {}
    while R:
        m = max(R)
        d = tuple(x - y for x, y in zip(m, lt))
        if min(d) < 0:
            return None
        k = R[m] / c
        out[d] = k
        for e, v in D.items():
            f = tuple(x + y for x, y in zip(e, d))
            w = R.get(f, 0) - k * v
            if w:
                R[f] = w
            else:
                R.pop(f, None)
    return out


def _monomial_str(e, z="z", base=0) -> str:
    return "*".join(f"{z}{i + base}" + (f"^{k}" if k > 1 else "") for i, k in enumerate(e) if k)


def _coef_str(c) -> str:
    c = _q(c)
    return str(c.numerator) if c.denominator == 1 else f"{c.numerator}/{c.denominator}"


def poly_str(P, z: str = "z", index_base: int = 0) -> str:
    """A polynomial {exponent: coefficient} as text, terms by increasing total degree."""
    if not P:
        return "0"
    keys = sorted(P, key=lambda e: (sum(e), tuple(-x for x in e)))
    out = []
    for e in keys:
        c = _q(P[e])
        mono = _monomial_str(e, z, index_base)
        a = abs(c)
        if not mono:
            body = _coef_str(a)
        elif a == 1:
            body = mono
        else:
            body = f"{_coef_str(a)}*{mono}"
        out.append(("-" if c < 0 else "+", body))
    s = ("-" if out[0][0] == "-" else "") + out[0][1]
    for sign, body in out[1:]:
        s += f" {sign} {body}"
    return s


def _monomial_substitution(P, M) -> dict:
    """P(z_old) with z_old,a = prod_b z_new,b^M[a][b]: a Laurent polynomial in z_new (exponents may
    be negative)."""
    out = {}
    for e, c in P.items():
        f = tuple(sum(e[a] * M[a][b] for a in range(len(e))) for b in range(len(M[0])))
        out[f] = out.get(f, 0) + c
    return _clean(out)


class RationalFunction:
    """num / den, polynomials in z_0..z_{h-1} as {exponent: coefficient}."""

    __slots__ = ("h", "num", "den")

    def __init__(self, num, den=None, h=None):
        num = _clean({tuple(int(x) for x in e): _q(c) for e, c in dict(num).items()})
        if h is None:
            src = num or den
            if not src:
                raise ValueError("the zero function needs h")
            h = len(next(iter(src)))
        den = {(0,) * h: Fraction(1)} if den is None else _clean(
            {tuple(int(x) for x in e): _q(c) for e, c in dict(den).items()})
        if not den:
            raise ZeroDivisionError("zero denominator")
        self.h, self.num, self.den = int(h), num, den

    def __call__(self, *point):
        point = [_q(x) for x in (point[0] if len(point) == 1 and isinstance(point[0], (list, tuple))
                                 else point)]
        return _q(_peval(self.num, point)) / _q(_peval(self.den, point))

    def series(self, degree: int) -> dict:
        """The power series to total degree `degree` (the denominator must not vanish at 0)."""
        h = self.h
        d0 = self.den.get((0,) * h, 0)
        if not d0:
            raise ValueError("the denominator vanishes at z = 0")
        out = {}
        for N in exponents_upto(h, degree):
            s = _q(self.num.get(N, 0))
            for e, c in self.den.items():
                if not any(e):
                    continue
                m = tuple(x - y for x, y in zip(N, e))
                if min(m) >= 0 and m in out:
                    s -= c * out[m]
            if s:
                out[N] = s / d0
        return out

    def equals(self, other) -> bool:
        return not _padd(_pmul(self.num, other.den), _pmul(other.num, self.den), -1)

    __eq__ = equals

    def __hash__(self):          # pragma: no cover - not meant as a key
        return id(self)

    def to_str(self, z: str = "z", index_base: int = 0) -> str:
        n = poly_str(self.num, z, index_base)
        if len(self.den) == 1 and (0,) * self.h in self.den and self.den[(0,) * self.h] == 1:
            return n
        return f"({n}) / ({poly_str(self.den, z, index_base)})"

    def __str__(self):
        return self.to_str()

    def __repr__(self):
        s = self.to_str()
        return f"<RationalFunction {s if len(s) < 100 else s[:97] + '...'}>"

    def substitute_monomials(self, M) -> "RationalFunction":
        """The function of z_new with z_old,a = prod_b z_new,b^M[a][b] (M integer); Laurent
        monomials are cleared from numerator and denominator alike."""
        num, den = _monomial_substitution(self.num, M), _monomial_substitution(self.den, M)
        h = len(M[0])
        lo = [min([e[i] for e in num] + [e[i] for e in den]) for i in range(h)]
        shift = [-x for x in lo]
        num = {tuple(x + s for x, s in zip(e, shift)): c for e, c in num.items()}
        den = {tuple(x + s for x, s in zip(e, shift)): c for e, c in den.items()}
        m = [min([e[i] for e in num] + [e[i] for e in den]) for i in range(h)]   # common content
        num = {tuple(x - y for x, y in zip(e, m)): c for e, c in num.items()}
        den = {tuple(x - y for x, y in zip(e, m)): c for e, c in den.items()}
        return RationalFunction(num, den, h)


# ======================================================================================
# change of basis
# ======================================================================================

def _is_cytools(obj) -> bool:
    return hasattr(obj, "glsm_charge_matrix") and callable(obj.glsm_charge_matrix)


def _source_charges(obj, source):
    if source is not None:
        return charges_with_origin(source)
    if isinstance(obj, PFIdeal):
        Q = obj.setup.get("charges") or obj.charges
        if Q is not None:
            return charges_with_origin(Q)
    raise ValueError("the charge matrix the operators are written in is not known: pass source=")


def _ideal_operators(I) -> list:
    """The proven generating set of a solve() result over C(z), else the generators."""
    cz = I.setup.get("cz") or {}
    ops = cz.get("basis")
    return list(ops) if ops else list(I.gens)


class BasisChange:
    """The result of change_basis: the operators (and kappa) in the coordinates of the target
    charge matrix.  Q_source = N Q_target, z_source,a = prod_b z_target,b^N_ab,
    theta_source,a = sum_b (N^-1)_ba theta_target,b."""

    def __init__(self, source, target, N, operators, kappa, kappa_target=None, ideal=None):
        self.source, self.charges, self.N = source, target, N
        self.operators, self.kappa = operators, kappa
        self.kappa_target = kappa_target       # kappa from CYTools in the target chart, if any
        self._ideal = ideal

    @property
    def h(self) -> int:
        return len(self.N)

    @property
    def z_map(self) -> list:
        """Row a: the exponents of z_source,a in the target coordinates (N)."""
        return [list(r) for r in self.N]

    @property
    def theta_map(self) -> list:
        """Row a: theta_source,a = sum_b row[b] theta_target,b ((N^-1)^T)."""
        Ninv = _la.inv_q(self.N)
        return [[int(Ninv[b][a]) for b in range(self.h)] for a in range(self.h)]

    def kappa_agrees(self) -> bool | None:
        """Whether the transported kappa equals CYTools' own in the target chart (None when there
        is nothing to compare)."""
        if self.kappa is None or self.kappa_target is None:
            return None
        a = {tuple(sorted(k)): Fraction(v) for k, v in self.kappa.items()}
        b = {tuple(sorted(k)): Fraction(v) for k, v in self.kappa_target.items()}
        keys = set(a) | set(b)
        return all(a.get(k, 0) == b.get(k, 0) for k in keys)

    def ideal(self, **kw) -> PFIdeal:
        """The source ideal moved to the target chart (PFIdeal.change_chart: needs a period that
        lives in the target chart's orthant -- a chart with an effective dual basis)."""
        if self._ideal is None:
            raise ValueError("change_basis was given operators, not an ideal")
        return self._ideal.change_chart(self.charges, **kw)

    def transform_yukawa(self, Y) -> dict:
        """The Yukawa couplings of a Yukawa object (computed in the source chart) in the target
        chart: {(b1,b2,b3): RationalFunction}, K_new(b) = sum N_{a1 b1} N_{a2 b2} N_{a3 b3}
        K_old(a) at z_old = z_new^N, each over the least common denominator divided by the
        components that cancel."""
        h, N = self.h, self.N
        Q, nums = Y.common()
        E = Y.lcm_exponents
        comps = Y.components
        out = {}
        for b in itertools.combinations_with_replacement(range(h), 3):
            acc = {}
            for a in itertools.product(range(h), repeat=3):
                c = N[a[0]][b[0]] * N[a[1]][b[1]] * N[a[2]][b[2]]
                if c:
                    P = nums.get(tuple(sorted(a)))
                    if P:
                        acc = _padd(acc, P, c)
            e = list(E)
            for l, D in enumerate(comps):
                while e[l] > 0 and acc:
                    q = _pdiv_exact(acc, D)
                    if q is None:
                        break
                    acc, e[l] = q, e[l] - 1
            den = {(0,) * h: Fraction(1)}
            for D, k in zip(comps, e):
                for _ in range(k):
                    den = _pmul(den, D)
            out[b] = RationalFunction(acc, den, h).substitute_monomials(N)
        return out

    def transform_curves(self, classes):
        """Curve classes from the source chart to the target chart: d_target = N^T d, since the
        class sum_a d_a C_source^(a) is sum_b (N^T d)_b C_target^(b) (Q_source = N Q_target; the
        C^(a) are the rows of the charts, dual to the J_a).  A tuple gives a tuple; a dict
        {d: value} (gv_invariants' output, say) gives {N^T d: value}; another iterable a list.
        For a CYTools target the result is in CYTools' curve basis (dual to cy.divisor_basis())
        when its glsm_charge_matrix is the identity on the divisor basis's columns."""
        h, N = self.h, self.N

        def move(d):
            d = tuple(int(x) for x in d)
            if len(d) != h:
                raise ValueError(f"a curve class has {h} coordinates here, not {len(d)}")
            return tuple(sum(d[a] * int(N[a][b]) for a in range(h)) for b in range(h))
        if isinstance(classes, dict):
            return {move(d): v for d, v in classes.items()}
        if isinstance(classes, tuple) and all(isinstance(x, int) for x in classes):
            return move(classes)
        return [move(d) for d in classes]

    def __repr__(self):
        return (f"<BasisChange h={self.h}: {len(self.operators)} operators; N = {self.N}"
                + ("" if self.kappa is None else ", kappa transported") + ">")


def change_basis(obj, target, *, source=None, kappa=None, columns=None, strip: bool = True,
                 normalize: bool = True) -> BasisChange:
    """The Picard-Fuchs operators in another basis of the charge lattice.

    obj: a PFIdeal (a solve() result: its proven basis I.setup['cz']['basis'], else its
    generators, in I.setup['charges']), a PFOperator, or a list of them (then source= gives
    their chart).  target: a charge matrix (rows; with or without the origin column), a CYTools
    CalabiYau (its glsm_charge_matrix(include_origin=True): the coordinates dual to its divisor
    basis, so that kappa there is cy.intersection_numbers(in_basis=True)), or "input" (the chart
    a solve() was given, I.setup['charges_input']).  columns: when the target lists the same
    points in another order, columns[j] = the source column of target column j.

    The rows of both matrices must span the same lattice (N unimodular); a target chart that is
    not a MUM chart is fine -- the operators are the same D-module, z = 0 is just not the MUM
    point there.  Operators are stripped of the monomial content the change creates (strip) and
    normalized (normalize).  kappa (default: I.setup['kappa']) is transported; for a CYTools
    target, CYTools' own kappa in that chart is kept as .kappa_target (.kappa_agrees() compares).
    """
    if isinstance(obj, PFIdeal):
        ops, ideal = _ideal_operators(obj), obj
        if kappa is None:
            kappa = obj.setup.get("kappa")
    elif isinstance(obj, PFOperator):
        ops, ideal = [obj], None
    else:
        ops, ideal = list(obj), None
    Q_src = _source_charges(obj, source)
    kappa_target = None
    if isinstance(target, str):
        if target != "input" or ideal is None or ideal.setup.get("charges_input") is None:
            raise ValueError("target='input' needs a solve() result (I.setup['charges_input'])")
        Q_tgt = charges_with_origin(ideal.setup["charges_input"])
    elif _is_cytools(target):
        from .ideal import cytools_kappa
        M = target.glsm_charge_matrix(include_origin=True)
        Q_tgt = charges_with_origin(M.tolist() if hasattr(M, "tolist") else M)
        kappa_target = cytools_kappa(target, Q_tgt)
    else:
        Q_tgt = charges_with_origin(target)
    if columns is not None:
        cols = [int(c) for c in columns]
        n = len(Q_tgt[0])
        if sorted(cols) != list(range(n)):
            raise ValueError(f"columns must be a permutation of 0..{n - 1}")
        re = [[0] * n for _ in Q_tgt]
        for j, c in enumerate(cols):
            for a in range(len(Q_tgt)):
                re[a][c] = Q_tgt[a][j]
        Q_tgt = [tuple(r) for r in re]
    if len(Q_tgt) != len(Q_src) or len(Q_tgt[0]) != len(Q_src[0]):
        raise ValueError(f"the target is {len(Q_tgt)} x {len(Q_tgt[0])}, the source "
                         f"{len(Q_src)} x {len(Q_src[0])} (origin column included)")
    N = chart_change_matrix(Q_src, Q_tgt)
    moved = []
    for g in ops:
        op = g.change_chart(N)
        if strip:
            op = op.strip_content()
        moved.append(op.normalized() if normalize else op)
    kap = kappa_change_chart(kappa, N) if kappa is not None else None
    return BasisChange(Q_src, Q_tgt, N, moved, kap, kappa_target, ideal)



# ======================================================================================
# the Frobenius method in A = Q[J]/Ann(kappa), modulo a prime
# ======================================================================================

_PRIME_LIST = []


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin below 3.3e24."""
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if n < 2:
        return False
    for q in small:
        if n % q == 0:
            return n == q
    d, r = n - 1, 0
    while not d & 1:
        d >>= 1
        r += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _primes(k: int) -> list:
    """The k largest primes below 2^61 (2^61 - 1 first), as the multimodular backend uses."""
    if not _PRIME_LIST:
        _PRIME_LIST.append((1 << 61) - 1)
    q = _PRIME_LIST[-1] - 1
    while len(_PRIME_LIST) < k:
        if _is_prime(q):
            _PRIME_LIST.append(q)
        q -= 1
    return _PRIME_LIST[:k]


def _kappa_full(kappa, h) -> list:
    """kappa as a full symmetric h x h x h array of Fractions (any index order in, keys may
    repeat in other orders: the sorted key is what counts)."""
    kap = {}
    for key, v in dict(kappa).items():
        kap[tuple(sorted(int(x) for x in key))] = _q(v)
    return [[[kap.get(tuple(sorted((a, b, c))), Fraction(0)) for c in range(h)] for b in range(h)]
            for a in range(h)]


class _Ring:
    """A = Q[J_1..J_h]/Ann(kappa) modulo p, an element u = [u0, u1 (h), w (h), u3] with u0 the
    degree-0 part, u1 the degree-1 part in the basis J_a, w_a = int J_a u2 the degree-2 part read
    through the perfect pairing A_1 x A_2 -> Q (A_2 ~ A_1^* by kappa), and u3 = int u3."""

    def __init__(self, kappa, h, p):
        self.h, self.p = h, p
        K = _kappa_full(kappa, h)
        self.K = [[[x.numerator * pow(x.denominator, -1, p) % p for x in row] for row in M] for M in K]
        self._mats = {}

    def mat(self, c) -> list:
        """M with M[a][e] = sum_b kappa_abe c_b mod p: J-linear form c times a degree-1 part u1
        has w-part M u1."""
        c = tuple(c)
        M = self._mats.get(c)
        if M is None:
            h, p, K = self.h, self.p, self.K
            M = [[sum(K[a][b][e] * c[b] for b in range(h) if c[b]) % p for e in range(h)]
                 for a in range(h)]
            self._mats[c] = M
        return M

    def one(self) -> list:
        h = self.h
        return [1] + [0] * (2 * h + 1)

    def mul_linear(self, u, s, c) -> list:
        """(s + c.J) u."""
        h, p = self.h, self.p
        M = self.mat(c)
        u0, u1, w, u3 = u[0], u[1:h + 1], u[h + 1:2 * h + 1], u[2 * h + 1]
        r0 = s * u0 % p
        r1 = [(s * u1[a] + u0 * c[a]) % p for a in range(h)]
        rw = [(s * w[a] + sum(M[a][e] * u1[e] for e in range(h))) % p for a in range(h)]
        r3 = (s * u3 + sum(c[a] * w[a] for a in range(h))) % p
        return [r0] + r1 + rw + [r3]

    def div_linear(self, u, s, c) -> list:
        """u / (s + c.J), s != 0 mod p: the triangular solve degree by degree."""
        h, p = self.h, self.p
        M = self.mat(c)
        inv = pow(s, -1, p)
        u0, u1, w, u3 = u[0], u[1:h + 1], u[h + 1:2 * h + 1], u[2 * h + 1]
        r0 = u0 * inv % p
        r1 = [(u1[a] - r0 * c[a]) * inv % p for a in range(h)]
        rw = [(w[a] - sum(M[a][e] * r1[e] for e in range(h))) * inv % p for a in range(h)]
        r3 = (u3 - sum(c[a] * rw[a] for a in range(h))) * inv % p
        return [r0] + r1 + rw + [r3]

    def twisted(self, v) -> list:
        """Omega v with (u, v) = u . Omega v = u0 v3 - u1.w(v) + w(u).v1 - u3 v0."""
        h, p = self.h, self.p
        return [v[2 * h + 1]] + [(-x) % p for x in v[h + 1:2 * h + 1]] + list(v[1:h + 1]) + [(-v[0]) % p]


def _frobenius_coefficients(Q, kappa, negative, degree, p) -> tuple:
    """{n: R(n)} for n >= 0 with |n| <= degree and R(n) = c(n + J)/c(J) != 0 in A mod p."""
    h, ncol = len(Q), len(Q[0])
    R = _Ring(kappa, h, p)
    neg = set(negative)
    cols = [tuple(int(Q[a][j]) for a in range(h)) for j in range(ncol)]
    ncols = [tuple((-x) % p for x in c) for c in cols]
    out = {}
    for n in exponents_upto(h, degree):
        u = R.one()
        zero = False
        for j in range(ncol):
            m = sum(cols[j][a] * n[a] for a in range(h))
            if j in neg:
                if m > 0:
                    raise ValueError(f"equation column {j} has l.n = {m} > 0 at n = {n}: not a MUM "
                                     f"chart of this complete intersection")
                for k in range(1, -m + 1):           # Gamma(1 - l.(n+J)) / Gamma(1 - l.J)
                    u = R.mul_linear(u, k, ncols[j])
            elif m >= 0:
                for k in range(1, m + 1):            # 1 / prod_{k=1}^m (k + l.J)
                    u = R.div_linear(u, k, cols[j])
            else:
                for k in range(m + 1, 1):            # prod_{k=m+1}^0 (k + l.J): nilpotent
                    u = R.mul_linear(u, k % p, cols[j])
            if not any(u):
                zero = True
                break
        if not zero:
            out[n] = u
    return out, R


def _units(h):
    return [tuple(int(i == a) for i in range(h)) for a in range(h)]


def _theta_shifts(R, Rn, n, idx):
    """prod_{a in idx} (J_a + n_a) R(n)."""
    E = _units(R.h)
    u = Rn
    for a in idx:
        u = R.mul_linear(u, n[a] % R.p, E[a])
    return u


def _pairings_mod(Q, kappa, negative, degree, p, words) -> dict:
    """{word: {N: (Psi, D_word Psi)_N mod p}} for words = tuples of indices (D_a = J_a + theta_a),
    |N| <= degree."""
    coef, R = _frobenius_coefficients(Q, kappa, negative, degree, p)
    out = {}
    pts = sorted(coef, key=sum)
    for word in words:
        W = {m: R.twisted(_theta_shifts(R, coef[m], m, word)) for m in pts}
        W = {m: v for m, v in W.items() if any(v)}
        acc = {}
        for n in pts:
            u = coef[n]
            nz = [(i, x) for i, x in enumerate(u) if x]
            dn = sum(n)
            for m, v in W.items():
                if dn + sum(m) > degree:
                    continue
                s = 0
                for i, x in nz:
                    if v[i]:
                        s += x * v[i]
                if s:
                    N = tuple(a + b for a, b in zip(n, m))
                    acc[N] = (acc.get(N, 0) + s) % p
        out[word] = {N: v for N, v in acc.items() if v}
    return out


def _triples(h):
    return list(itertools.combinations_with_replacement(range(h), 3))


def _chart_data(obj, charges, kappa, negative):
    """(Q with the origin column first, kappa, negative, the operators or None) from a solve()
    result or from charges= / kappa=."""
    ops = None
    if isinstance(obj, PFIdeal):
        Q = charges if charges is not None else (obj.setup.get("charges") or obj.charges)
        if kappa is None:
            kappa = obj.setup.get("kappa")
        if negative is None:
            negative = tuple(obj.setup.get("negative") or obj.negative)
        ops = _ideal_operators(obj)
    else:
        Q = charges
    if Q is None:
        raise ValueError("no charge matrix: pass a solve() result or charges=")
    negative = (0,) if negative is None else tuple(negative)
    Q = [tuple(int(x) for x in r) for r in Q]
    if negative == (0,):
        Q = charges_with_origin(Q)
    if kappa is not None and not isinstance(kappa, dict):
        if len(Q) != 1:
            raise ValueError("kappa as a number is only meaningful for one parameter: pass "
                             "{(i, j, k): value}")
        kappa = {(0, 0, 0): kappa}               # one parameter: the degree J^3
    return Q, kappa, negative, ops


def _crt_rationals(results, keys_of) -> dict | None:
    """Rational reconstruction of residues {prime: {key: residue}}: {key: Fraction}, or None when
    a value does not reconstruct (more primes needed)."""
    primes = list(results)
    keys = set()
    for p in primes:
        keys |= set(keys_of(results[p]))
    out = {}
    M = 1
    for p in primes:
        M *= p
    B = isqrt(M // 2)
    for key in keys:
        X, M2 = _la.crt_vectors([(p, [results[p].get(key, 0)]) for p in primes])
        rr = _la.rational_reconstruction(X[0] % M2, M2, B)
        if rr is None:
            return None
        a, b = rr
        if a:
            out[key] = Fraction(a, b)
    return out


def yukawa_series(obj=None, *, charges=None, kappa=None, negative=None, degree: int = 6,
                  max_primes: int = 64) -> dict:
    """The Yukawa couplings as power series: {(i,j,k): {n: Fraction}} for i <= j <= k and
    |n| <= degree, K(0) = kappa, by the Frobenius method (see the module docstring), exact:
    computed modulo primes until the rational reconstruction is the same for two consecutive
    numbers of primes.  obj: a solve() result (its MUM chart, kappa and equation columns), or
    give charges= (a MUM chart, origin column first) and kappa= directly."""
    Q, kappa, negative, _ = _chart_data(obj, charges, kappa, negative)
    if kappa is None:
        raise ValueError("the Yukawa couplings need kappa (the triple intersection numbers in the "
                         "basis dual to the chart): pass kappa=")
    words = _triples(len(Q))
    return _exact_pairings(Q, kappa, negative, degree, words, max_primes)


def _exact_pairings(Q, kappa, negative, degree, words, max_primes=64) -> dict:
    results, prev = {}, None
    for p in _primes(max_primes):
        res = _pairings_mod(Q, kappa, negative, degree, p, words)
        results[p] = {(w, N): v for w, d in res.items() for N, v in d.items()}
        rec = _crt_rationals(results, lambda d: d.keys())
        if rec is not None and rec == prev:
            out = {w: {} for w in words}
            for (w, N), v in rec.items():
                out[w][N] = v
            return out
        prev = rec
    raise RuntimeError(f"the series did not reconstruct with {max_primes} primes")


def transversality_defect(obj=None, *, charges=None, kappa=None, negative=None, degree: int = 4,
                          p: int | None = None) -> dict:
    """(Psi, D^alpha Psi) mod p for |alpha| <= 2 -- zero for the flat pairing, by Griffiths
    transversality: {alpha: {n: residue}} with only nonzero entries.  An empty result for every
    alpha says the ring, the series and the pairing are consistent to that degree (a check of
    kappa and of the chart, too: a wrong kappa or a non-MUM chart shows up here)."""
    Q, kappa, negative, _ = _chart_data(obj, charges, kappa, negative)
    h = len(Q)
    p = p or _primes(1)[0]
    words = [()] + [(a,) for a in range(h)] + list(itertools.combinations_with_replacement(range(h), 2))
    res = _pairings_mod(Q, kappa, negative, degree, p, words)
    return {w: d for w, d in res.items() if d}


# ======================================================================================
# the discriminant locus: faces of the point configuration and their A-discriminants
# ======================================================================================

def configuration_faces(charges) -> list:
    """The faces of the point configuration whose relation lattice is spanned by the rows of
    `charges` (origin column first), as frozensets of column indices, the whole configuration
    included, the empty face not.  The configuration is recovered up to a linear map as the Gale
    dual (the columns of a basis of ker Q), so no vertex coordinates are needed; facets are the
    supporting hyperplanes through d linearly independent columns, faces their intersections."""
    Q = [[int(x) for x in r] for r in charges]
    n = len(Q[0])
    K = _la.kernel_q(Q, n)
    cols = [[K[i][j] for i in range(len(K))] for j in range(n)]
    d1 = len(K)
    facets = set()
    seen = set()
    for S in itertools.combinations(range(n), d1 - 1):
        M = [cols[j] for j in S]
        if _la.rank_q(M, d1) < d1 - 1:
            continue
        t = _la.kernel_q(M, d1)[0]
        vals = [sum(a * b for a, b in zip(t, cols[j])) for j in range(n)]
        F = frozenset(j for j, v in enumerate(vals) if v == 0)
        if F in seen:
            continue
        seen.add(F)
        if all(v >= 0 for v in vals) or all(v <= 0 for v in vals):
            facets.add(F)
    faces, frontier = set(facets), set(facets)
    while frontier:
        new = {F & G for F in frontier for G in facets} - faces - {frozenset()}
        faces |= new
        frontier = new
    faces.add(frozenset(range(n)))
    return sorted(faces, key=lambda F: (-len(F), sorted(F)))


def _face_relations(Q, S):
    """X with rows a Z-basis of {x : (x Q)_j = 0 for j not in S}, and B = X Q."""
    from .ideal import _integer_kernel
    h, n = len(Q), len(Q[0])
    out_cols = [[Q[a][j] for a in range(h)] for j in range(n) if j not in S]
    if out_cols:
        X, _ = _integer_kernel(out_cols, h)
    else:
        X = [[int(a == b) for b in range(h)] for a in range(h)]
    B = [[sum(x[a] * Q[a][j] for a in range(h)) for j in range(n)] for x in X]
    return X, B


def _hk_point(B, cols, lam, p):
    """The Horn-Kapranov point x_b = prod_j (b_j . lambda)^{B_bj} mod p, or None if some
    b_j . lambda = 0."""
    r = len(B)
    lin = {}
    for j in cols:
        v = sum(lam[c] * B[c][j] for c in range(r)) % p
        if not v:
            return None
        lin[j] = v
    x = []
    for b in range(r):
        t = 1
        for j in cols:
            e = B[b][j]
            if e > 0:
                t = t * pow(lin[j], e, p) % p
            elif e < 0:
                t = t * pow(pow(lin[j], -1, p), -e, p) % p
        x.append(t)
    return x, lin


def _hk_jacobian_rank(B, cols, p, rng) -> int:
    r = len(B)
    for _ in range(10):
        lam = [rng.randrange(1, p) for _ in range(r)]
        pt = _hk_point(B, cols, lam, p)
        if pt is None:
            continue
        _, lin = pt
        J = [[sum(B[b][j] * B[c][j] * pow(lin[j], -1, p) for j in cols) % p for c in range(r)]
             for b in range(r)]
        return _la.rank_mod_p(J, r, p)
    return -1


def _hk_samples(B, cols, p, k, rng) -> list:
    r = len(B)
    out = []
    while len(out) < k:
        lam = [rng.randrange(1, p) for _ in range(r)]
        pt = _hk_point(B, cols, lam, p)
        if pt is not None:
            out.append(pt[0])
    return out


def _mono_values(x, monos, p) -> list:
    r = len(x)
    pw = [[1] for _ in range(r)]
    top = max((max(e) for e in monos), default=0)
    for b in range(r):
        for _ in range(top):
            pw[b].append(pw[b][-1] * x[b] % p)
    out = []
    for e in monos:
        t = 1
        for b in range(r):
            if e[b]:
                t = t * pw[b][e[b]] % p
        out.append(t)
    return out


def _hk_kernel(B, cols, monos, p, rng):
    rows = [_mono_values(x, monos, p) for x in _hk_samples(B, cols, p, len(monos) + 12, rng)]
    return _la.kernel_mod_p(rows, len(monos), p)


def _hk_implicit(B, cols, max_unknowns, rng, max_primes=40):
    """(F as {exponent in x: int}, status): the polynomial of least degree vanishing on the
    Horn-Kapranov image, lifted from residues; status 'found', 'defective' or 'bound'."""
    r = len(B)
    if r == 1:
        xs = Fraction(1)
        for j in cols:
            e = B[0][j]
            xs *= Fraction(e) ** e
        return {(0,): xs.numerator, (1,): -xs.denominator}, "found"
    p0 = _primes(1)[0]
    if _hk_jacobian_rank(B, cols, p0, rng) < r - 1:
        return None, "defective"
    monos, ker = None, []
    for d in range(1, 200):
        monos = exponents_upto(r, d)
        if len(monos) > max_unknowns:
            return None, "bound"
        ker = _hk_kernel(B, cols, monos, p0, rng)
        if ker:
            break
    if len(ker) != 1:
        return None, "defective"
    v0 = ker[0]
    i0 = next(i for i, x in enumerate(v0) if x)
    results, prev = {}, None
    for p in _primes(max_primes):
        v = v0 if p == p0 else None
        if v is None:
            k = _hk_kernel(B, cols, monos, p, rng)
            if len(k) != 1 or not k[0][i0]:
                continue
            v = k[0]
        inv = pow(v[i0], -1, p)
        results[p] = {i: x * inv % p for i, x in enumerate(v) if x}
        rec = _crt_rationals(results, lambda d: d.keys())
        if rec is not None and rec == prev:
            w = _la.primitive([rec.get(i, 0) for i in range(len(monos))])
            F = {monos[i]: c for i, c in enumerate(w) if c}
            p2 = _primes(max_primes + 1)[-1]
            Fp = _pmod(F, p2)
            for x in _hk_samples(B, cols, p2, 4, rng):
                if _peval(Fp, x) % p2:
                    break
            else:
                return F, "found"
        prev = rec
    return None, "bound"


class Discriminant:
    """The components of the discriminant locus in the chart of `charges`: .components is a list
    of dicts with 'polynomial' ({exponent: int}, in z), 'face' (column indices), 'kind'
    ('principal' for the whole configuration, 'face' otherwise), 'relations' (rank of the face's
    relation lattice), 'status' ('found', 'defective': the face's discriminant is trivial,
    'bound': not found within max_unknowns), 'degree'.  The coordinate hyperplanes z_a = 0 are
    the other boundary components at a MUM point."""

    def __init__(self, charges, components):
        self.charges, self.components = charges, components

    @property
    def polynomials(self) -> list:
        return [c["polynomial"] for c in self.components if c["status"] == "found"]

    def __str__(self):
        lines = []
        for c in self.components:
            what = (poly_str(c["polynomial"]) if c["status"] == "found" else
                    {"defective": "(dual defective: no component)",
                     "bound": "(not found within the bound)"}[c["status"]])
            lines.append(f"{c['kind']:9s} face {sorted(c['face'])} (relations {c['relations']}): {what}")
        return "\n".join(lines)

    def __repr__(self):
        return f"<Discriminant: {len(self.polynomials)} components found of {len(self.components)}>"


def discriminant_locus(obj=None, *, charges=None, negative=None, max_unknowns: int = 1500,
                       seed: int = 1) -> Discriminant:
    """The components of the principal A-determinant of the GKZ system in the chart of
    `charges` (a solve() result: its MUM chart): for every face of the point configuration
    whose points satisfy relations, the discriminant of the face, from the Horn-Kapranov
    parametrization implicitized by interpolation modulo primes (degree by degree; at most
    max_unknowns monomials), lifted to Z and checked on fresh points.  A face that is a pyramid
    contributes its base's component (listed once); a dual defective face none."""
    Q, _, negative, _ = _chart_data(obj, charges, None, negative)
    h = len(Q)
    neg = set(negative)
    rng = random.Random(seed)
    comps, seen = [], []
    for S in configuration_faces(Q):
        X, B = _face_relations(Q, S)
        r = len(X)
        if r == 0:
            continue
        cols = [j for j in range(len(Q[0])) if any(B[b][j] for b in range(r))]
        if any(j in S and not any(B[b][j] for b in range(r)) for j in S):
            continue                             # a pyramid: its base is another face
        F, status = _hk_implicit(B, cols, max_unknowns, rng)
        kind = "principal" if len(S) == len(Q[0]) else "face"
        comp = {"face": tuple(sorted(S)), "kind": kind, "relations": r, "status": status,
                "polynomial": None, "degree": None, "chart_rows": X}
        if F is not None:
            signs = [(-1) ** (sum(B[b][j] for j in neg) % 2) for b in range(r)]
            Pz = {}
            for e, c in F.items():
                s = 1
                for b in range(r):
                    if e[b] and signs[b] < 0 and e[b] % 2:
                        s = -s
                f = tuple(sum(e[b] * X[b][a] for b in range(r)) for a in range(h))
                Pz[f] = Pz.get(f, 0) + s * c
            Pz = _clean(Pz)
            lo = [min(f[a] for f in Pz) for a in range(h)]
            Pz = {tuple(x - y for x, y in zip(f, lo)): c for f, c in Pz.items()}
            Pz = _primitive_poly(_strip_monomial(Pz))
            if any(Pz == s for s in seen):
                continue
            seen.append(Pz)
            comp["polynomial"], comp["degree"] = Pz, _pdeg(Pz)
        comps.append(comp)
    return Discriminant(Q, comps)


# ======================================================================================
# one variable: polynomials over Q as coefficient lists (constant term first)
# ======================================================================================

def _ut(a) -> list:
    a = [_q(x) for x in a]
    while a and not a[-1]:
        a.pop()
    return a


def _uadd(a, b, c=1) -> list:
    n = max(len(a), len(b))
    return _ut([(a[i] if i < len(a) else 0) + c * (b[i] if i < len(b) else 0) for i in range(n)])


def _umul(a, b) -> list:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return _ut(out)


def _udivmod(a, b) -> tuple:
    a, b = _ut(a), _ut(b)
    if not b:
        raise ZeroDivisionError("division by the zero polynomial")
    q = [Fraction(0)] * max(len(a) - len(b) + 1, 0)
    r = list(a)
    lb = b[-1]
    while len(r) >= len(b) and r:
        c = r[-1] / lb
        k = len(r) - len(b)
        q[k] = c
        for i, y in enumerate(b):
            r[i + k] -= c * y
        r = _ut(r)
    return _ut(q), r


def _umonic(a) -> list:
    a = _ut(a)
    return [x / a[-1] for x in a] if a else a


def _ugcd(a, b) -> list:
    a, b = _ut(a), _ut(b)
    while b:
        a, b = b, _udivmod(a, b)[1]
    return _umonic(a)


def _uderiv(a) -> list:
    return _ut([i * x for i, x in enumerate(a)][1:])


def _ueval(a, x):
    s = 0
    for c in reversed(a):
        s = s * x + c
    return s


def _uinv_mod(a, f):
    """(a^-1 mod f, None), or (None, g) with g a proper factor of f found on the way (a and f
    not coprime): dynamic evaluation in Q[x]/(f) for an f that may be reducible."""
    r0, r1 = _ut(f), _udivmod(a, f)[1]
    s0, s1 = [], [Fraction(1)]
    while r1:
        qq, rr = _udivmod(r0, r1)
        r0, r1 = r1, rr
        s0, s1 = s1, _uadd(s0, _umul(qq, s1), -1)
    if len(r0) > 1:
        return None, _umonic(r0)
    c = r0[0]
    return [x / c for x in _udivmod(s0, f)[1]], None


def _usquarefree(a) -> list:
    """Yun: [(g_i, i)] with a = c prod g_i^i, the g_i squarefree, monic and coprime."""
    a = _umonic(a)
    if len(a) <= 1:
        return []
    out = []
    b = _uderiv(a)
    c = _ugcd(a, b)
    w = _udivmod(a, c)[0]
    i = 1
    while len(w) > 1:
        y = _ugcd(w, c)
        z = _udivmod(w, y)[0]
        if len(z) > 1:
            out.append((_umonic(z), i))
        i += 1
        w, c = y, _udivmod(c, y)[0]
    return out


def _divisors(n: int, cap: int = 10 ** 7):
    n = abs(n)
    small, large = [], []
    d = 1
    while d * d <= n:
        if d > cap:
            return None
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
        d += 1
    return small + large[::-1]


def _rational_roots(a) -> tuple:
    """([(root, multiplicity)], cofactor): the rational roots of a polynomial over Q (rational
    root theorem; the divisors of the extreme coefficients by trial division, skipped when they
    are too large) and what is left."""
    a = _umonic(a)
    roots = []
    if not a:
        return roots, a
    k = 0
    while len(a) > 1 and not a[0]:
        a = a[1:]
        k += 1
    if k:
        roots.append((Fraction(0), k))
    if len(a) <= 1:
        return roots, a
    den = 1
    for x in a:
        den = den * x.denominator // gcd(den, x.denominator)
    ia = [int(x * den) for x in a]
    P, Qd = _divisors(ia[0]), _divisors(ia[-1])
    if P is None or Qd is None:
        return roots, a
    cands = sorted({Fraction(s * p, q) for p in P for q in Qd for s in (1, -1)},
                   key=lambda x: (abs(x), x))
    for r in cands:
        m = 0
        while len(a) > 1 and _ueval(a, r) == 0:
            a = _udivmod(a, [-r, Fraction(1)])[0]
            m += 1
        if m:
            roots.append((r, m))
        if len(a) <= 1:
            break
    return roots, _umonic(a)


def _ufactor(a) -> list:
    """[(monic factor, multiplicity)] of a polynomial over Q: python-flint's fmpz_poly.factor
    when it is there (checked by multiplying back), else the squarefree parts split by their
    rational roots (a factor of degree >= 2 is then not necessarily irreducible)."""
    a = _ut(a)
    if len(a) <= 1:
        return []
    try:
        from flint import fmpz_poly
        den = 1
        for x in a:
            den = den * x.denominator // gcd(den, x.denominator)
        c, fac = fmpz_poly([int(x * den) for x in a]).factor()
        out = [(_umonic([Fraction(int(v)) for v in f.coeffs()]), int(e)) for f, e in fac]
        prod = [Fraction(1)]
        for f, e in out:
            for _ in range(e):
                prod = _umul(prod, f)
        if prod == _umonic(a):
            return sorted(out, key=lambda t: (len(t[0]), t[0]))
    except Exception:  # noqa: BLE001 -- no fmpz_poly (a pure-Python stand-in for python-flint), or another API
        pass
    out = []
    for g, i in _usquarefree(a):
        roots, rest = _rational_roots(g)
        for r, m in roots:
            out.append(([-r, Fraction(1)], i * m))
        if len(rest) > 1:
            out.append((rest, i))
    return sorted(out, key=lambda t: (len(t[0]), t[0]))


def upoly_str(a, var: str = "z") -> str:
    a = _ut(a)
    return poly_str({(i,): c for i, c in enumerate(a) if c}, z=var).replace(f"{var}0", var)


# ======================================================================================
# h = 1: local exponents, the Riemann symbol, the Yukawa coupling from the operator
# ======================================================================================

def _stirling2(n, k):
    return sum((-1) ** (k - j) * comb(k, j) * j ** n for j in range(k + 1)) // _fact(k)


def _fact(k):
    out = 1
    for i in range(2, k + 1):
        out *= i
    return out


def _theta_coefficients(L) -> list:
    """[A_0, ..., A_r]: L = sum_b A_b(z) theta^b for an operator in one variable (strip_content
    applied), each A_b a coefficient list."""
    if L.h != 1:
        raise ValueError("an operator in one variable is needed (h = 1)")
    L = L.strip_content()
    r = L.order
    A = [[] for _ in range(r + 1)]
    for (a, b), c in L.terms.items():
        Ab = A[b[0]]
        while len(Ab) <= a[0]:
            Ab.append(Fraction(0))
        Ab[a[0]] += Fraction(int(c))
    return [_ut(x) for x in A]


def _falling(k) -> list:
    """rho (rho - 1) ... (rho - k + 1) as a coefficient list."""
    out = [Fraction(1)]
    for i in range(k):
        out = _umul(out, [Fraction(-i), Fraction(1)])
    return out


def _hasse(a, j) -> list:
    """The j-th Taylor coefficient polynomial: a(x + w) = sum_j (hasse(a, j))(x) w^j."""
    return _ut([comb(i, j) * c for i, c in enumerate(a)][j:]) if j < len(a) else []


def _indicial_at_factor(A, f, m) -> list:
    """[(f_part, monic indicial polynomial with coefficients in Q[x]/(f_part))] at the roots of
    the squarefree factor f, which divides the leading coefficient A_r exactly m times."""
    r = len(A) - 1
    B = []
    for k in range(r + 1):                   # B_k = z^k sum_{b >= k} S(b, k) A_b
        s = []
        for b in range(k, r + 1):
            if A[b]:
                s = _uadd(s, A[b], _stirling2(b, k))
        B.append(_umul([Fraction(0)] * k + [Fraction(1)], s) if s else [])
    todo, out = [_umonic(f)], []
    while todo:
        g = todo.pop()
        c = []
        for k in range(r + 1):
            j = m - r + k
            c.append(_udivmod(_hasse(B[k], j), g)[1] if j >= 0 else [])
        inv, split = _uinv_mod(c[r], g)
        if split is not None:
            todo += [split, _udivmod(g, split)[0]]
            continue
        poly = [[] for _ in range(r + 1)]        # coefficients of rho^i, each in Q[x]/(g)
        for k in range(r + 1):
            if not c[k]:
                continue
            ck = _udivmod(_umul(c[k], inv), g)[1]
            for i, fc in enumerate(_falling(k)):
                if fc:
                    poly[i] = _udivmod(_uadd(poly[i], ck, fc), g)[1]
        out.append((g, poly))
    return out


def _exponents_from(poly) -> tuple:
    """(exponents with multiplicity, or None, the indicial polynomial over Q or None) for an
    indicial polynomial whose coefficients are residues mod a factor (constant residues = Q)."""
    if all(len(c) <= 1 for c in poly):
        q = _ut([c[0] if c else Fraction(0) for c in poly])
        roots, rest = _rational_roots(q)
        ex = sorted(r for r, m in roots for _ in range(m))
        return (ex if len(rest) <= 1 else None), q
    return None, None


def _point_type(ex) -> str:
    if ex is None or len(ex) != 4:
        return ""
    a, b, c, d = sorted(ex)
    if a == b == c == d:
        return "MUM"
    if b == c == a + 1 and d == a + 2:
        return "conifold"
    if a == b and c == d:
        return "K-point"
    if all(x.denominator == 1 for x in ex) and len(set(ex)) == 4:
        return "apparent?" if (b, c, d) != (a + 1, a + 2, a + 3) else "regular"
    return ""


class RiemannSymbol:
    """The local exponents of a one-parameter operator: .points is a list of dicts with
    'point' (0, 'oo', a Fraction, or None for roots of a factor of degree >= 2), 'factor' (the
    factor of the leading coefficient, a coefficient list, or None), 'multiplicity', 'exponents'
    (sorted Fractions with multiplicity, or None when they are not rational), 'indicial' (the
    indicial polynomial, a coefficient list) and 'type' (by the exponents alone: MUM,
    conifold, K-point, apparent?, regular)."""

    def __init__(self, operator, points):
        self.operator, self.points = operator, points

    def columns(self) -> list:
        out = []
        for P in self.points:
            if P["point"] == "oo":
                head = "z = oo"
            elif P["point"] is not None:
                head = f"z = {_coef_str(P['point'])}"
            else:
                head = f"{upoly_str(P['factor'])} = 0"
            ex = P["exponents"]
            body = ([_coef_str(x) for x in ex] if ex is not None else
                    [f"roots of {upoly_str(P['indicial'], 'r')}" if P["indicial"] else "?"])
            out.append((head, body, P["type"]))
        return out

    def __str__(self):
        cols = self.columns()
        rows = max(len(b) for _, b, _ in cols)
        width = [max([len(h)] + [len(x) for x in b] + [len(t)]) for h, b, t in cols]
        lines = [" | ".join(h.center(w) for (h, _, _), w in zip(cols, width))]
        lines.append("-+-".join("-" * w for w in width))
        for i in range(rows):
            lines.append(" | ".join((b[i] if i < len(b) else "").center(w)
                                    for (_, b, _), w in zip(cols, width)))
        lines.append(" | ".join(t.center(w) for (_, _, t), w in zip(cols, width)))
        return "\n".join(lines)

    def __repr__(self):
        return f"<RiemannSymbol: {len(self.points)} singular points>"


def parse_one_parameter(s: str) -> PFOperator:
    """A one-parameter operator from text: theta (or θ, or D) and z (or x) without indices, as
    the operator lists write them ('theta^4 - 5*z*(5*theta+1)*(5*theta+2)*(5*theta+3)*(5*theta+4)'),
    or the indexed spellings of PFOperator.from_string (theta0/z0 or theta1/z1)."""
    import re
    if re.search(r"(theta|θ|z)\d", s):
        base = 0 if re.search(r"(theta|θ|z)0", s) else 1
        return PFOperator.from_string(s, 1, index_base=base)
    t = re.sub(r"\\?theta(?!\d)|θ(?!\d)|\bD\b", "theta0", s)
    t = re.sub(r"\b[zx]\b", "z0", t)
    return PFOperator.from_string(t, 1, index_base=0)


def _one_parameter_operator(obj) -> PFOperator:
    if isinstance(obj, PFOperator):
        return obj
    if isinstance(obj, str):
        return parse_one_parameter(obj)
    if isinstance(obj, PFIdeal):
        if obj.h != 1:
            raise ValueError(f"h = {obj.h}: the Riemann symbol is computed for one parameter")
        ops = [g for g in _ideal_operators(obj) if g.order >= 1]
        if not ops:
            raise ValueError("the ideal has no operator")
        return min(ops, key=lambda g: (g.order, g.z_degree, len(g)))
    raise TypeError("pass a PFOperator, a PFIdeal with h = 1, or an operator string")


def riemann_symbol(obj) -> RiemannSymbol:
    """The Riemann symbol of a one-parameter operator L = sum_b A_b(z) theta^b (a PFOperator, a
    string such as 'theta^4 - 5*z*(5*theta+1)*...' in z/theta or z0/theta0, or a solve() result
    with h = 1, whose operator of least order is used): the local exponents at z = 0 (roots of
    A(0, theta)), at the roots of each factor of A_r (the leading coefficient, r the order;
    the exponents are those of the indicial equation in Q[x]/(f)) and at infinity (rho with
    P_top(-rho) = 0, P_top the theta-polynomial of the highest power of z)."""
    L = _one_parameter_operator(obj).strip_content()
    A = _theta_coefficients(L)
    r = len(A) - 1
    pts = []
    P0 = _ut([A[b][0] if A[b] else 0 for b in range(r + 1)])
    ex0, _ = _exponents_from([[c] if c else [] for c in P0])
    pts.append({"point": Fraction(0), "factor": None, "multiplicity": None, "exponents": ex0,
                "indicial": _umonic(P0), "type": _point_type(ex0)})
    for f, m in _ufactor(A[r]):
        if len(f) == 2 and f[0] == 0:
            continue                             # z itself: the point 0, done above
        for g, poly in _indicial_at_factor(A, f, m):
            ex, q = _exponents_from(poly)
            pt = -g[0] / g[1] if len(g) == 2 else None
            pts.append({"point": pt, "factor": g, "multiplicity": m, "exponents": ex,
                        "indicial": q, "type": _point_type(ex)})
    top = max(len(Ab) for Ab in A) - 1
    Pt = _ut([A[b][top] if len(A[b]) > top else 0 for b in range(r + 1)])
    Pinf = _ut([c * (-1) ** i for i, c in enumerate(Pt)])          # P_top(-rho)
    exi, _ = _exponents_from([[c] if c else [] for c in Pinf])
    pts.append({"point": "oo", "factor": None, "multiplicity": None, "exponents": exi,
                "indicial": _umonic(Pinf), "type": _point_type(exi)})
    return RiemannSymbol(L, pts)


# ======================================================================================
# the Yukawa couplings as rational functions
# ======================================================================================

class Yukawa:
    """K_ijk = P_ijk / Q_ijk with Q_ijk = prod_l Delta_l^{e_ijk,l} over the discriminant
    components Delta_l (Delta_l(0) = 1), in the chart .charges, K(0) = kappa.

    .couplings {(i,j,k): RationalFunction} (i <= j <= k; Y[i, j, k] in any order), .components,
    .exponents {(i,j,k): exponent tuple} (the pole order along each component; negative: a zero,
    as at an apparent singularity), .numerators, .denominator (the least common one),
    .verified_to (the series of P/Q agree with the Frobenius series through this total degree,
    or None for the exact one-parameter route), .checks {name: bool or None} ('ode' -- theta K =
    -(A_3/2A_4) K exactly, one parameter; 'symbols' -- every order-2 and order-3 operator's
    symbol annihilates the cubic exactly, sum_b c_b(z) K_{t+b} = 0; 'pde' -- the first-order
    system the ideal implies, at random points modulo a prime, see _pde_check; None: not run),
    .method."""

    def __init__(self, charges, kappa, components, exponents, numerators, *, verified_to=None,
                 checks=None, method="", h=None):
        self.charges, self.kappa = charges, kappa
        self.components, self.exponents, self.numerators = components, exponents, numerators
        self.verified_to, self.checks, self.method = verified_to, dict(checks or {}), method
        self.h = h if h is not None else len(charges)

    def _den(self, e) -> dict:
        D = {(0,) * self.h: Fraction(1)}
        for P, k in zip(self.components, e):
            if k > 0:
                D = _pmul(D, _ppow(P, k, self.h))
        return D

    def _num_factor(self, e) -> dict:
        N = {(0,) * self.h: Fraction(1)}
        for P, k in zip(self.components, e):
            if k < 0:
                N = _pmul(N, _ppow(P, -k, self.h))
        return N

    @property
    def couplings(self) -> dict:
        out = {}
        for key, P in self.numerators.items():
            e = self.exponents[key]
            out[key] = RationalFunction(_pmul(P, self._num_factor(e)), self._den(e), self.h)
        return out

    def __getitem__(self, key):
        return self.couplings[tuple(sorted(key))]

    @property
    def lcm_exponents(self) -> tuple:
        s = len(self.components)
        return tuple(max([0] + [self.exponents[k][l] for k in self.exponents]) for l in range(s))

    @property
    def denominator(self) -> dict:
        return self._den(self.lcm_exponents)

    def common(self) -> tuple:
        """(the least common denominator, {(i,j,k): numerator over it})."""
        E = self.lcm_exponents
        out = {}
        for key, P in self.numerators.items():
            e = self.exponents[key]
            d = tuple(a - b for a, b in zip(E, e))           # >= 0 where e > 0; E - e otherwise
            out[key] = _pmul(P, self._den(d))
        return self._den(E), out

    def __str__(self):
        lines = [f"Yukawa couplings K_ijk = <Pi, theta_i theta_j theta_k Pi>, K(0) = kappa ({self.method})"]
        for l, P in enumerate(self.components):
            lines.append(f"  D{l} = {poly_str(P)}")
        for key, f in sorted(self.couplings.items()):
            e = self.exponents[key]
            den = " ".join(f"D{l}" + (f"^{k}" if k != 1 else "") for l, k in enumerate(e) if k > 0)
            fac = " ".join(f"D{l}" + (f"^{-k}" if k != -1 else "") for l, k in enumerate(e) if k < 0)
            num = poly_str(self.numerators[key])
            if fac:
                num = f"({num}) {fac}"
            lines.append(f"  K{''.join(map(str, key))} = " + (f"({num}) / ({den})" if den else num))
        if self.verified_to is not None:
            lines.append(f"  series agree through total degree {self.verified_to}")
        for k, v in self.checks.items():
            lines.append(f"  exact check '{k}': {'passed' if v else 'FAILED' if v is False else 'not run'}")
        return "\n".join(lines)

    def __repr__(self):
        return f"<Yukawa h={self.h}: {len(self.numerators)} couplings, {len(self.components)} components>"


def _normalized_component(P, h) -> dict | None:
    """P / P(0) (None if P(0) = 0: a component through z = 0 is not a pole of K, which is a
    power series there)."""
    P = {tuple(e): _q(c) for e, c in P.items()}
    c0 = P.get((0,) * h, 0)
    if not c0:
        return None
    return {e: c / c0 for e, c in P.items()}


def yukawa_from_operator(L, kappa=None) -> Yukawa:
    """The Yukawa coupling of a one-parameter operator of order 4, exactly: theta K =
    -(A_3 / 2 A_4) K with K(0) = kappa (default 1), so K = kappa prod_f (f / f(0))^{-e_f} over the
    factors f of A_4 with e_f = (6 - sum of the local exponents at a root of f) / 2 (a conifold
    0,1,1,2: a simple pole; an apparent singularity 0,1,3,4: a simple zero), checked by
    substituting into the equation (checks['ode'])."""
    L = _one_parameter_operator(L).strip_content()
    A = _theta_coefficients(L)
    if len(A) != 5:
        raise ValueError(f"an operator of order 4 is needed (this one has order {len(A) - 1})")
    RS = riemann_symbol(L)
    comps, exps = [], []
    for P in RS.points:
        f = P["factor"]
        if f is None:
            continue
        ex = P["exponents"]
        if ex is not None:
            e = Fraction(6 - sum(ex), 2)
        elif P["multiplicity"] == 1:
            # residue of -A_3 / (2 A_4) at a root xi, over xi: -A_3(xi) / (2 xi A_4'(xi)) in Q[x]/(f)
            num = _udivmod([-x for x in A[3]], f)[1]
            den = _udivmod(_umul([Fraction(0), Fraction(2)], _uderiv(A[4])), f)[1]
            inv, split = _uinv_mod(den, f)
            r = None if split is not None else _udivmod(_umul(num, inv), f)[1]
            if r is None or len(r) > 1:
                raise ValueError(f"the Yukawa coupling is not rational at the roots of {upoly_str(f)}")
            e = -(r[0] if r else Fraction(0))
        else:
            raise ValueError(f"no rational local exponents at the roots of {upoly_str(f)}")
        if e.denominator != 1:
            raise ValueError(f"the Yukawa coupling is not rational: exponent {e} at {upoly_str(f)}")
        g = _normalized_component({(i,): c for i, c in enumerate(f) if c}, 1)
        if g is None:
            continue
        comps.append(g)
        exps.append(int(e))
    kap = Fraction(1) if kappa is None else _q(kappa if not isinstance(kappa, dict) else
                                               next(iter(kappa.values())))
    how = "the operator's equation theta K = -(A_3/2A_4) K"
    if kappa is None:
        how += "; kappa not given, so K(0) = 1"
    Y = Yukawa([], {(0, 0, 0): kap}, comps, {(0, 0, 0): tuple(exps)}, {(0, 0, 0): {(0,): kap}},
               checks={}, method=how, h=1)
    # exact check: 2 A_4 theta K + A_3 K = 0, i.e. 2 A_4 sum_f (-e_f) theta f / f + A_3 = 0
    # multiplied by prod f
    prod = [Fraction(1)]
    for g in comps:
        prod = _umul(prod, [g.get((i,), 0) for i in range(_pdeg(g) + 1)])
    lhs = _umul(A[3], prod)
    for l, g in enumerate(comps):
        gl = [g.get((i,), 0) for i in range(_pdeg(g) + 1)]
        others = [Fraction(1)]
        for m, g2 in enumerate(comps):
            if m != l:
                others = _umul(others, [g2.get((i,), 0) for i in range(_pdeg(g2) + 1)])
        theta_g = [i * c for i, c in enumerate(gl)]
        lhs = _uadd(lhs, _umul(_umul([2 * -Fraction(exps[l])], A[4]), _umul(theta_g, others)))
    Y.checks["ode"] = not lhs
    return Y


def _series_product_mod(P, S, D, p) -> dict:
    """(P S) mod p truncated at total degree D (P a polynomial mod p, S a series {n: residue})."""
    out = {}
    for e, a in P.items():
        de = sum(e)
        for n, b in S.items():
            if de + sum(n) > D:
                continue
            m = tuple(x + y for x, y in zip(e, n))
            out[m] = (out.get(m, 0) + a * b) % p
    return {m: v for m, v in out.items() if v}


def _den_mod(comps, e, h, p) -> dict:
    D = {(0,) * h: 1}
    for P, k in zip(comps, e):
        for _ in range(k):
            D = {m: v % p for m, v in _pmul(D, P).items()}
            D = {m: v for m, v in D.items() if v}
    return D


def _symbol_check(Y, ops) -> bool | None:
    """sum_b c_b(z) K_{t+b} = 0 (order 2, every t) and sum_b c_b(z) K_b = 0 (order 3), exactly;
    None when there is no operator of order 2 or 3 to check with."""
    h = Y.h
    _, nums = Y.common()
    if not any(g.order in (2, 3) for g in ops):
        return None

    def K(idx):
        return nums.get(tuple(sorted(idx)), {})
    for g in ops:
        k = g.order
        if k not in (2, 3):
            continue
        sym = {}
        for (a, b), c in g.terms.items():
            if sum(b) == k:
                sym.setdefault(b, {})[a] = Fraction(int(c))
        idx_of = {b: [i for i in range(h) for _ in range(b[i])] for b in sym}
        if k == 3:
            acc = {}
            for b, cz in sym.items():
                acc = _padd(acc, _pmul(cz, K(idx_of[b])))
            if acc:
                return False
        else:
            for t in range(h):
                acc = {}
                for b, cz in sym.items():
                    acc = _padd(acc, _pmul(cz, K([t] + idx_of[b])))
                if acc:
                    return False
    return True


def _pde_check(Y, ops, trials: int = 3, seed: int = 1) -> bool | None:
    """The closed forms against the first-order system the ideal implies, at random points z0
    modulo a 61-bit prime.  With the normal forms modulo I_<=4 (the span of theta^c g over the
    generators g of order <= 4 -- all of I_<=4 by Theorem 'cz'): every cubic theta^b is
    r_b theta^m + (terms that pair to zero with Pi), so K_b = r_b K_m for the one standard cubic
    theta^m; and differentiating <Pi, theta^3 Pi> = K and <theta_a Pi, theta^2 Pi> = -K gives
    theta_a K_bcd + theta_b K_acd + theta_c K_abd + theta_d K_abc = 2 <Pi, theta_a theta_b theta_c
    theta_d Pi> = 2 q_abcd K_m, q the theta^m-coefficient of the quartic's normal form.  When the
    derivatives theta_x K_m in these equations have rank h (checked at z0), the system fixes K up
    to a constant, which the series fix.  True if every identity holds at every point; None when
    there is nothing to check (h = 1, no operator of order 2 or 3, or the points were special)."""
    h = Y.h
    gens = [g for g in ops if g.order in (2, 3, 4)]       # order 4: a GKZ seed the basis needs
    if h < 2 or not any(g.order in (2, 3) for g in gens):
        return None
    mons = sorted(exponents_upto(h, 4), key=lambda e: (-sum(e), tuple(-x for x in e)))
    col = {m: i for i, m in enumerate(mons)}
    prods = [g.theta_power_mul(c) for g in gens for c in exponents_upto(h, 4 - g.order)]
    Qd, nums = Y.common()
    p = _primes(2)[1]
    rng = random.Random(seed)
    cubics = list(itertools.combinations_with_replacement(range(h), 3))

    def mono(idx):
        e = [0] * h
        for i in idx:
            e[i] += 1
        return tuple(e)

    def ev(P, z0):
        s = 0
        for e, c in P.items():
            c = _q(c)
            t = c.numerator * pow(c.denominator, -1, p) % p
            for x, k in zip(z0, e):
                if k:
                    t = t * pow(x, k, p) % p
            s += t
        return s % p

    def ev_theta(P, x, z0):
        return ev({e: c * e[x] for e, c in P.items() if e[x]}, z0)
    done = 0
    for _ in range(4 * trials):
        if done == trials:
            break
        z0 = [rng.randrange(2, p) for _ in range(h)]
        q0 = ev(Qd, z0)
        if not q0:
            continue
        rows = []
        for op in prods:
            row = [0] * len(mons)
            for (a, b), c in op.terms.items():
                v = int(c) % p
                for x, k in zip(z0, a):
                    if k:
                        v = v * pow(x, k, p) % p
                row[col[b]] = (row[col[b]] + v) % p
            rows.append(row)
        piv, R = _la.rref_mod_p(rows, len(mons), p)
        free = [j for j in range(len(mons)) if j not in set(piv)]
        if sorted(sum(mons[j]) for j in free) != [0] + [1] * h + [2] * h + [3]:
            continue                             # a special point (or kappa degenerate)
        ms = next(j for j in free if sum(mons[j]) == 3)
        nf = {mons[ms]: 1}
        for c, row in zip(piv, R):
            nf[mons[c]] = (-row[ms]) % p
        iq = pow(q0, -1, p)
        Kv = {b: ev(nums[b], z0) * iq % p for b in cubics}
        dQ = [ev_theta(Qd, x, z0) for x in range(h)]
        dK = {(x, b): (ev_theta(nums[b], x, z0) * q0 - ev(nums[b], z0) * dQ[x]) * iq * iq % p
              for x in range(h) for b in cubics}
        Km = Kv[tuple(i for i in range(h) for _ in range(mons[ms][i]))]
        for b in cubics:                         # K_b = r_b K_m
            if (Kv[b] - nf[mono(b)] * Km) % p:
                return False
        rank_rows = []
        for quad in itertools.combinations_with_replacement(range(h), 4):
            lhs = 0
            v = [0] * h
            for i in range(4):
                rest = tuple(sorted(quad[:i] + quad[i + 1:]))
                lhs += dK[(quad[i], rest)]
                v[quad[i]] += nf[mono(rest)]
            if (lhs - 2 * nf[mono(quad)] * Km) % p:
                return False
            rank_rows.append([x % p for x in v])
        if _la.rank_mod_p(rank_rows, h, p) < h:
            return None                          # the system does not fix K: nothing proven
        done += 1
    return True if done == trials else None


def yukawa_couplings(obj=None, *, charges=None, kappa=None, negative=None, components=None,
                     extra_degree: int = 2, margin: int = 3, max_pole: int = 2,
                     max_degree: int = 40, operator: bool = True, max_unknowns: int = 1500) -> Yukawa:
    """The Yukawa couplings K_ijk(z) as rational functions, K(0) = kappa.

    One parameter with an operator of order 4 at hand (a solve() result with h = 1): exactly,
    from the operator (yukawa_from_operator; operator=False uses the series route instead).
    Otherwise: the Frobenius series modulo a prime to total degree D, divided by the candidate
    denominators prod_l Delta_l^{e_l} -- the discriminant components (discriminant_locus, or
    components=) that do not pass through z = 0 -- with e_l <= max_pole, the least e for each
    coupling such that the product terminates (degree <= deg Q + extra_degree, zero for `margin`
    degrees beyond); the numerators are then lifted from residues to Q and checked modulo a
    fresh prime, and the symbols of the order-2 and order-3 operators (when obj is a solve()
    result) are checked to annihilate the cubic exactly.  D = deg Q + extra_degree + margin;
    a model whose denominators would need D > max_degree is not reconstructed (ValueError)."""
    Q, kappa, negative, ops = _chart_data(obj, charges, kappa, negative)
    h = len(Q)
    if h == 1 and ops and operator:
        L = min((g for g in ops if g.order >= 1), key=lambda g: (g.order, g.z_degree, len(g)))
        if L.order == 4:
            Y = yukawa_from_operator(L, kappa)
            Y.charges = Q
            return Y
    if kappa is None:
        raise ValueError("the Yukawa couplings need kappa (the triple intersection numbers in the "
                         "basis dual to the chart): pass kappa=")
    if components is None:
        components = discriminant_locus(charges=Q, negative=negative,
                                        max_unknowns=max_unknowns).polynomials
    comps = [c for c in (_normalized_component(P, h) for P in components) if c is not None]
    s = len(comps)
    degs = [_pdeg(P) for P in comps]
    words = _triples(h)
    primes = _primes(8)
    found = None
    p = primes[0]
    cmod = [_pmod(P, p) for P in comps]
    for emax in range(1, max_pole + 1):
        dq = emax * sum(degs)
        D = dq + extra_degree + margin
        if D > max_degree:
            break
        S = _pairings_mod(Q, kappa, negative, D, p, words)
        # a tail could hide in a gap of the series' degrees (thin supports): the window beyond
        # the numerator's degree must be longer than the longest gap
        present = sorted({sum(m) for w in words for m in S[w]})
        gap = max((b - a for a, b in zip(present, present[1:])), default=1)
        if gap >= margin:
            margin = gap + 1
            D = dq + extra_degree + margin
            if D > max_degree:
                break
            S = _pairings_mod(Q, kappa, negative, D, p, words)

        def terminates(word, e, S=S, cmod=cmod, p=p, D=D):
            Dm = _den_mod(cmod, e, h, p)
            bound = sum(k * d for k, d in zip(e, degs)) + extra_degree
            prod = _series_product_mod(Dm, S[word], D, p)
            return all(sum(m) <= bound for m in prod)
        best = {}
        for w in words:
            e = [emax] * s
            if not terminates(w, tuple(e)):
                break
            for l in range(s):
                while e[l] > 0 and terminates(w, tuple(e[:l] + [e[l] - 1] + e[l + 1:])):
                    e[l] -= 1
            best[w] = tuple(e)
        else:
            found = (D, best)
            break
    if found is None:
        raise ValueError(f"the Yukawa couplings did not reconstruct with the denominators "
                         f"{[poly_str(P) for P in comps]} to the power <= {max_pole} within total "
                         f"degree {max_degree}: a component may be missing (raise max_unknowns of "
                         f"discriminant_locus) or a pole be of higher order (raise max_pole)")
    D, best = found
    results, prev, rec = {}, None, None
    for p in primes:
        S = _pairings_mod(Q, kappa, negative, D, p, words)
        cmod = [_pmod(P, p) for P in comps]
        res = {}
        for w in words:
            bound = sum(k * d for k, d in zip(best[w], degs)) + extra_degree
            prod = _series_product_mod(_den_mod(cmod, best[w], h, p), S[w], D, p)
            if any(sum(m) > bound for m in prod):
                raise RuntimeError(f"the reconstruction of K{w} does not terminate modulo {p}")
            res.update({(w, m): v for m, v in prod.items()})
        results[p] = res
        rec = _crt_rationals(results, lambda d: d.keys())
        if rec is not None and rec == prev:
            break
        prev = rec
    else:
        raise RuntimeError("the numerators did not reconstruct")
    nums = {w: {} for w in words}
    for (w, m), v in rec.items():
        nums[w][m] = v
    # the closed forms against the series modulo a fresh prime, `margin` degrees further
    Dv = D + margin
    pv = _primes(len(primes) + 1)[-1]
    Sv = _pairings_mod(Q, kappa, negative, Dv, pv, words)
    cv = [_pmod(P, pv) for P in comps]
    for w in words:
        lhs = _series_product_mod(_den_mod(cv, best[w], h, pv), Sv[w], Dv, pv)
        if lhs != _pmod(nums[w], pv):
            raise RuntimeError(f"K{w}: the reconstructed numerator fails modulo a fresh prime "
                               f"through degree {Dv}")
    comps_q = [{e: _q(c) for e, c in P.items()} for P in comps]
    Y = Yukawa(Q, kappa, comps_q, best, nums, verified_to=Dv,
               method="Frobenius series, denominators from the discriminant", h=h)
    if ops:
        Y.checks["symbols"] = _symbol_check(Y, ops)
        Y.checks["pde"] = _pde_check(Y, ops)
    return Y


# ======================================================================================
# the mirror map and the genus-0 Gopakumar-Vafa invariants
# ======================================================================================

def _s_mul(f, g, D, p) -> dict:
    """f g mod p, truncated at total degree D (series as {exponent: residue})."""
    out = {}
    for e, a in f.items():
        de = sum(e)
        for n, b in g.items():
            if de + sum(n) > D:
                continue
            m = tuple(x + y for x, y in zip(e, n))
            out[m] = (out.get(m, 0) + a * b) % p
    return {m: v for m, v in out.items() if v}


def _s_inv(f, D, p, h) -> dict:
    """1 / f mod p to total degree D (f(0) invertible)."""
    z0 = (0,) * h
    inv0 = pow(f[z0], -1, p)
    out = {z0: inv0}
    for N in exponents_upto(h, D):
        if not any(N):
            continue
        s = 0
        for e, a in f.items():
            if any(e):
                m = tuple(x - y for x, y in zip(N, e))
                if min(m) >= 0 and m in out:
                    s += a * out[m]
        if s % p:
            out[N] = (-s * inv0) % p
    return out


def _s_exp(f, D, p, h) -> dict:
    """exp(f) mod p to total degree D (f(0) = 0, D < p)."""
    z0 = (0,) * h
    out, term = {z0: 1}, {z0: 1}
    for k in range(1, D + 1):
        inv = pow(k, -1, p)
        term = {m: v * inv % p for m, v in _s_mul(term, f, D, p).items()}
        if not term:
            break
        for m, v in term.items():
            out[m] = (out.get(m, 0) + v) % p
    return {m: v for m, v in out.items() if v}


def _s_compose(f, zq, D, p, h) -> dict:
    """f(z(q)) mod p to total degree D, z_a(q) = zq[a] with zq[a](0) = 0."""
    z0 = (0,) * h
    top = max((max(e) for e in f), default=0)
    pw = [[{z0: 1}] for _ in range(h)]
    for a in range(h):
        for _ in range(top):
            pw[a].append(_s_mul(pw[a][-1], zq[a], D, p))
    out = {}
    for e, c in f.items():
        t = {z0: c}
        for a in range(h):
            if e[a]:
                t = _s_mul(t, pw[a][e[a]], D, p)
        for m, v in t.items():
            out[m] = (out.get(m, 0) + v) % p
    return {m: v for m, v in out.items() if v}


def _flat_yukawa_mod(Q, kappa, negative, D, p) -> dict:
    """{a: C_aaa(q) mod p} to total degree D: the Yukawa couplings in the flat coordinates
    t_a = log q_a of the mirror map, in the gauge varpi_0 = 1."""
    h = len(Q)
    coef, _ = _frobenius_coefficients(Q, kappa, negative, D, p)
    w0 = {n: u[0] for n, u in coef.items() if u[0]}
    inv_w0 = _s_inv(w0, D, p, h)
    # z^J Psi: the coefficient of J_a is varpi_0 log z_a + Psi_1,a, so t_a = log z_a + g_a(z)
    g = [_s_mul({n: u[1 + a] for n, u in coef.items() if u[1 + a]}, inv_w0, D, p) for a in range(h)]
    E = _units(h)
    zq = [{E[a]: 1} for a in range(h)]
    for _ in range(D + 1):                       # z_a = q_a exp(-g_a(z(q))): a degree a step
        zq = [_s_mul({E[a]: 1}, _s_exp({m: (-v) % p for m, v in _s_compose(g[a], zq, D, p, h).items()},
                                       D, p, h), D, p) for a in range(h)]
    G = [_s_compose(g[a], zq, D, p, h) for a in range(h)]
    M = [[None] * h for _ in range(h)]           # M_ia = d log z_i / d t_a = delta_ia - theta_a G_i
    for i in range(h):
        for a in range(h):
            t = {m: (-v * m[a]) % p for m, v in G[i].items() if m[a]}
            if i == a:
                t[(0,) * h] = (t.get((0,) * h, 0) + 1) % p
            M[i][a] = {m: v for m, v in t.items() if v}
    S = _pairings_mod(Q, kappa, negative, D, p, _triples(h))
    Kq = {w: _s_compose(S[w], zq, D, p, h) for w in S}
    w0q = _s_compose(w0, zq, D, p, h)
    pref = _s_inv(_s_mul(w0q, w0q, D, p), D, p, h)
    C = {}
    for a in range(h):
        acc = {}
        for i, j, k in itertools.product(range(h), repeat=3):
            t = _s_mul(_s_mul(_s_mul(M[i][a], M[j][a], D, p), M[k][a], D, p),
                       Kq[tuple(sorted((i, j, k)))], D, p)
            for m, v in t.items():
                acc[m] = (acc.get(m, 0) + v) % p
        C[a] = _s_mul({m: v for m, v in acc.items() if v}, pref, D, p)
    return C


def gv_invariants(obj=None, *, charges=None, kappa=None, negative=None, degree: int = 4,
                  max_primes: int = 64) -> dict:
    """The genus-0 Gopakumar-Vafa invariants n_d of the mirror, for curve classes d = sum d_a
    C^(a) (C^(a) the rows of the chart, dual to the J_a) with 0 < |d| <= degree, from the Yukawa
    couplings in flat coordinates: the mirror map t_a = log z_a + Psi_1,a / varpi_0 (the J_a
    coefficient of z^J Psi), q_a = e^{t_a}, C_aaa(q) = varpi_0^-2 sum K_ijk M_ia M_ja M_ka with
    M_ia = d log z_i / d t_a, and C_abc = kappa_abc + sum_d n_d d_a d_b d_c q^d / (1 - q^d).
    Exact: modulo primes until the reconstruction repeats.  {d: n_d} with zeros omitted (ints;
    a Fraction would mean that kappa or the chart is wrong)."""
    Q, kappa, negative, _ = _chart_data(obj, charges, kappa, negative)
    if kappa is None:
        raise ValueError("the instanton numbers need kappa: pass kappa=")
    h = len(Q)
    results, prev, rec = {}, None, None
    for p in _primes(max_primes):
        C = _flat_yukawa_mod(Q, kappa, negative, degree, p)
        results[p] = {(a, m): v for a, d in C.items() for m, v in d.items()}
        rec = _crt_rationals(results, lambda d: d.keys())
        if rec is not None and rec == prev:
            break
        prev = rec
    else:
        raise RuntimeError(f"the flat Yukawa couplings did not reconstruct with {max_primes} primes")
    n = {}
    for d in sorted(exponents_upto(h, degree), key=sum):
        if not any(d):
            continue
        a = next(i for i in range(h) if d[i])
        c = rec.get((a, d), Fraction(0))
        g = 0
        for x in d:
            g = gcd(g, x)
        for k in range(2, g + 1):                # multiple covers: d = k d'
            if g % k == 0:
                dk = tuple(x // k for x in d)
                c -= n.get(dk, 0) * Fraction(d[a] // k) ** 3
        v = c / Fraction(d[a]) ** 3
        n[d] = int(v) if v.denominator == 1 else v
    return {d: v for d, v in n.items() if v}


def cygv_input(obj=None, *, charges=None, kappa=None, negative=None) -> dict:
    """The arguments of cygv's compute_gv (generators, grading_vector, q, intnums) for the same
    curve classes as gv_invariants: q the chart's rows without the origin column (cygv adds the
    anticanonical hypersurface), generators the unit vectors (the chart's orthant, which contains
    the Mori cone at a MUM point), grading_vector all ones (so cygv's max_deg is gv_invariants'
    degree), intnums kappa in the basis dual to the rows.  Hypersurfaces only (a complete
    intersection needs cygv's nefpart).  Then

        args = analysis.cygv_input(I, kappa=kappa)
        theirs = dict(cygv.compute_gv(args["generators"], args["grading_vector"], args["q"],
                                      args["intnums"], max_deg=D))
        analysis.compare_gv(analysis.gv_invariants(I, kappa=kappa, degree=D), theirs)"""
    Q, kappa, negative, _ = _chart_data(obj, charges, kappa, negative)
    if kappa is None:
        raise ValueError("cygv needs the intersection numbers: pass kappa=")
    if tuple(negative) != (0,):
        raise ValueError("cygv_input handles hypersurfaces only: a complete intersection needs "
                         "cygv's nefpart")
    h = len(Q)
    intnums = {}
    for k, v in kappa.items():
        v = Fraction(v)
        if v:
            intnums[tuple(sorted(int(i) for i in k))] = int(v) if v.denominator == 1 else v
    return {"generators": [[int(a == b) for b in range(h)] for a in range(h)],
            "grading_vector": [1] * h,
            "q": [list(r[1:]) for r in Q],
            "intnums": intnums}


def compare_gv(ours, theirs) -> dict:
    """Two lists of GV invariants {class: n} (zeros ignored): 'both' (classes in both),
    'agree' (of these, with equal invariants), 'differ' [(class, ours, theirs)], 'only_ours'
    and 'only_theirs' [(class, n)] -- classes one side has and the other does not, expected when
    the two were truncated differently (another grading vector or degree)."""
    a = {tuple(int(x) for x in d): v for d, v in ours.items() if v}
    b = {tuple(int(x) for x in d): v for d, v in theirs.items() if v}
    both = sorted(set(a) & set(b), key=lambda d: (sum(d), d))
    differ = [(d, a[d], b[d]) for d in both if Fraction(a[d]) != Fraction(b[d])]
    return {"both": len(both), "agree": len(both) - len(differ), "differ": differ,
            "only_ours": sorted(((d, a[d]) for d in set(a) - set(b)), key=lambda t: (sum(t[0]), t[0])),
            "only_theirs": sorted(((d, b[d]) for d in set(b) - set(a)), key=lambda t: (sum(t[0]), t[0]))}


def gv_from_operator(L, kappa=1, degree: int = 6) -> dict:
    """Genus-0 instanton numbers of a one-parameter operator of order 4 with a point of maximal
    unipotent monodromy at z = 0 (P_0(theta) = c theta^4), as the operator lists give them: the
    Frobenius solutions y_0 = sum a_n(0) z^n and y_1 = y_0 log z + sum a_n'(0) z^n from the
    recursion P_0(n + rho) a_n(rho) = -sum_k P_k(n - k + rho) a_{n-k}(rho) (to first order in
    rho), the mirror map q = z exp(sum a_n'(0) z^n / y_0), the Yukawa coupling K(z) of
    yukawa_from_operator (K(0) = kappa), and C(q) = K / y_0^2 (d log z / d log q)^3 =
    kappa + sum_d n_d d^3 q^d / (1 - q^d).  {d: n_d}, exact (Fractions where they are not
    integers -- with kappa = 1 the numbers are n_d / kappa)."""
    L = _one_parameter_operator(L).strip_content()
    P = {}                                       # z-degree -> theta-polynomial (coefficient list)
    for (a, b), c in L.terms.items():
        Pa = P.setdefault(a[0], [])
        while len(Pa) <= b[0]:
            Pa.append(Fraction(0))
        Pa[b[0]] += Fraction(int(c))
    P0 = _ut(P.get(0, []))
    if len(P0) != 5 or any(P0[:4]):
        raise ValueError("z = 0 is not a point of maximal unipotent monodromy: P_0(theta) must be "
                         "c theta^4")
    top = max(P)
    D = int(degree)

    def at(poly, x):                             # poly(x + rho) mod rho^2: (value, derivative)
        v = d = Fraction(0)
        for i, c in enumerate(poly):
            if c:
                v += c * Fraction(x) ** i
                if i:
                    d += c * i * Fraction(x) ** (i - 1)
        return v, d
    a = [(Fraction(1), Fraction(0))]             # a_n(rho) = a_n(0) + rho a_n'(0)
    for n in range(1, D + 1):
        s0 = s1 = Fraction(0)
        for k in range(1, min(n, top) + 1):
            if k not in P:
                continue
            v, d = at(P[k], n - k)
            b0, b1 = a[n - k]
            s0 += v * b0
            s1 += v * b1 + d * b0
        v, d = at(P0, n)                         # P_0(n + rho) = v + d rho, v != 0 for n >= 1
        a0 = -s0 / v
        a.append((a0, (-s1 - d * a0) / v))
    y0 = {(n,): a[n][0] for n in range(D + 1) if a[n][0]}
    g = _pmul({(n,): a[n][1] for n in range(D + 1) if a[n][1]}, RationalFunction(
        {(0,): 1}, y0, 1).series(D), D)          # t = log z + g(z)
    # z(q) = q exp(-g(z(q))): fixed point, one degree a step
    zq = {(1,): Fraction(1)}
    for _ in range(D + 1):
        gq = _q_compose(g, zq, D)
        zq = _pmul({(1,): Fraction(1)}, _q_exp({m: -v for m, v in gq.items()}, D), D)
    G = _q_compose(g, zq, D)
    M = _padd({(0,): Fraction(1)}, {m: -v * m[0] for m, v in G.items()})     # d log z / d log q
    Y = yukawa_from_operator(L, kappa)
    K = Y[0, 0, 0].series(D)
    Kq, y0q = _q_compose(K, zq, D), _q_compose(y0, zq, D)
    C = _pmul(_pmul(Kq, _pmul(M, _pmul(M, M, D), D), D),
              RationalFunction({(0,): 1}, _pmul(y0q, y0q, D), 1).series(D), D)
    n = {}
    for d in range(1, D + 1):
        c = C.get((d,), Fraction(0))
        for k in range(2, d + 1):
            if d % k == 0:
                c -= n.get(d // k, 0) * Fraction(d // k) ** 3
        v = c / Fraction(d) ** 3
        n[d] = int(v) if v.denominator == 1 else v
    return {(d,): v for d, v in n.items() if v}


def _q_compose(f, zq, D) -> dict:
    """f(z(q)) over Q to degree D, one variable."""
    out, pw = {}, {(0,): Fraction(1)}
    for e in range(0, max((m[0] for m in f), default=0) + 1):
        if e:
            pw = _pmul(pw, zq, D)
        c = f.get((e,))
        if c:
            out = _padd(out, pw, c)
    return {m: v for m, v in out.items() if sum(m) <= D}


def _q_exp(f, D) -> dict:
    out, term = {(0,): Fraction(1)}, {(0,): Fraction(1)}
    for k in range(1, D + 1):
        term = {m: v / k for m, v in _pmul(term, f, D).items()}
        if not term:
            break
        out = _padd(out, term)
    return out


def report(obj, *, kappa=None, yukawa: bool = True, max_unknowns: int = 1500) -> str:
    """Everything above for a solve() result, as text: the discriminant components, the Riemann
    symbol (h = 1), and the Yukawa couplings (when kappa is known, or h = 1); a part that cannot
    be computed says why instead."""
    out = []
    Q = obj.setup.get("charges") or obj.charges
    out.append(f"chart (origin column first): {[list(r) for r in Q]}")
    try:
        out.append("discriminant components:\n" + str(discriminant_locus(obj, max_unknowns=max_unknowns)))
    except Exception as exc:  # noqa: BLE001 -- a report, not a computation to stop
        out.append(f"discriminant: not computed ({exc})")
    if obj.h == 1:
        try:
            out.append("Riemann symbol:\n" + str(riemann_symbol(obj)))
        except Exception as exc:  # noqa: BLE001
            out.append(f"Riemann symbol: not computed ({exc})")
    if yukawa:
        try:
            out.append(str(yukawa_couplings(obj, kappa=kappa, max_unknowns=max_unknowns)))
        except Exception as exc:  # noqa: BLE001
            out.append(f"Yukawa couplings: not computed ({exc})")
        kap = kappa if kappa is not None else obj.setup.get("kappa")
        if kap is None and obj.h == 1:
            kap = 1                              # the operator's numbers, n_d / kappa
        if kap is not None:
            try:
                n = gv_invariants(obj, kappa=kap, degree=3)
                out.append(("genus-0 GV invariants divided by kappa" if kappa is None and
                            obj.setup.get("kappa") is None else "genus-0 GV invariants")
                           + " (|d| <= 3): "
                           + ", ".join(f"n{list(d)} = {v}" for d, v in sorted(n.items(), key=lambda t: (sum(t[0]), t[0]))))
            except Exception as exc:  # noqa: BLE001
                out.append(f"GV invariants: not computed ({exc})")
    return "\n".join(out)


__all__ += ["configuration_faces", "parse_one_parameter", "poly_str", "upoly_str", "report",
            "gv_invariants", "gv_from_operator", "cygv_input", "compare_gv"]
