"""The certificate's coset geometry against brute force.

A region of the certificate is a polyhedron Q = {x in R^k : a.x + c >= 0}, pointed because its
rows include x_i >= amax_i.  multimodular._coset_geometry_fm lists the dimension d of the span V
of its recession cone K, a basis W of V cap Z^k and one point per class of lattice points of Q
modulo V; W and the classes come from _integer_kernel, that is from FLINT's Hermite form.  Here
every class is found again with neither Fourier-Motzkin nor a Hermite form.  Take the vertices of
Q (from every k-subset of its rows) and d independent extreme rays w_s of K (from every
(k-1)-subset).  The fibre of a class has a vertex, which is a vertex of Q (a point v + u with u
in K, u != 0, is the midpoint of v and v + 2u in the fibre), and the half-open parallelepiped
{sum t_s w_s : 0 <= t_s < 1} at that vertex holds a lattice point of the class.  So the lattice
points of Q in the bounding box of conv(vertices) + parallelepiped meet every class.  Classes
are told apart by E x, the rows of E spanning the orthogonal of V.

Also _integer_kernel itself: on random matrices, and the check that makes it raise when the
transform is not unimodular or its last rows are not the kernel.
"""
import itertools
import math
import random
from collections import Counter
from fractions import Fraction

import pytest

import toricpf.ideal as pf
import toricpf.multimodular as mm
from toricpf.examples import EXAMPLES, operators


def _echelon(rows, k):
    """The reduced row echelon form over Q of the rows and its pivot columns."""
    R = [[Fraction(x) for x in r] for r in rows]
    piv, r = [], 0
    for c in range(k):
        p = next((i for i in range(r, len(R)) if R[i][c]), None)
        if p is None:
            continue
        R[r], R[p] = R[p], R[r]
        R[r] = [x / R[r][c] for x in R[r]]
        for i in range(len(R)):
            if i != r and R[i][c]:
                f = R[i][c]
                R[i] = [x - f * y for x, y in zip(R[i], R[r])]
        piv.append(c)
        r += 1
    return R[:r], piv


def _rank(rows, k):
    return len(_echelon(rows, k)[1]) if rows else 0


def _nullspace(rows, k):
    """Integer vectors spanning {x in Q^k : r . x = 0 for every row r}."""
    R, piv = _echelon(rows, k) if rows else ([], [])
    out = []
    for f in (c for c in range(k) if c not in piv):
        x = [Fraction(0)] * k
        x[f] = Fraction(1)
        for i, c in enumerate(piv):
            x[c] = -R[i][f]
        den = math.lcm(*(v.denominator for v in x))
        out.append([int(v * den) for v in x])
    return out


def _det(rows):
    R = [[Fraction(x) for x in r] for r in rows]
    n, det = len(R), Fraction(1)
    for c in range(n):
        p = next((i for i in range(c, n) if R[i][c]), None)
        if p is None:
            return 0
        if p != c:
            R[c], R[p] = R[p], R[c]
            det = -det
        det *= R[c][c]
        for i in range(c + 1, n):
            f = R[i][c] / R[c][c]
            if f:
                R[i] = [x - f * y for x, y in zip(R[i], R[c])]
    return int(det)


def _minors_gcd(W, k):
    """The gcd of the maximal minors: 1 exactly when the rows span a saturated lattice."""
    g = 0
    for cols in itertools.combinations(range(k), len(W)):
        g = math.gcd(g, _det([[w[c] for c in cols] for w in W]))
    return g


def _solve(M, b):
    """The solution of the square system M x = b, or None when M is singular."""
    n = len(M)
    A = [[Fraction(x) for x in r] + [Fraction(y)] for r, y in zip(M, b)]
    for c in range(n):
        p = next((i for i in range(c, n) if A[i][c]), None)
        if p is None:
            return None
        A[c], A[p] = A[p], A[c]
        A[c] = [x / A[c][c] for x in A[c]]
        for i in range(n):
            if i != c and A[i][c]:
                f = A[i][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[c])]
    return [A[i][n] for i in range(n)]


def _box_points(rows, lo, hi):
    """The lattice points of {rows} in the box [lo, hi], by nested loops that drop a prefix as
    soon as some row cannot be satisfied at any completion of it in the box."""
    k = len(lo)
    if any(a > b for a, b in zip(lo, hi)):
        return []
    best = []                       # best[r][i]: max over the box of sum_{q >= i} a_q x_q
    for a, _ in rows:
        b = [0] * (k + 1)
        for i in range(k - 1, -1, -1):
            b[i] = b[i + 1] + max(a[i] * lo[i], a[i] * hi[i])
        best.append(b)
    out, x = [], [0] * k

    def rec(i, sums):
        if i == k:
            out.append(tuple(x))
            return
        for v in range(lo[i], hi[i] + 1):
            x[i] = v
            nxt = [s + a[i] * v for s, (a, _) in zip(sums, rows)]
            if all(t + b[i + 1] >= 0 for t, b in zip(nxt, best)):
                rec(i + 1, nxt)

    rec(0, [c for _, c in rows])
    return out


def _classes(ineqs, k):
    """None if Q has no real point, else (d, E, {E x : x a lattice point of Q})."""
    rows = []
    for a, c in ineqs:
        den = math.lcm(*(Fraction(x).denominator for x in list(a) + [c]))
        rows.append(([int(Fraction(x) * den) for x in a], int(Fraction(c) * den)))
    verts = []
    for sub in itertools.combinations(range(len(rows)), k):
        x = _solve([rows[i][0] for i in sub], [-rows[i][1] for i in sub])
        if x is not None and all(sum(p * q for p, q in zip(a, x)) + c >= 0 for a, c in rows):
            verts.append(x)
    if not verts:
        return None
    A = [a for a, _ in rows]
    W = []                          # independent extreme rays of K
    for sub in itertools.combinations(range(len(A)), k - 1):
        N = _nullspace([A[i] for i in sub], k)
        if len(N) != 1:
            continue
        for s in (N[0], [-x for x in N[0]]):
            if all(sum(p * q for p, q in zip(a, s)) >= 0 for a in A) and _rank(W + [s], k) > len(W):
                W.append(s)
    d = len(W)
    E = _nullspace(W, k) if W else [[int(i == j) for j in range(k)] for i in range(k)]
    lo = [math.floor(min(v[i] for v in verts)) + sum(min(0, w[i]) for w in W) for i in range(k)]
    hi = [math.ceil(max(v[i] for v in verts)) + sum(max(0, w[i]) for w in W) for i in range(k)]
    keys = {tuple(sum(e * x for e, x in zip(row, p)) for row in E)
            for p in _box_points(rows, lo, hi)}
    return d, E, keys


def _geometries(name, chart, monkeypatch, multiples=0):
    """Every region geometry the fast certificate computes for the stored operators of an
    example, and for as many left multiples (1 + z_i^2 theta_j) g of each (more and larger
    regions), each geometry once (the cache is emptied first, so that none is served from it)."""
    ex = EXAMPLES[name]
    Q, neg = ex[chart], tuple(ex.get("negative") or (0,))
    h, rng = len(Q), random.Random(7)
    ops = []
    for g in operators(name):
        ops.append(g)
        for _ in range(multiples):
            i, j = rng.randrange(h), rng.randrange(h)
            one = ((0,) * h, (0,) * h)
            zt = (tuple(2 * int(q == i) for q in range(h)), tuple(int(q == j) for q in range(h)))
            ops.append(pf.PFOperator({one: 1, zt: 1}, h=h) * g)
    seen, out = set(), []
    real = mm._coset_geometry

    def record(ineqs, k):
        key = (k, tuple((tuple(a), c) for a, c in ineqs))
        if key not in seen:
            seen.add(key)
            out.append((ineqs, k))
        return real(ineqs, k)

    monkeypatch.setattr(mm, "GEOMETRY", "fm")
    monkeypatch.setattr(mm, "_coset_geometry", record)
    mm._GEO.clear()
    try:
        for op in ops:
            assert mm.certify_fast(op, Q, negative=neg).ok
    finally:
        mm._GEO.clear()
    return out


# (example, the chart of its stored operators, left multiples per operator, how many
# geometries with 0 < d < k at least: those go through _integer_kernel)
CASES = [pytest.param("OCTIC", "mum_charges", 2, 0, id="OCTIC"),
         pytest.param("X30", "charges", 1, 1, id="X30"),
         pytest.param("H5", "charges", 0, 1, id="H5"),
         pytest.param("THIN5", "charges", 1, 1, id="THIN5", marks=pytest.mark.slow)]


@pytest.mark.parametrize("name,chart,multiples,mixed", CASES)
def test_coset_geometry_against_brute_force(name, chart, multiples, mixed, monkeypatch):
    seen = Counter()
    for ineqs, k in _geometries(name, chart, monkeypatch, multiples):
        got = mm._coset_geometry_fm(ineqs, k)
        ref = _classes(ineqs, k)
        seen["geometries"] += 1
        if ref is None or not ref[2]:
            assert got is None or (got[0] < k and not got[2]), (ineqs, k, got)
            continue
        d, E, keys = ref
        assert got is not None and got[0] == d, (ineqs, k, got, d)
        if d == k:
            continue
        _, W, bases = got
        listed = [tuple(sum(e * x for e, x in zip(row, b)) for row in E) for b in bases]
        assert len(set(listed)) == len(listed), (ineqs, k)             # no class twice
        assert set(listed) == keys, (ineqs, k, sorted(keys - set(listed)))
        seen["cosets"] += len(listed)
        if d:
            assert _rank(W, k) == d, (ineqs, k, W)
            assert not any(sum(e * x for e, x in zip(row, w)) for row in E for w in W), W
            assert _minors_gcd(W, k) == 1, W                           # saturated
            seen["0 < d < k"] += 1
    assert seen["0 < d < k"] >= mixed, seen


@pytest.mark.parametrize("seed", range(4))
def test_integer_kernel_on_random_matrices(seed):
    rng = random.Random(seed)
    for _ in range(60):
        k, m = rng.randint(1, 6), rng.randint(1, 6)
        M = [[rng.randint(-4, 4) for _ in range(k)] for _ in range(m)]
        if m >= 3 and rng.random() < 0.4:
            M[-1] = [2 * x - 3 * y for x, y in zip(M[0], M[1])]
        K, C = pf._integer_kernel(M, k)
        r = _rank(M, k)
        assert len(K) == k - r and len(C) == r
        assert not any(sum(a * b for a, b in zip(row, v)) for row in M for v in K)
        assert abs(_det(C + K)) == 1


@pytest.mark.parametrize("fault", ["doubled", "rows swapped"])
def test_integer_kernel_refuses_a_bad_transform(fault, monkeypatch):
    real = pf.fmpz_mat

    class Faulty:
        """fmpz_mat whose transposed Hermite transform comes back doubled, or with its first
        and last rows swapped (still unimodular, but the last row is then not in the kernel)."""

        def __init__(self, *args):
            self.m = real(*args)

        def rank(self):
            return self.m.rank()

        def transpose(self):
            t = self.m.transpose()

            class Transposed:
                def hnf(self, transform=False):
                    H, T = t.hnf(transform=True)
                    n = T.nrows()
                    rows = [[int(T[i, j]) for j in range(n)] for i in range(n)]
                    if fault == "doubled":
                        rows = [[2 * x for x in r] for r in rows]
                    else:
                        rows[0], rows[-1] = rows[-1], rows[0]
                    return H, real(n, n, [x for r in rows for x in r])
            return Transposed()

    monkeypatch.setattr(pf, "fmpz_mat", Faulty)
    with pytest.raises(RuntimeError, match="not unimodular or its rows beyond the rank"):
        pf._integer_kernel([[1, 2, 3], [0, 1, 1]], 3)
