"""toricpf.linalg (FLINT's exact linear algebra for small systems) against the hand-written
eliminations it replaced in toricpf.ideal (kept here as the reference): the same ranks,
determinants, inverses and canonical kernels over Q, on integer, rational, singular, empty and
sparse input; modulo p the same kernels as an elimination by hand; and the Macaulay step's
polynomial lcm by flint.nmod_poly against the old coefficient-list arithmetic."""
import random
from fractions import Fraction

import pytest

import toricpf.ideal as I
from toricpf import linalg as la


# ------------------------------------------------------- the routines replaced (r3.10m.4)

def ref_det(M):
    M = [[Fraction(x) for x in r] for r in M]
    n, d = len(M), Fraction(1)
    for c in range(n):
        p = next((i for i in range(c, n) if M[i][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            M[c], M[p] = M[p], M[c]
            d = -d
        d *= M[c][c]
        for i in range(c + 1, n):
            f = M[i][c] / M[c][c]
            if f:
                M[i] = [x - f * y for x, y in zip(M[i], M[c])]
    return d


def ref_inv(M):
    n = len(M)
    A = [[Fraction(x) for x in r] + [Fraction(int(i == j)) for j in range(n)] for i, r in enumerate(M)]
    for c in range(n):
        p = next((i for i in range(c, n) if A[i][c] != 0), None)
        if p is None:
            raise ValueError("singular matrix")
        A[c], A[p] = A[p], A[c]
        A[c] = [x / A[c][c] for x in A[c]]
        for i in range(n):
            if i != c and A[i][c] != 0:
                f = A[i][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[c])]
    return [r[n:] for r in A]


def ref_kernel(rows, n):
    M = [[Fraction(x) for x in r] for r in rows]
    piv, r = [], 0
    for c in range(n):
        p = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        M[r] = [x / M[r][c] for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    out = []
    for fcol in [c for c in range(n) if c not in piv]:
        v = [Fraction(0)] * n
        v[fcol] = Fraction(1)
        for i, pc in enumerate(piv):
            v[pc] = -M[i][fcol]
        out.append(v)
    return out


def ref_kernel_mod(rows, n, p):
    M = [[x % p for x in r] for r in rows]
    piv, r = [], 0
    for c in range(n):
        q = next((i for i in range(r, len(M)) if M[i][c]), None)
        if q is None:
            continue
        M[r], M[q] = M[q], M[r]
        inv = pow(M[r][c], -1, p)
        M[r] = [x * inv % p for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % p for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    out = []
    for f in [c for c in range(n) if c not in piv]:
        v = [0] * n
        v[f] = 1
        for i, pc in enumerate(piv):
            v[pc] = (-M[i][f]) % p
        out.append(v)
    return out


def ref_lcm_degree(a, b, p):
    """The old _poly_lcm_mod's length, through the old helpers' arithmetic."""
    def trim(a):
        while len(a) > 1 and a[-1] == 0:
            a.pop()
        return a

    def mod(a, b):
        a, b = trim([x % p for x in a]), trim([x % p for x in b])
        inv = pow(b[-1], p - 2, p)
        while len(a) >= len(b) and any(a):
            c, s = a[-1] * inv % p, len(a) - len(b)
            for i, y in enumerate(b):
                a[s + i] = (a[s + i] - c * y) % p
            a = trim(a)
            if len(a) == 1 and a[0] == 0:
                break
        return a

    def gcd(a, b):
        a, b = trim([x % p for x in a]), trim([x % p for x in b])
        while any(b):
            a, b = b, mod(a, b)
        return a
    g = gcd(a, b)
    return len(trim([x % p for x in a])) + len(trim([x % p for x in b])) - len(g) - 1


def _matrix(rng, m, n, rank=None, rational=False):
    k = min(m, n) if rank is None else rank
    U = [[rng.randint(-3, 3) for _ in range(k)] for _ in range(m)]
    V = [[rng.randint(-3, 3) if rng.random() < 0.6 else 0 for _ in range(n)] for _ in range(k)]
    A = [[sum(U[i][t] * V[t][j] for t in range(k)) for j in range(n)] for i in range(m)]
    if rational:
        A = [[Fraction(x, rng.randint(1, 4)) for x in r] for r in A]
    return A


def test_rank_det_inv_kernel_over_q():
    rng = random.Random(7)
    for trial in range(160):
        m, n = rng.randint(1, 7), rng.randint(1, 7)
        A = _matrix(rng, m, n, rank=rng.randint(0, min(m, n)), rational=trial % 2 == 1)
        assert la.rank_q(A) == I._rank_frac(A) == len(A[0]) - len(ref_kernel(A, len(A[0])))
        assert la.kernel_q(A, n) == I._nullspace_frac(A, n) == ref_kernel(A, n)
        S = _matrix(rng, n, n, rational=trial % 3 == 0)
        assert la.det_q(S) == I._det_frac(S) == ref_det(S)
        if ref_det(S) != 0:
            assert la.inv_q(S) == I._inv_frac(S) == ref_inv(S)
        else:
            with pytest.raises(ValueError, match="singular"):
                la.inv_q(S)


def test_edges_and_sparse_rows():
    assert la.rank_q([]) == 0 and la.det_q([]) == 1 and la.inv_q([]) == []
    assert la.kernel_q([], 3) == ref_kernel([], 3) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert la.kernel_q([[0, 0, 0]], 3) == ref_kernel([[0, 0, 0]], 3)
    assert la.rank_q([[0, 0], [0, 0]]) == 0 and la.det_q([[0, 1], [1, 0]]) == -1
    sparse = [{0: 2, 3: Fraction(1, 2)}, {1: 1, 3: -1}]
    dense = [[2, 0, 0, Fraction(1, 2)], [0, 1, 0, -1]]
    assert la.kernel_q(sparse, 4) == ref_kernel(dense, 4) and la.rank_q(sparse) == 2
    assert la.primitive([Fraction(1, 2), Fraction(-3, 4), 0]) == I._clear_denominators(
        [Fraction(1, 2), Fraction(-3, 4), 0]) == [2, -3, 0]
    assert la.primitive([0, 0]) == [0, 0] and la.primitive([4, 6]) == [2, 3]

    class FlintLike:                      # like python-flint's fmpq: neither int nor Fraction
        def __init__(self, s):
            self.s = s

        def __str__(self):
            return self.s
    assert la.det_q([[FlintLike("1/2"), 0], [0, FlintLike("3")]]) == Fraction(3, 2)
    piv, R = la.rref_q([[2, 4], [1, 3]])
    assert piv == [0, 1] and R == [[1, 0], [0, 1]]


def test_modular_routines():
    rng = random.Random(3)
    p = 2 ** 61 - 1
    for trial in range(120):
        m, n = rng.randint(1, 9), rng.randint(1, 9)
        A = [[x % p for x in r] for r in _matrix(rng, m, n, rank=rng.randint(0, min(m, n)))]
        K = ref_kernel_mod(A, n, p)
        assert la.kernel_mod_p(A, n, p) == I._nmod_kernel(A, n, p) == K
        assert la.rank_mod_p(A, n, p) == n - len(K)
        piv, R = la.rref_mod_p(A, n, p)
        assert len(piv) == n - len(K) and all(R[i][c] == 1 for i, c in enumerate(piv))
        x0 = [rng.randrange(p) for _ in range(n)]
        b = [sum(a * x for a, x in zip(r, x0)) % p for r in A]
        x = la.solve_mod_p(A, b, n, p)
        assert x is not None and [sum(a * y for a, y in zip(r, x)) % p for r in A] == b
    assert la.kernel_mod_p([], 2, 7) == [[1, 0], [0, 1]]
    assert la.solve_mod_p([[1, 1], [1, 1]], [0, 1], 2, 7) is None
    assert la.kernel_mod_p([{1: 1}], 2, 7) == [[1, 0]]


def test_poly_lcm_by_nmod_poly():
    rng = random.Random(5)
    p = 2 ** 61 - 1
    for _ in range(60):
        a = [rng.randrange(p) for _ in range(rng.randint(1, 6))] + [1]
        f = [rng.randrange(p) for _ in range(rng.randint(0, 3))] + [1]
        b = [0] * (len(a) + len(f) - 1)                       # b = a * f: lcm = b, up to a scalar
        for i, x in enumerate(a):
            for j, y in enumerate(f):
                b[i + j] = (b[i + j] + x * y) % p
        L = I._poly_lcm_mod(a, b, p)
        assert len(L) - 1 == len(b) - 1 == ref_lcm_degree(a, b, p)
        c = [rng.randrange(p) for _ in range(rng.randint(1, 5))] + [1]
        assert len(I._poly_lcm_mod(a, c, p)) - 1 == ref_lcm_degree(a, c, p)
    assert I._poly_eval_mod([1, 2, 3], 5, 7) == (1 + 10 + 75) % 7 and I._poly_eval_mod([0, 0], 3, 7) == 0


def test_crt_and_rational_reconstruction():
    """r3.11.41: the CRT and rational reconstruction gathered from multimodular and ideal into
    toricpf.linalg: residues of fractions modulo three primes combine (dense, sparse and vector
    forms agree) and reconstruct to the fractions; a residue with no small fraction gives None;
    the old private names are the same functions."""
    from math import isqrt

    import toricpf.multimodular as mm
    ps = [2 ** 61 - 1, 2 ** 31 - 1, 2097143]
    x = [Fraction(-7, 3), Fraction(0), Fraction(12345, 678), Fraction(5), Fraction(-1, 2 ** 40)]
    res = [(p, [f.numerator * pow(f.denominator, -1, p) % p for f in x]) for p in ps]
    X, M = la.crt_vectors(res)
    assert M == ps[0] * ps[1] * ps[2] and all(0 <= u < M for u in X)
    assert la.crt_dense_rows([(p, [v]) for p, v in res]) == ([X], M)
    sparse, M2 = la.crt_sparse_rows([(p, [{j: c for j, c in enumerate(v) if c}]) for p, v in res])
    assert M2 == M and sparse == [{j: u for j, u in enumerate(X) if u}]
    B = isqrt(M // 2)
    got = [Fraction(*la.rational_reconstruction(u, M, B)) if u else Fraction(0) for u in X]
    assert got == x
    assert la.rational_reconstruction(pow(3, 200, M), M, 10 ** 6) is None
    assert mm._ratrec is la.rational_reconstruction and I._ratrec_local is la.rational_reconstruction
    assert mm._crt_rows is la.crt_dense_rows and mm._crt_sparse is la.crt_sparse_rows
    assert I._crt_vec is la.crt_vectors
