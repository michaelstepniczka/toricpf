"""Exact linear algebra for small systems, by python-flint: toricpf's geometry helpers and the
research scripts call these instead of eliminating by hand.

Over Q (results Fractions):  rank_q, det_q, inv_q, rref_q, kernel_q, primitive.
Modulo a prime p (results ints in [0, p)):  rref_mod_p, kernel_mod_p, rank_mod_p, solve_mod_p.
From residues to rationals (r3.11.41: the copies in multimodular and ideal, gathered here):
crt_vectors, crt_dense_rows, crt_sparse_rows, rational_reconstruction.

A row is a sequence of entries, or a dict {column: entry} (sparse; then ncols is needed). An
entry is an int, a Fraction, or anything whose str() is a rational (python-flint's fmpz and
fmpq). Over Q each row is scaled by the common denominator of its entries -- a nonzero scalar,
which changes neither the row space nor the kernel -- and FLINT's fmpz_mat does the rest (rank,
det, rref); modulo p, nmod_mat's rref. Kernels come in the canonical basis read off the reduced
row echelon form, one vector per free column f, ascending, with v[f] = 1 and 0 at the other free
columns: the same basis whatever routine computes it, since the reduced form is unique.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm

from flint import fmpz_mat, nmod_mat

__all__ = ["rank_q", "det_q", "inv_q", "rref_q", "kernel_q", "primitive",
           "rref_mod_p", "kernel_mod_p", "rank_mod_p", "solve_mod_p",
           "crt_vectors", "crt_dense_rows", "crt_sparse_rows", "rational_reconstruction"]


def _frac(x) -> Fraction:
    if isinstance(x, (int, Fraction)):
        return Fraction(x)
    return Fraction(str(x))                 # fmpz "3", fmpq "1/2", or a numeric string


def _dense(r, n):
    if isinstance(r, dict):
        out = [0] * n
        for j, v in r.items():
            out[int(j)] = v
        return out
    return list(r)


def _ncols(rows, ncols):
    if ncols is not None:
        return int(ncols)
    if not rows:
        return 0
    r = rows[0]
    if isinstance(r, dict):
        return 1 + max((int(j) for rr in rows for j in rr), default=-1)
    return len(r)


def _int_rows(rows, n):
    """(rows over Z, the scale of each): each row times the common denominator of its entries."""
    out, scales = [], []
    for r in rows:
        r = _dense(r, n)
        if len(r) != n:
            raise ValueError(f"a row has {len(r)} entries, not {n}")
        if all(type(x) is int for x in r):
            out.append(r)
            scales.append(1)
            continue
        fr = [_frac(x) for x in r]
        d = lcm(*(f.denominator for f in fr)) if fr else 1
        out.append([int(f * d) for f in fr])
        scales.append(d)
    return out, scales


def _flat(M, r, c):
    """The first r rows of a FLINT matrix with c columns, as lists of Python ints."""
    try:
        e = M.entries()
        return [[int(e[i * c + j]) for j in range(c)] for i in range(r)]
    except Exception:  # noqa: BLE001 -- no entries() in this python-flint build
        return [[int(M[i, j]) for j in range(c)] for i in range(r)]


def _pivots(R):
    out = []
    for row in R:
        out.append(next(j for j, x in enumerate(row) if x))
    return out


# --------------------------------------------------------------------------------- over Q

def rank_q(rows, ncols=None) -> int:
    """The rank over Q of the rows."""
    n = _ncols(rows, ncols)
    if not rows or n == 0:
        return 0
    A, _ = _int_rows(rows, n)
    return int(fmpz_mat(len(A), n, [x for r in A for x in r]).rank())


def det_q(M) -> Fraction:
    """The determinant of a square matrix, as a Fraction (1 for the empty matrix)."""
    n = len(M)
    if n == 0:
        return Fraction(1)
    A, scales = _int_rows(M, n)
    d = 1
    for s in scales:
        d *= s
    return Fraction(int(fmpz_mat(n, n, [x for r in A for x in r]).det()), d)


def rref_q(rows, ncols=None) -> tuple:
    """(pivot columns, the nonzero rows of the reduced row echelon form as Fractions)."""
    n = _ncols(rows, ncols)
    if not rows or n == 0:
        return [], []
    A, _ = _int_rows(rows, n)
    res = fmpz_mat(len(A), n, [x for r in A for x in r]).rref()    # (R, den, rank)
    R, rank = res[0], int(res[-1])
    Z = _flat(R, rank, n)
    piv = _pivots(Z)
    return piv, [[Fraction(x, row[c]) for x in row] for row, c in zip(Z, piv)]


def kernel_q(rows, ncols=None) -> list:
    """The canonical basis of {v : row . v = 0 for every row} (lists of Fractions)."""
    n = _ncols(rows, ncols)
    piv, R = rref_q(rows, n)
    pset, out = set(piv), []
    for f in range(n):
        if f in pset:
            continue
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for c, row in zip(piv, R):
            v[c] = -row[f]
        out.append(v)
    return out


def inv_q(M) -> list:
    """The inverse of a square matrix over Q (rows of Fractions); ValueError if singular."""
    n = len(M)
    if n == 0:
        return []
    A, scales = _int_rows(M, n)
    # M = D^-1 A with D = diag(scales), so M^-1 = A^-1 D: the right block of rref([A | D])
    flat = []
    for i, r in enumerate(A):
        flat += r + [scales[i] if j == i else 0 for j in range(n)]
    res = fmpz_mat(n, 2 * n, flat).rref()
    R, rank = res[0], int(res[-1])
    Z = _flat(R, rank, 2 * n)
    if rank < n or _pivots(Z) != list(range(n)):
        raise ValueError("singular matrix")
    return [[Fraction(x, row[i]) for x in row[n:]] for i, row in enumerate(Z)]


def primitive(v) -> list:
    """The integer vector of a rational one: denominators cleared, the content divided out
    (sign kept; the zero vector stays zero)."""
    fr = [_frac(x) for x in v]
    den = lcm(*(f.denominator for f in fr)) if fr else 1
    w = [int(f * den) for f in fr]
    g = 0
    for x in w:
        g = gcd(g, abs(x))
    return [x // g for x in w] if g > 1 else w


# --------------------------------------------------------------------------------- modulo p

def _mod(x, p):
    if isinstance(x, int):
        return x % p
    f = _frac(x)
    return f.numerator * pow(f.denominator, -1, p) % p


def rref_mod_p(rows, ncols, p) -> tuple:
    """(pivot columns, the nonzero rows of the reduced row echelon form mod p as int lists)."""
    n = int(ncols)
    if not rows or n == 0:
        return [], []
    flat = [_mod(x, p) for r in rows for x in _dense(r, n)]
    res = nmod_mat(len(rows), n, flat, p).rref()                     # (R, rank)
    R, rank = res[0], int(res[-1])
    Z = _flat(R, rank, n)
    return _pivots(Z), Z


def kernel_mod_p(rows, ncols, p) -> list:
    """The canonical basis of {x : rows . x = 0 mod p} (lists of ints in [0, p))."""
    n = int(ncols)
    piv, R = rref_mod_p(rows, n, p)
    pset, out = set(piv), []
    for f in range(n):
        if f in pset:
            continue
        v = [0] * n
        v[f] = 1
        for c, row in zip(piv, R):
            if row[f]:
                v[c] = (-row[f]) % p
        out.append(v)
    return out


def rank_mod_p(rows, ncols, p) -> int:
    """The rank of the rows mod p."""
    n = int(ncols)
    if not rows or n == 0:
        return 0
    flat = [_mod(x, p) for r in rows for x in _dense(r, n)]
    return int(nmod_mat(len(rows), n, flat, p).rank())


def solve_mod_p(rows, rhs, ncols, p):
    """One solution x of rows . x = rhs mod p (the free coordinates 0), or None."""
    n = int(ncols)
    aug = [_dense(r, n) + [b] for r, b in zip(rows, rhs)]
    piv, R = rref_mod_p(aug, n + 1, p)
    if n in piv:
        return None
    x = [0] * n
    for c, row in zip(piv, R):
        x[c] = row[n]
    return x


# ------------------------------------------------------------ CRT and rational reconstruction

def crt_vectors(vecs) -> tuple:
    """(combined residues, modulus) of [(p, vector)] by the CRT: the residues of the product M of
    the p, in [0, M) where the inputs are in [0, p)."""
    X, M = None, 1
    for p, v in vecs:
        if X is None:
            X, M = [int(x) for x in v], p
            continue
        inv = pow(M, -1, p)
        X = [x + M * ((y - x) * inv % p) for x, y in zip(X, v)]
        M *= p
    return X, M


def crt_dense_rows(good) -> tuple:
    """crt_vectors row by row for residue matrices [(p, rows)]: (rows mod M, M)."""
    X, M = None, 1
    for p, R in good:
        if X is None:
            X, M = [list(r) for r in R], p
            continue
        inv = pow(M, -1, p)
        for xi, r in zip(X, R):
            for j, v in enumerate(r):
                xi[j] += M * ((v - xi[j]) * inv % p)
        M *= p
    return X, M


def crt_sparse_rows(good) -> tuple:
    """crt_dense_rows on sparse residue rows [(p, [{column: value}])]: ([{column: x mod M}], M),
    zeros dropped."""
    X, M = None, 1
    for p, R in good:
        if X is None:
            X, M = [dict(r) for r in R], p
            continue
        inv = pow(M, -1, p)
        for x, r in zip(X, R):
            for j in set(x) | set(r):
                xj = x.get(j, 0)
                x[j] = xj + M * ((r.get(j, 0) - xj) * inv % p)
        M *= p
    return [{j: v for j, v in x.items() if v} for x in X], M


def rational_reconstruction(u, M, B):
    """(a, b) with a/b = u mod M, |a| <= B, 0 < b <= B and gcd(a, b) = 1 (Wang's half extended
    Euclid), or None.  Unique when 2 B^2 < M."""
    r0, r1, t0, t1 = M, u, 0, 1
    while r1 > B:
        q = r0 // r1
        r0, r1, t0, t1 = r1, r0 - q * r1, t1, t0 - q * t1
    if t1 == 0 or abs(t1) > B or gcd(r1, abs(t1)) != 1:
        return None
    return (r1, t1) if t1 > 0 else (-r1, -t1)
