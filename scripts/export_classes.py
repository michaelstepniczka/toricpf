"""export_classes.py -- classes.jsonl: one line per GLSM class, with its polytopes, its
Picard-Fuchs ideal, and the integral data of each polytope at the operators' MUM point.

    python export_classes.py 1 5 --cores 8          # -> ../outputs/h11_N/classes.jsonl, N = 1..5
    python export_classes.py 6 --out DATA           # DATA/h11_6/classes.jsonl
    python export_classes.py 4 --only 33d8ce6036bb  # these classes again (ids or prefixes)
    python export_classes.py --selftest             # its checks, and every CYTools call it makes

It reads glsm_classes.json and the ledgers (records*.jsonl) of an h11 folder and changes neither.
A line (schema "toricpf-classes/1"; docs/DATA.md, "The class file") holds
  * the class: glsm_id, glsm, its polytopes (index, lattice_index, vertices; h21 from CYTools) and
    the representative;
  * pf_ideal: the class's current record -- status, route, filled, c3, fingerprint, orders and the
    operators (basis_terms), repeated here so that one line says everything about a class;
  * mum_points: a list with one entry, the chart of those operators (charges, negative,
    chart_choice, mori_coords), with
      - phase: the fine regular star triangulation of the representative whose large complex
        structure point is the chart's z = 0, as simplices on the chart's columns, its triangles
        on the 2-faces, heights for it and its Mori cone cap in the chart's coordinates;
      - polytopes: for each polytope of the class its points in the order of the chart's columns
        (origin first), and kappa (J_a.J_b.J_c, integers), c2.J_a and chi in the basis J_a dual
        to the chart's rows, with the checks they passed;
      - checks: the chart is a Z-basis of the relations; a cover's numbers are p times its
        quotient's; the phase's cap, c3(kappa) and conciseness against the record.
A class whose current record has no chart gets mum_points: [].

THE PHASE.  solve(points=) builds a record's chart inside the Kahler cone of CYTools' default
triangulation (the dual of its Mori cone cap), and the record keeps that cap in the chart's
coordinates (mori_coords).  So the candidates are, for the representative:
  (a) CYTools' default triangulation                                         found_by "default"
  (b) heights lifted from the chart: h with Q h = t, t a point of the chart's open orthant, and
      Polytope.triangulate(heights=h, make_star=True)                        found_by "heights"
  (c) up to --max-triangulations fine regular star triangulations of
      Polytope.all_triangulations (TOPCOM)                                   found_by "search k"
and for another polytope of the class the representative's simplices on its own points
(Polytope.triangulate(simplices=); found_by "representative"), then (a)-(c).  A candidate passes
when
  1. the chart annihilates the polytope's points, column by column, and the triangulation is a
     fine star triangulation of exactly those points;
  2. CYTools' charge matrix annihilates the same points;
  3. kappa, moved from CYTools' divisor basis into the basis dual to the chart's rows, and c2.J
     are integers;
  4. no operator of the record fails Griffiths transversality against kappa at z = 0;
  5. CYTools' Mori cone cap lies in the chart's orthant (without a cap: an operator was checked);
  6. chi computed from kappa is 2 (h11 - h21).
The first candidate that passes is taken.  Check 5 pins the phase: the chart's orthant then lies
in that phase's Kahler cone, the dual of its cap, and the Kahler cones of two phases share no
interior.  What is taken is compared with the record -- its cap with mori_coords, as sets of rays
(record_agrees.mori_coords) -- and, for another polytope, with the representative: the same
triangles on the 2-faces (same_two_faces_as_representative).

The chart's columns are the representative's points in CYTools' order.  CYTools orders another
polytope's points by that polytope's own coordinates, so the columns are matched to them by a
linear map first (columns_matched).  The triangles on the 2-faces are computed here, from the
vertices, and compared with CYTools' (two_faces_match_cytools); the heights are CYTools', kept
only if they give the simplices once the origin's is lowered (make_star).

Resumable: finished classes are appended to classes.partial.jsonl; when every class of the folder
has a line, classes.jsonl is written whole, sorted by glsm_id, and the partial file removed.  A
class whose record changed is computed again; an error (an exception, a dead worker) is retried
on the next run; a verdict (no phase accepted) is kept.  --rerun computes every class again (after
a change of this script, say).  A run with nothing to do prints the summary.  Exit status 1 when a
class has no line, or a cover is not p times its quotient.

With --cores N the classes run on N worker processes, one class at a time each, and the workers
last until the folder is done.  joblib, which some CYTools steps use, runs inside the process
(JOBLIB_MULTIPROCESSING=0) instead of starting processes of its own, and a worker that ends
first kills any process a library left running under it (_worker_init says why).

Pure Python and CYTools.  The one use of toricpf, c3(kappa) and conciseness for record_agrees, is
imported where it is used; without python-flint those two say null.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import multiprocessing.util as mp_util
import os
import random
import re
import statistics
import sys
import time
import traceback
import warnings
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path

import _common
from _common import OUTPUTS, code_version, ignore_signals, provenance, stop_on_signals

SCHEMA = "toricpf-classes/1"
SCRIPT = "export_classes.py"
INHERITED = ("chart_choice", "c3_kappa", "kappa_concise")     # from an earlier record, if absent
CANDIDATES = ("default", "heights", "search")
HEIGHT_TRIES = 3
PASSED_OVER_KEPT = 8
DIED = "a worker process died on this class or on one running beside it"
_DIRECTORIES = re.compile(r"(?:[A-Za-z]:)?[/\\](?:[^/\\\s'\"]+[/\\])+")


# ---------------------------------------------------------------- exact algebra, small

def _inverse(M):
    """Inverse of a square matrix over Q (Gauss-Jordan); ValueError if singular."""
    n = len(M)
    A = [[Fraction(x) for x in row] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            raise ValueError("singular matrix")
        A[c], A[p] = A[p], A[c]
        pv = A[c][c]
        A[c] = [x / pv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [row[n:] for row in A]


def _det(M):
    """Determinant of a square integer matrix (fraction-free elimination)."""
    A = [[int(x) for x in r] for r in M]
    n, sign, prev = len(A), 1, 1
    for k in range(n - 1):
        if A[k][k] == 0:
            s = next((i for i in range(k + 1, n) if A[i][k]), None)
            if s is None:
                return 0
            A[k], A[s] = A[s], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
        prev = A[k][k]
    return sign * A[-1][-1] if n else 1


def _rank(rows):
    A = [[Fraction(x) for x in r] for r in rows]
    rk = 0
    for c in range(len(A[0]) if A else 0):
        p = next((r for r in range(rk, len(A)) if A[r][c] != 0), None)
        if p is None:
            continue
        A[rk], A[p] = A[p], A[rk]
        for r in range(len(A)):
            if r != rk and A[r][c] != 0:
                f = A[r][c] / A[rk][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[rk])]
        rk += 1
    return rk


def _dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def _primitive(v):
    """An integer vector divided by the gcd of its entries, as a tuple."""
    w = [int(x) for x in v]
    g = 0
    for x in w:
        g = gcd(g, x)
    return tuple(x // (g or 1) for x in w)


def relation_index(Q) -> int:
    """The index of the lattice spanned by the rows of Q in its saturation: the gcd of the maximal
    minors (0 if the rows are dependent).  1 exactly when the rows are a Z-basis of the lattice
    of all integer relations they lie in."""
    Q = [[int(x) for x in r] for r in Q]
    h, g = len(Q), 0
    for cols in itertools.combinations(range(len(Q[0])), h):
        g = gcd(g, _det([[row[c] for c in cols] for row in Q]))
        if g == 1:
            break
    return g


def annihilates(Q, pts) -> bool:
    """Every row of Q is a relation among the (1, point): sum_j Q[a][j] = 0 and
    sum_j Q[a][j] p_j = 0, position by position."""
    if not Q or len(pts) != len(Q[0]):
        return False
    d = len(pts[0])
    return all(sum(row) == 0 and all(sum(q * p[i] for q, p in zip(row, pts)) == 0 for i in range(d))
               for row in Q)


def in_columns(Q, cols):
    """The chart Q with column j moved to position cols[j]."""
    out = [[0] * len(cols) for _ in Q]
    for a, row in enumerate(Q):
        for j, x in enumerate(row):
            out[a][cols[j]] = int(x)
    return out


def match_points(points_from, points_to) -> list:
    """cols with A p_from[j] = p_to[cols[j]] for every j and one rational linear map A, found by
    trying the images of a basis among points_to; ValueError if there is none.  Any such map
    carries the relations sum_j l_j (1, p_j) = 0 over; when the configuration has symmetries
    the first one found is returned, and the chart, the points and the triangulation are all
    moved by the same one."""
    P = [tuple(int(x) for x in p) for p in points_from]
    R = [tuple(int(x) for x in p) for p in points_to]
    if len(P) != len(R):
        raise ValueError(f"{len(P)} points against {len(R)}")
    d = len(P[0])
    where = {r: k for k, r in enumerate(R)}
    if len(where) != len(R):
        raise ValueError("repeated points")
    basis = []
    for j, p in enumerate(P):
        if _rank([P[i] for i in basis] + [p]) > len(basis):
            basis.append(j)
        if len(basis) == d:
            break
    if len(basis) < d:
        raise ValueError("the points do not span")
    B = [[P[j][i] for j in basis] for i in range(d)]            # columns = the basis points
    det = _det(B)
    adj = [[int(x * det) for x in row] for row in _inverse(B)]   # the adjugate
    for T in itertools.permutations([k for k, r in enumerate(R) if any(r)], d):
        MA = [[sum(R[T[k]][i] * adj[k][j] for k in range(d)) for j in range(d)] for i in range(d)]
        cols = []
        for p in P:
            v = [sum(MA[i][k] * p[k] for k in range(d)) for i in range(d)]
            k = None if any(x % det for x in v) else where.get(tuple(x // det for x in v))
            if k is None:
                break
            cols.append(k)
        if len(cols) == len(P) and len(set(cols)) == len(P):
            return cols
    raise ValueError("no linear map takes the first point set onto the second")


def curve_coords(Q, r):
    """n with sum_a n_a Q[a] = r (a relation vector written in the chart), as Fractions, or None
    when r is not a combination of the rows."""
    h, ncol = len(Q), len(Q[0])
    S = []
    for j in range(ncol):
        if _rank([[Q[a][i] for i in S + [j]] for a in range(h)]) > len(S):
            S.append(j)
        if len(S) == h:
            break
    if len(S) < h:
        return None
    AT = [[Q[a][j] for a in range(h)] for j in S]
    n = [sum(row[k] * r[S[k]] for k in range(h)) for row in _inverse(AT)]
    if any(sum(n[a] * Q[a][j] for a in range(h)) != r[j] for j in range(ncol)):
        return None
    return n


def chart_heights(Q, seed) -> list:
    """Integer heights, one per column of the chart Q, with Q h = t for a point t of the chart's
    open orthant drawn from `seed`; zero off h columns (not the origin's) on which Q is invertible.

    Heights modulo affine functions are the classes sum_j h_j D_j, and t_a = (Q h)_a is that
    class on the curve of row a.  The lower hull of the lifted points is the triangulation whose
    toric Kahler cone holds t.  Lowering the origin's height (make_star) moves t along -K, whose
    coordinates -Q[a][0] are >= 0, so t stays in the orthant: inside the union of the Kahler
    cones of the triangulations that share the record's triangles on the 2-faces, when the
    chart is a MUM chart of that phase."""
    h, n = len(Q), len(Q[0])
    rng = random.Random(int(hashlib.sha1(str(seed).encode()).hexdigest(), 16))
    t = [10 ** 4 + int(9 * 10 ** 4 * rng.random()) for _ in range(h)]
    best = None
    for cols in itertools.combinations(range(1, n), h):
        d = abs(_det([[Q[a][c] for c in cols] for a in range(h)]))
        if d and (best is None or d < best[0]):
            best = (d, cols)
            if d == 1:
                break
    if best is None:
        raise ValueError("the chart's rows are dependent")
    cols = best[1]
    Xi = _inverse([[Q[a][c] for c in cols] for a in range(h)])
    x = [sum(Xi[i][a] * t[a] for a in range(h)) for i in range(h)]
    den = lcm(*(v.denominator for v in x))
    out = [0] * n
    for c, v in zip(cols, x):
        out[c] = int(v * den)
    return out


# ---------------------------------------------------------------- kappa, c2, chi

def kappa_dict(kappa) -> dict:
    """{(a, b, c) with a <= b <= c: Fraction, nonzero} from [[a, b, c, value], ...] or a dict."""
    items = kappa.items() if isinstance(kappa, dict) else ((tuple(e[:3]), e[3]) for e in kappa)
    out = {}
    for k, v in items:
        k = tuple(sorted(int(x) for x in k))
        v = Fraction(v)
        if k in out and out[k] != v:
            raise ValueError(f"kappa{k} given twice with different values")
        if v:
            out[k] = v
    return out


def kappa_tensor(kappa, h):
    """The full symmetric h x h x h tensor of kappa (nested lists of Fractions)."""
    T = [[[Fraction(0)] * h for _ in range(h)] for _ in range(h)]
    for (a, b, c), v in kappa_dict(kappa).items():
        for i, j, k in set(itertools.permutations((a, b, c))):
            T[i][j][k] = v
    return T


def kappa_form(T, u, v, w):
    """sum_abc T[a][b][c] u_a v_b w_c."""
    tot = Fraction(0)
    for i, x in enumerate(u):
        if not x:
            continue
        for j, y in enumerate(v):
            if not y:
                continue
            row = T[i][j]
            for k, z in enumerate(w):
                if z and row[k]:
                    tot += row[k] * x * y * z
    return tot


def kappa_rows(kappa) -> list:
    """[[a, b, c, value], ...], a <= b <= c, nonzero entries only, for an integral kappa."""
    return [[a, b, c, int(v)] for (a, b, c), v in sorted(kappa_dict(kappa).items())]


def _frac_of(v) -> Fraction:
    try:
        f = float(v)
        if f == int(f):
            return Fraction(int(f))
        return Fraction(f).limit_denominator(10 ** 6)
    except (TypeError, ValueError):
        return Fraction(str(v))


def kappa_from_any(kb, h) -> dict:
    """{(a, b, c) sorted: Fraction} from CYTools' intersection numbers: a dict, a dense array, or
    rows [a, b, c, value]."""
    if isinstance(kb, dict):
        items = list(kb.items())
    else:
        rows = _tolist(kb)
        if rows and len(rows) == h and isinstance(rows[0], list) and rows[0] and isinstance(rows[0][0], list):
            items = [((i, j, k), rows[i][j][k]) for i in range(h) for j in range(h) for k in range(h)]
        elif all(len(r) == 4 for r in rows):
            items = [((int(r[0]), int(r[1]), int(r[2])), r[3]) for r in rows]
        else:
            raise ValueError("intersection numbers in a format that is neither a dict, a dense "
                             "array nor rows [a, b, c, value]")
    out = {}
    for k, v in items:
        key = tuple(sorted(int(x) for x in k))
        val = _frac_of(v)
        if key in out and out[key] != val:
            raise ValueError(f"intersection number {key} given twice with different values")
        if val:
            out[key] = val
    return out


def kappa_in_chart(kappa_basis, basis_cols, Q) -> dict:
    """kappa in the basis J_a dual to the rows of Q, from kappa in a divisor basis D_b, b in
    basis_cols (columns of Q): D_j = sum_a Q[a][j] J_a, so with X[a][b] = Q[a][basis_cols[b]],
    J = X^-T D."""
    h = len(Q)
    Xi = _inverse([[Q[a][basis_cols[b]] for b in range(h)] for a in range(h)])
    M = [[Xi[b][a] for b in range(h)] for a in range(h)]
    T = kappa_tensor(kappa_basis, h)
    out = {}
    for a, b, c in itertools.combinations_with_replacement(range(h), 3):
        v = kappa_form(T, M[a], M[b], M[c])
        if v:
            out[(a, b, c)] = v
    return out


def c2_from_kappa(kappa, Q) -> list:
    """c2(X).J_a for an anticanonical hypersurface X of a toric variety: c(X) = prod_j (1 + D_j) /
    (1 + sum_j D_j) gives c2(X) = sum_{i<j} D_i D_j, and with D_j = sum_a Q[a][j] J_a (j >= 1)
    c2.J_a = (1/2) sum_bc kappa_abc (Q_b0 Q_c0 - sum_j Q_bj Q_cj)."""
    h = len(Q)
    T = kappa_tensor(kappa, h)
    G = [[Q[b][0] * Q[c][0] - sum(Q[b][j] * Q[c][j] for j in range(1, len(Q[0]))) for c in range(h)]
         for b in range(h)]
    return [sum(T[a][b][c] * G[b][c] for b in range(h) for c in range(h)) / 2 for a in range(h)]


def chi_from_kappa(kappa, Q) -> Fraction:
    """The Euler characteristic of the hypersurface: chi = (1/3) (sum_{j>=1} D_j^3 - K^3) with
    K = sum_{j>=1} D_j (c3(X) = e3 - e1 e2 in the D_j)."""
    h = len(Q)
    T = kappa_tensor(kappa, h)
    cols = [[Q[a][j] for a in range(h)] for j in range(1, len(Q[0]))]
    K = [-Q[a][0] for a in range(h)]
    return (sum(kappa_form(T, d, d, d) for d in cols) - kappa_form(T, K, K, K)) / 3


def transversality(operators, kappa, h) -> tuple:
    """Griffiths transversality at z = 0 against kappa: the order-2 part of an order-2 operator's
    z^0 coefficient, sum_b c_b theta^b, annihilates kappa (sum_b c_b kappa(b + e_k) = 0 for every
    k); for order 3 it is apolar to kappa (sum_b c_b kappa(b) = 0).  Operators are lists of terms
    [a, b, c] = c z^a theta^b.  Returns (checked, failed, vacuous): vacuous counts the operators
    of order 2 or 3 whose z^0 symbol is zero."""
    K = kappa_dict(kappa)

    def k_of(beta):
        return K.get(tuple(sorted(i for i, e in enumerate(beta) for _ in range(e))), 0)

    checked = failed = vacuous = 0
    for op in operators or ():
        if not op:
            continue
        k = max(sum(b) for _, b, _ in op)
        if k not in (2, 3):
            continue
        sym0 = {}
        for m, b, c in op:
            if sum(b) == k and not any(m):
                sym0[tuple(b)] = sym0.get(tuple(b), 0) + Fraction(c)
        sym0 = {b: c for b, c in sym0.items() if c}
        if not sym0:
            vacuous += 1
            continue
        checked += 1
        if k == 2:
            ok = all(sum(c * k_of(tuple(x + (i == e) for i, x in enumerate(b))) for b, c in sym0.items()) == 0
                     for e in range(h))
        else:
            ok = sum(c * k_of(b) for b, c in sym0.items()) == 0
        failed += not ok
    return checked, failed, vacuous


# ---------------------------------------------------------------- the faces

def facet_normals(vertices) -> list:
    """The facets of the 4-polytope with these vertices (the origin in its interior): primitive
    (n, c), c < 0, with <n, x> >= c on the polytope and equality on the facet."""
    V = sorted({tuple(int(x) for x in v) for v in vertices})
    if any(len(v) != 4 for v in V):
        raise ValueError("polytopes of dimension 4 only")
    out = set()
    for S in itertools.combinations(V, 4):
        e = [[x - y for x, y in zip(v, S[0])] for v in S[1:]]
        n = [(-1) ** i * _det([[r[j] for j in range(4) if j != i] for r in e]) for i in range(4)]
        c = _dot(n, S[0])
        if c == 0:                              # dependent, or a hyperplane through the origin
            continue
        if c > 0:
            n, c = [-x for x in n], -c
        if all(_dot(n, v) >= c for v in V):
            out.add(_primitive(n + [c]))
    return [(f[:4], f[4]) for f in sorted(out)]


def facets_through(points, vertices) -> list:
    """For each point, the set of the facets (numbered as facet_normals lists them) it lies on."""
    F = facet_normals(vertices)
    return [frozenset(k for k, (n, c) in enumerate(F) if _dot(n, p) == c) for p in points]


def two_face_triangles(simplices, on) -> list:
    """The triangles of a star triangulation that lie in 2-faces of the polytope: the triples of
    non-origin vertices of a simplex that lie on two common facets (the intersection of two
    facets is a face of dimension <= 2, and three vertices of a simplex are not collinear).
    simplices: on the chart's columns (column 0 the origin); on: facets_through of the columns'
    points.  Triangulations with the same triangles here give the same Calabi-Yau: this names
    the phase."""
    out = set()
    for s in simplices:
        for tri in itertools.combinations(sorted(j for j in s if j != 0), 3):
            if tri not in out and len(on[tri[0]] & on[tri[1]] & on[tri[2]]) >= 2:
                out.add(tri)
    return [list(t) for t in sorted(out)]


def heights_give(simplices, heights, points, on) -> bool:
    """Whether the heights (one per column), with the origin's lowered, give this star
    triangulation: its boundary is then, in each facet, the lower hull of the facet's lifted
    points.  So for every simplex {origin} + F and every other point q of F's facet, q must lie
    above the affine function through the lifted points of F."""
    hs = [Fraction(x) for x in heights]
    for s in simplices:
        F = [j for j in s if j != 0]
        common = frozenset.intersection(*(on[j] for j in F))
        if len(common) != 1:
            return False
        (f,) = common
        Ai = _inverse([[points[j][i] for j in F] for i in range(4)])     # columns: F's points
        for q in range(1, len(points)):
            if q in F or f not in on[q]:
                continue
            lam = [_dot(row, points[q]) for row in Ai]                    # q = sum lam_k F_k
            if hs[q] - sum(c * hs[j] for c, j in zip(lam, F)) <= 0:
                return False
    return True


# ---------------------------------------------------------------- CYTools

class Reject(Exception):
    """A candidate triangulation that is not the chart's phase: the reason."""


def _tolist(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


def _int_rows(M):
    return [[int(round(float(v))) for v in row] for row in _tolist(M)]


def _points(M):
    return [tuple(r) for r in _int_rows(M)]


def _cy(t):
    return t.cy() if hasattr(t, "cy") else t.get_cy()


def _why(e) -> str:
    """An exception as a reason: one line, no folders (the lines are published), 300 characters."""
    text = str(e) if isinstance(e, Reject) else f"{type(e).__name__}: {e}"
    return _DIRECTORIES.sub("", " ".join(text.split()))[:300]


def _labels(x, n=None):
    """The labels CYTools names the points of a polytope (those not interior to facets) or of a
    triangulation by, in the order of its points; positions when it has none."""
    labels = getattr(x, "labels_not_facet", None) if n is not None else getattr(x, "labels", None)
    if callable(labels):
        labels = labels()
    if labels is None:
        return None if n is None else list(range(n))
    labels = [int(v) for v in _tolist(labels)]
    return labels if n is None or len(labels) == n else list(range(n))


def _simplices(t, **kw):
    """t.simplices(**kw) as positions in t.points(): CYTools gives labels unless asked for
    indices, and one without as_indices= has positions, or labels to translate."""
    try:
        return _int_rows(t.simplices(as_indices=True, **kw))
    except TypeError:
        S = _int_rows(t.simplices(**kw))
    labels = _labels(t)
    if labels is None:
        return S
    pos = {v: i for i, v in enumerate(labels)}
    return [[pos[v] for v in s] for s in S]


def _h21(p) -> int:
    try:
        return int(p.h21(lattice="N"))
    except AttributeError:
        return int(p.h12(lattice="N"))


def basis_columns(cy, Qc) -> list:
    """CYTools' divisor basis as columns of glsm_charge_matrix(include_origin=True): the columns
    on which that matrix is the identity (divisor_basis() counted with or without the origin)."""
    b = [int(i) for i in _tolist(cy.divisor_basis())]
    h = len(Qc)
    for off in (0, 1):
        cols = [i + off for i in b]
        if len(cols) == h and all(0 <= c < len(Qc[0]) for c in cols) and \
                all(Qc[a][cols[c]] == int(a == c) for a in range(h) for c in range(h)):
            return cols
    raise Reject(f"divisor_basis() {b} is not where glsm_charge_matrix is the identity")


def cap_in_chart(cy, Qt) -> list:
    """The extremal rays of CYTools' Mori cone cap in the chart's coordinates (Qt: the chart with
    its columns in the order of the triangulation's points), as lists of integers."""
    cone = cy.mori_cone_cap(in_basis=False)
    rays = _int_rows(cone.extremal_rays() if hasattr(cone, "extremal_rays") else cone.rays())
    ncol = len(Qt[0])
    out = []
    for r in rays:
        n = curve_coords(Qt, [-sum(r)] + r if len(r) == ncol - 1 else r)
        if n is None or any(x.denominator != 1 for x in n):
            raise Reject("a ray of the Mori cone cap is not an integer combination of the chart's rows")
        out.append([int(x) for x in n])
    return out


def _ray_set(rays):
    """A list of integer rays as a set of primitive vectors; None for none."""
    if not rays:
        return None
    try:
        return frozenset(_primitive(r) for r in rays)
    except (TypeError, ValueError):
        return None


def _candidates(p, Q, cols, first, opts, seed):
    """(found_by, a function that returns the triangulation), in the order they are tried.
    cols[j]: the position, among the polytope's own points, of the chart's column j."""
    n = len(Q[0])
    kinds = opts.get("candidates") or CANDIDATES
    if first is not None:
        def same():
            labels = _labels(p, n)
            return p.triangulate(simplices=[[labels[cols[j]] for j in s] for s in first])
        yield "representative", same
    if "default" in kinds:
        yield "default", p.triangulate
    if "heights" in kinds:
        for k in range(HEIGHT_TRIES):
            def lifted(k=k):
                hts, own = chart_heights(Q, f"{seed}/{k}"), [0] * n
                for j in range(n):
                    own[cols[j]] = hts[j]
                return p.triangulate(heights=own, make_star=True)
            yield "heights", lifted
    if "search" in kinds and int(opts.get("max_tri", 50)) > 0:
        def broken(e):
            def raise_it():
                raise e
            return raise_it
        try:
            found = iter(p.all_triangulations(only_fine=True, only_regular=True, only_star=True,
                                              as_list=False))
        except Exception as e:                               # noqa: BLE001 -- no TOPCOM, say
            yield "search", broken(e)
            return
        for k in range(int(opts.get("max_tri", 50))):
            try:
                t = next(found)
            except StopIteration:
                return
            except Exception as e:                           # noqa: BLE001
                yield "search", broken(e)
                return
            yield f"search {k}", lambda t=t: t


def _shape(t, pts, on):
    """A triangulation on the chart's columns, whose column j is pts[j]: (its simplices, its
    triangles on the 2-faces, the column of each of its points, its points).  Reject unless it
    is a fine star triangulation of exactly the chart's points."""
    n = len(pts)
    where = {q: j for j, q in enumerate(pts)}
    tp = _points(t.points())
    if len(tp) != n or len(set(tp)) != n or any(q not in where for q in tp):
        raise Reject("the triangulation's points are not the chart's")
    order = [where[q] for q in tp]
    S = sorted(sorted(order[v] for v in s) for s in _simplices(t))
    if not S or any(len(set(s)) != 5 or s[0] != 0 for s in S) or {j for s in S for j in s} != set(range(n)):
        raise Reject("not a fine star triangulation of the chart's points")
    return S, two_face_triangles(S, on), order, tp


def _integral(t, S, two, order, tp, Q, ops, h21) -> dict:
    """kappa, c2.J and chi of a triangulation's hypersurface in the basis dual to the chart Q, the
    cap in the chart's coordinates, and the checks; "why" says which of checks 3-6 failed, if one
    did.  Checks 1 and 2 raise Reject."""
    h = len(Q)
    cy = _cy(t)
    Qc = _int_rows(cy.glsm_charge_matrix(include_origin=True))
    if not annihilates(Qc, tp):
        raise Reject("CYTools' charge matrix does not annihilate its points")
    Qt = [[Q[a][j] for j in order] for a in range(h)]         # the chart on CYTools' columns
    basis = basis_columns(cy, Qc)
    kappa = kappa_in_chart(kappa_from_any(cy.intersection_numbers(in_basis=True), h), basis, Qt)
    c2, chi = c2_from_kappa(kappa, Q), chi_from_kappa(kappa, Q)
    tv = transversality(ops, kappa, h)
    notes = []
    try:
        cap = cap_in_chart(cy, Qt)
    except Reject:
        raise
    except Exception as e:                                   # noqa: BLE001 -- a CYTools without it
        cap = None
        notes.append(f"mori_cone_cap: {_why(e)}")
    in_orthant = None if cap is None else all(x >= 0 for r in cap for x in r)
    integral = all(v.denominator == 1 for v in kappa.values()) and all(v.denominator == 1 for v in c2)
    chi_expected = 2 * (h - h21)
    kd = kappa_dict(kappa)
    checks = {"integral": integral,
              "transversality": {"checked": tv[0], "failed": tv[1], "vacuous": tv[2]},
              "chi_expected": chi_expected, "mori_cone_cap_in_orthant": in_orthant,
              "c2_matches_cytools": None,
              "riemann_roch_integral": all((Fraction(kd.get((a, a, a), 0)) / 6 + c2[a] / 12).denominator == 1
                                           for a in range(h)),
              "same_two_faces_as_representative": None, "two_faces_match_cytools": None}
    try:
        c2b = [_frac_of(x) for x in _tolist(cy.second_chern_class(in_basis=True))]
        Xi = _inverse([[Qt[a][basis[b]] for b in range(h)] for a in range(h)])
        checks["c2_matches_cytools"] = [sum(Xi[b][a] * c2b[b] for b in range(h)) for a in range(h)] == c2
    except Exception as e:                                   # noqa: BLE001
        notes.append(f"second_chern_class: {_why(e)}")
    try:
        theirs = sorted({tuple(sorted(order[v] for v in s)) for s in _simplices(t, on_faces_dim=2)})
        checks["two_faces_match_cytools"] = [list(x) for x in theirs] == two
    except Exception as e:                                   # noqa: BLE001
        notes.append(f"simplices(on_faces_dim=2): {_why(e)}")
    why = ("kappa or c2.J is not integral in the chart's basis" if not integral else
           f"{tv[1]} of {tv[0]} operators fail transversality" if tv[1] else
           "the Mori cone cap is not in the chart's orthant" if in_orthant is False else
           "no Mori cone cap, and no operator to check transversality with"
           if in_orthant is None and not tv[0] else
           f"chi from kappa is {chi}, not 2 (h11 - h21) = {chi_expected}" if chi != chi_expected else None)
    return {"t": t, "simplices": S, "two_faces": two, "order": order, "kappa": kappa, "c2": c2,
            "chi": chi, "cap": cap, "checks": checks, "notes": notes, "why": why}


def find_phase(p, pts, on, Q, ops, h21, opts, *, cols=None, first=None, seed="") -> tuple:
    """(the first candidate that passes the six checks, or None; [[found_by, why not], ...] for
    the candidates tried before it).  No two phases pass check 5: the chart's orthant would lie
    in the Kahler cones of both (the duals of their caps), whose interiors are disjoint.  So a
    candidate in a phase already seen is not looked at again, and nothing is tried after one
    that passes."""
    cols = list(range(len(Q[0]))) if cols is None else cols
    passed_over, seen, lifted = [], set(), False
    for label, make in _candidates(p, Q, cols, first, opts, seed):
        if label == "heights" and lifted:
            continue
        try:
            t = make()
            S, two, order, tp = _shape(t, pts, on)
            lifted = lifted or label == "heights"
            key = tuple(tuple(x) for x in two)
            if key in seen:
                if not label.startswith("search"):
                    passed_over.append([label, "the phase of an earlier candidate"])
                continue
            att = _integral(t, S, two, order, tp, Q, ops, h21)
        except Exception as e:                               # noqa: BLE001 -- the next candidate
            if opts.get("debug") and not isinstance(e, Reject):
                traceback.print_exc()
            passed_over.append([label, _why(e)])
            continue
        seen.add(key)
        att["found_by"] = label
        if not att["why"]:
            return att, passed_over
        passed_over.append([label, att["why"]])
    return None, passed_over


def _heights(t, order) -> list:
    """CYTools' heights of a triangulation, in the order of the chart's columns."""
    hs = [float(x) for x in _tolist(t.heights())]
    if len(hs) != len(order):
        raise ValueError(f"{len(hs)} heights for {len(order)} points")
    out = [None] * len(hs)
    for x, j in zip(hs, order):
        out[j] = int(x) if x == int(x) else x
    return out


def _polytope_entry(q, pts, matched, att, passed_over, same=None) -> dict:
    """A polytope's entry under mum_points[].polytopes."""
    out = {"index": q["index"], "points": None if pts is None else [list(x) for x in pts],
           "columns_matched": matched, "found_by": None, "kappa": None, "c2_J": None, "chi": None,
           "checks": {}}
    if att is not None:
        out.update(found_by=att["found_by"], kappa=kappa_rows(att["kappa"]),
                   c2_J=[int(x) for x in att["c2"]], chi=int(att["chi"]),
                   checks=dict(att["checks"], same_two_faces_as_representative=same))
        if att["notes"]:
            out["checks"]["notes"] = list(att["notes"])
    if passed_over:
        more = len(passed_over) - PASSED_OVER_KEPT
        out["checks"]["passed_over"] = passed_over[:PASSED_OVER_KEPT] + (
            [["...", f"and {more} more"]] if more > 0 else [])
    return out


_PF = []


def _record_values(kappa, h) -> tuple:
    """(c3(kappa), whether kappa is concise) as toricpf's solve() computes them for a record, or
    None for what cannot be computed: without python-flint, and c3(kappa) at h = 1."""
    if not _PF:
        try:
            _PF.append(_common.import_pf()[0])
        except ImportError:
            _PF.append(None)
    pf = _PF[0]
    if pf is None:
        return None, None
    c3 = concise = None
    if h >= 2:
        try:
            c3 = int(pf.c3_from_kappa(dict(kappa), h)["c3(kappa)"])
        except Exception:                                    # noqa: BLE001 -- a degenerate kappa
            c3 = None
    try:
        concise = bool(pf.kappa_is_concise(dict(kappa), h))
    except Exception:                                        # noqa: BLE001
        concise = None
    return c3, concise


def mum_point(cls, rec, inherit, opts, polytopes) -> dict:
    """The entry of mum_points for the record's chart: the chart, the phase, each polytope's
    points and integral data, and the checks.  polytopes: {index: CYTools' Polytope}."""
    Q = [[int(x) for x in row] for row in rec["charges"]]
    h, n = len(Q), len(Q[0])
    negative = [int(x) for x in (rec.get("negative") or [0])]
    choice, source = rec.get("chart_choice"), "record"
    if choice is None:
        choice = inherit.get("chart_choice")
        source = None if choice is None else \
            (inherit.get("from") or {}).get("chart_choice", "default-run record")
    out = {"charges": Q, "negative": negative, "chart_choice": choice, "chart_choice_from": source,
           "mori_coords": rec.get("mori_coords"), "phase": None, "polytopes": [],
           "checks": {"chart_relation_index": relation_index(Q), "cover_is_p_times": None,
                      "record_agrees": {"mori_coords": None, "c3_kappa": None, "kappa_concise": None}}}
    polys = cls.get("polytopes") or []
    rep = next((q for q in polys if q["index"] == cls.get("representative")), polys[0] if polys else None)
    if rep is None:
        return out
    ops = rec.get("basis_terms") or []
    want_cap = _ray_set(rec.get("mori_coords"))
    pr = _points(polytopes[rep["index"]].points_not_interior_to_facets())
    stop = ("a complete intersection: kappa, c2 and chi are for hypersurfaces" if negative != [0] else
            None if annihilates(Q, pr) else
            "the chart's columns are not the representative's points in CYTools' order")
    entries, taken = {}, {}
    for q in [rep] + [q for q in polys if q is not rep]:          # the representative first
        if stop:
            entries[q["index"]] = _polytope_entry(q, None, None, None, [["chart", stop]])
            continue
        p, r = polytopes[q["index"]], taken.get(rep["index"])
        seed = f"{cls['glsm_id']}/{q['index']}"
        if q is rep:
            pts, cols, same = pr, None, True
            on = facets_through(pts, q["vertices"])
            att, passed_over = find_phase(p, pts, on, Q, ops, int(q["h21"]), opts, seed=seed)
        else:
            pq = _points(p.points_not_interior_to_facets())
            try:
                cols = list(range(n)) if annihilates(Q, pq) else match_points(pr, pq)
                if not annihilates(in_columns(Q, cols), pq):
                    raise ValueError("the matched columns do not annihilate this polytope's points")
            except ValueError as e:
                entries[q["index"]] = _polytope_entry(q, None, None, None, [["columns", str(e)]])
                continue
            pts = [pq[cols[j]] for j in range(n)]
            on = facets_through(pts, q["vertices"])
            att, passed_over = find_phase(p, pts, on, Q, ops, int(q["h21"]), opts, cols=cols, seed=seed,
                                          first=None if r is None else r["simplices"])
            same = None if r is None or att is None else att["two_faces"] == r["two_faces"]
        if att is not None:
            taken[q["index"]] = att
            if q is rep:
                phase = {"found_by": att["found_by"], "simplices": att["simplices"], "heights": None,
                         "two_faces": att["two_faces"], "mori_cone_cap": att["cap"]}
                try:
                    heights = _heights(att["t"], att["order"])
                    if heights_give(att["simplices"], heights, pts, on):
                        phase["heights"] = heights
                    else:
                        att["notes"].append("heights: CYTools' heights do not give these simplices")
                except Exception as e:                       # noqa: BLE001 -- not every one has them
                    att["notes"].append(f"heights: {_why(e)}")
                out["phase"] = phase
        entries[q["index"]] = _polytope_entry(q, pts, False if q is rep else cols != list(range(n)),
                                              att, passed_over, same if att is not None else None)
    out["polytopes"] = [entries[q["index"]] for q in polys]
    r = taken.get(rep["index"])
    if r is not None:
        agrees = out["checks"]["record_agrees"]
        if r["cap"] is not None and want_cap is not None:
            agrees["mori_coords"] = _ray_set(r["cap"]) == want_cap
        c3k, concise = _record_values(r["kappa"], h)
        for key, value in (("c3_kappa", c3k), ("kappa_concise", concise)):
            theirs = rec.get(key) if rec.get(key) is not None else inherit.get(key)
            if value is not None and theirs is not None:
                agrees[key] = value == theirs
        scaled = {}
        for q in polys:
            a = taken.get(q["index"])
            if q is rep or a is None or None in (rep.get("lattice_index"), q.get("lattice_index")):
                continue
            ir, iq = int(rep["lattice_index"]), int(q["lattice_index"])
            keys = set(r["kappa"]) | set(a["kappa"])
            one = {"kappa": all(ir * r["kappa"].get(k, 0) == iq * a["kappa"].get(k, 0) for k in keys),
                   "c2_J": [ir * x for x in r["c2"]] == [iq * x for x in a["c2"]],
                   "chi": ir * r["chi"] == iq * a["chi"]}
            scaled = {k: scaled.get(k, True) and v for k, v in one.items()}
        out["checks"]["cover_is_p_times"] = scaled or None
    return out


def class_line(cls, rec, inherit, opts, ledger=None) -> dict:
    """The line of classes.jsonl for one class of glsm_classes.json: `rec` its current record (or
    None), `inherit` what the class's earlier records in the same chart have of INHERITED
    (scan_ledgers)."""
    from cytools import Polytope
    polys, polytopes = [], {}
    for q in cls.get("polytopes") or ():
        verts = [[int(x) for x in v] for v in q["vertices"]]
        p = polytopes[q["index"]] = Polytope(verts)
        h21 = _h21(p)
        if q.get("h21") is not None and int(q["h21"]) != h21:
            raise ValueError(f"polytope {q['index']}: h21 = {q['h21']} in glsm_classes.json, "
                             f"{h21} by CYTools")
        polys.append({"index": q["index"], "lattice_index": q.get("lattice_index"), "h21": h21,
                      "vertices": verts})
    cls = dict(cls, polytopes=polys)
    rec = rec or {}
    charted = bool(rec.get("charges"))
    line = {"schema": SCHEMA, "glsm_id": cls["glsm_id"], "h11": cls.get("h11"), "glsm": cls.get("glsm"),
            "representative": cls.get("representative"), "polytopes": polys,
            "pf_ideal": {"mum_point": 0 if charted else None, "status": rec.get("status"),
                         "route": rec.get("route"), "filled": rec.get("filled"), "c3": rec.get("c3"),
                         "fingerprint": rec.get("fingerprint"), "orders": rec.get("orders"),
                         "basis_terms": rec.get("basis_terms")},
            "mum_points": [mum_point(cls, rec, inherit or {}, opts, polytopes)] if charted else [],
            "provenance": {"record": None, "export": opts.get("export")}}
    if rec:
        line["provenance"]["record"] = {
            "finished_ts": rec.get("finished_ts"), "status": rec.get("status"),
            "toricpf": (rec.get("environment") or {}).get("toricpf"), "code": code_version(rec),
            "file": ledger}
    return line


# ---------------------------------------------------------------- the ledgers

def scan_ledgers(folder) -> dict:
    """{glsm_id: {"file", "offset", "finished_ts", "inherit"}} over the folder's records*.jsonl,
    without keeping the records: where each class's current record is (the latest finished_ts, a
    later line winning a tie: _common.last_records' rule), and, for a current record that lacks
    one of INHERITED, what generate_pf.py's records of the class in the same chart say of it --
    the newest default-run record that has it, else the newest with other options
    (inherit["from"] says which).  A record made from another record's operators by a tool
    outside the package keeps that record's chart and carries none of the three."""
    current, earlier = {}, {}
    for path in sorted(Path(folder).glob("records*.jsonl")):
        with open(path, "rb") as f:
            while True:
                offset = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if not raw.strip():
                    continue
                try:
                    r = json.loads(raw)
                except json.JSONDecodeError:                  # cut short by a kill: every reader skips it
                    continue
                g = r.get("glsm_id") if isinstance(r, dict) else None
                if g is None:
                    continue
                ts = float(r.get("finished_ts") or 0)
                chart = json.dumps(r.get("charges"))
                if g not in current or ts >= current[g]["ts"]:
                    current[g] = {"file": str(path), "offset": offset, "ts": ts,
                                  "finished_ts": r.get("finished_ts"), "chart": chart}
                made = provenance(r)
                if r.get("charges") and made != "outside":
                    earlier.setdefault(g, []).append((made == "default", ts, chart,
                                                      {k: r.get(k) for k in INHERITED}))
    for g, c in current.items():
        inherit, source = {}, {}
        for default, _, chart, values in sorted(earlier.get(g, ()), key=lambda d: d[:2]):   # the best last
            if chart == c["chart"]:
                for k, v in values.items():
                    if v is not None:
                        inherit[k], source[k] = v, "default-run record" if default else "earlier record"
        c["inherit"] = dict(inherit, **{"from": source})
        del c["ts"], c["chart"]
    return current


def read_record(path, offset) -> dict:
    with open(path, "rb") as f:
        f.seek(offset)
        return json.loads(f.readline())


# ---------------------------------------------------------------- one h11 folder

POLYTOPE_CHECKS = ("c2_matches_cytools", "two_faces_match_cytools", "riemann_roch_integral",
                   "same_two_faces_as_representative", "notes", "passed_over")


def digest(line, seconds=None) -> dict:
    """What the summary needs of a line."""
    mp_ = (line.get("mum_points") or [None])[0]
    prov = line.get("provenance") or {}
    rec = prov.get("record") or {}
    d = {"glsm_id": line["glsm_id"], "status": line["pf_ideal"].get("status"), "chart": mp_ is not None,
         "finished_ts": rec.get("finished_ts"), "record": bool(rec), "seconds": seconds,
         "code": (prov.get("export") or {}).get("code")}
    if mp_ is not None:
        ck = mp_["checks"]
        d.update(phase=(mp_["phase"] or {}).get("found_by"),
                 heights=(mp_["phase"] or {}).get("heights") is not None,
                 chart_choice_from=mp_["chart_choice_from"],
                 relation_index=ck["chart_relation_index"], cover=ck["cover_is_p_times"],
                 agrees=ck["record_agrees"],
                 polytopes=[{"index": q["index"], "found_by": q["found_by"], "matched": q["columns_matched"],
                             **{k: q["checks"].get(k) for k in POLYTOPE_CHECKS}} for q in mp_["polytopes"]])
    return d


def _job(task):
    """(glsm_id, the line as JSON, its digest) or (glsm_id, None, the error), in a worker."""
    gid, t0 = task["cls"]["glsm_id"], time.time()
    try:
        rec = read_record(task["file"], task["offset"]) if task.get("file") else None
        line = class_line(task["cls"], rec, task.get("inherit"), task["opts"],
                          Path(task["file"]).name if task.get("file") else None)
        return gid, json.dumps(line, separators=(",", ":")), digest(line, round(time.time() - t0, 2))
    except Exception as e:                                   # noqa: BLE001 -- recorded; a rerun retries it
        if task["opts"].get("debug"):
            traceback.print_exc()
        here = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == __file__]
        return gid, None, _why(e) + (f" [{here[-1].name}, line {here[-1].lineno}]" if here else "")
    finally:
        if _IN_WORKER:                                       # a module loaded on the way may have
            ignore_signals()                                 # taken Ctrl-C back (cysignals does)


_IN_WORKER = []


def _end_children():
    """Kill the processes still running under this one."""
    for p in mp.active_children():
        try:
            p.kill()
        except Exception:                                    # noqa: BLE001 -- gone already
            pass


def _worker_init():
    """A worker of the pool, before its first class.
      * joblib, which some CYTools steps use, runs in this process instead of starting processes
        of its own: one class runs here at a time, and joblib keeps its processes after the step.
      * When this process ends, it first kills the processes a library left running under it.
        multiprocessing lets a process end only once its children have ended, and the pool waits
        for an ending worker in the thread that hands out the classes and collects the results,
        so a child that stays would hold up every worker.
      * Ctrl-C and a closed terminal are left to the parent, also once CYTools has loaded
        cysignals, which sets its own handler for SIGINT when it loads."""
    os.environ["JOBLIB_MULTIPROCESSING"] = "0"
    warnings.filterwarnings("ignore", message=r"joblib backend '\w+' is not available", category=UserWarning)
    mp_util.Finalize(None, _end_children, exitpriority=100)  # before the join of the children
    try:
        import cytools  # noqa: F401
    except Exception:                                        # noqa: BLE001 -- a class will say what is wrong
        pass
    ignore_signals()
    _IN_WORKER.append(True)


def _stop(ex):
    if ex is None:
        return
    kill = getattr(ex, "terminate_workers", None)             # Python 3.14
    if kill is not None:
        kill()
        return
    procs = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        p.terminate()


def _pool(cores, tasks):
    """Workers that last until the pool is shut down (no max_tasks_per_child): the pool joins a
    worker that ends in the thread that collects the results, so each one that ends in the middle
    of a run holds up the rest while it ends."""
    return ProcessPoolExecutor(min(cores, max(1, tasks)), mp_context=mp.get_context("spawn"),
                               initializer=_worker_init)


def _run(tasks, cores, keep):
    """keep(result) for every task, on `cores` spawned processes.  At most `cores` jobs are out
    at a time, so the classes a dead worker takes with it are known: they are recorded as
    errors, which the next run retries, and the pool is started again."""
    if cores <= 1 or len(tasks) <= 1:
        for task in tasks:
            keep(_job(task))
        return
    queue, running, ex, idle = deque(tasks), {}, None, 0

    def collect(futures) -> bool:
        """keep() what these jobs returned; whether one of them found the pool broken."""
        broken = False
        for f in futures:
            task = running.pop(f)
            try:
                keep(f.result())
            except BrokenProcessPool:
                broken = True
                keep((task["cls"]["glsm_id"], None, DIED))
        return broken

    try:
        while queue or running:
            if ex is None:
                ex = _pool(cores, len(queue))
            broken, out = False, len(queue) + len(running)
            while queue and len(running) < cores and not broken:
                try:
                    f = ex.submit(_job, queue[0])
                except BrokenProcessPool:                     # a worker died since the last look
                    broken = True
                else:
                    running[f] = queue.popleft()
            if running and not broken:
                broken = collect(wait(running, return_when=FIRST_COMPLETED)[0])
            if broken:                                        # the others out share its fate
                collect(list(running))
                ex.shutdown(wait=False, cancel_futures=True)
                ex = None
                idle = idle + 1 if len(queue) + len(running) == out else 0
                if idle >= 3:
                    raise RuntimeError("the worker processes die before they take a class: "
                                       "--cores 1 shows why")
    except BaseException:
        _stop(ex)
        raise
    if ex is not None:
        ex.shutdown()


def _read_lines(path, classes, current) -> tuple:
    """({glsm_id: (the line as JSON, its digest)}, the classes whose last entry is an error, the
    number of entries) of a classes file.  A line stands when it is of this schema, of a class of
    the folder, and made from the class's current record; an error after a line withdraws it."""
    out, failed, entries = {}, set(), 0
    if not path.exists():
        return out, failed, entries
    with open(path, encoding="utf-8") as f:
        for text in f:
            try:
                line = json.loads(text)
            except json.JSONDecodeError:                      # cut short by a kill
                continue
            entries += 1
            g = line.get("glsm_id") if isinstance(line, dict) else None
            out.pop(g, None)
            failed.discard(g)
            if g not in classes:
                continue
            if "error" in line:
                failed.add(g)
                continue
            rec = (line.get("provenance") or {}).get("record")
            if line.get("schema") == SCHEMA and bool(rec) == (g in current) and \
                    (rec or {}).get("finished_ts") == (current.get(g) or {}).get("finished_ts"):
                out[g] = (text.rstrip("\n"), digest(line))
    return out, failed, entries


def _write_whole(path, texts):
    """The lines into the file, or nothing: a temporary file in the same folder, fsync, rename."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _took(seconds) -> str:
    seconds = int(seconds)
    return f"{seconds} s" if seconds < 120 else f"{seconds // 60} min {seconds % 60} s"


def summary(n, digests, total, errors=(), code=None) -> tuple:
    """(the lines of the summary, whether something in it must not be published as it is)."""
    D = list(digests)
    charted = [d for d in D if d["chart"]]
    phased = [d for d in charted if d["phase"]]
    polys = [q for d in charted for q in d["polytopes"]]
    done = [q for q in polys if q["found_by"]]
    phases = Counter(d["phase"].split()[0] if d["phase"] else "none accepted" for d in charted)
    found = Counter(q["found_by"].split()[0] if q["found_by"] else "none accepted" for q in polys)

    def count(items, key, get=lambda x, k: x.get(k)):
        c = Counter(get(x, key) for x in items)
        return (f"{c[True]:,} of {len(items):,}" + (f", {c[False]:,} NOT" if c[False] else "")
                + (f", {c[None]:,} not compared" if c[None] else ""))

    def tally(c):
        return ", ".join(f"{k} {v:,}" for k, v in sorted(c.items())) or "-"

    def ids(items, limit=20):
        items = sorted(items)
        return ", ".join(items[:limit]) + (f", ... ({len(items) - limit} more)" if len(items) > limit else "")

    out = [f"h11 = {n}: {len(D):,} of {total:,} classes have a line"
           + (f"; {len(errors):,} ended in an error" if errors else ""),
           f"  status of the current records: {tally(Counter(str(d['status']) for d in D))}"
           + (f"; without a record: {sum(1 for d in D if not d['record']):,}"
              if any(not d["record"] for d in D) else ""),
           f"  with a chart: {len(charted):,}; without (mum_points empty): {len(D) - len(charted):,}",
           f"  phase found by: {tally(phases)}",
           f"  polytopes: {len(polys):,} in {len(charted):,} classes "
           f"({sum(1 for d in charted if len(d['polytopes']) > 1):,} classes with more than one); found by: "
           f"{tally(found)}; columns matched for {sum(1 for q in polys if q['matched']):,}",
           "  the record agrees: " + "; ".join(
               f"{k} {count(phased, k, lambda d, k: d['agrees'][k])}"
               for k in ("mori_coords", "c3_kappa", "kappa_concise")),
           "  cover = p x quotient (kappa, c2.J, chi): "
           + count([d for d in charted if d["cover"]], None, lambda d, k: all(d["cover"].values()))
           + " classes",
           f"  chart a Z-basis of the relations (index 1): "
           f"{sum(1 for d in charted if d['relation_index'] == 1):,} of {len(charted):,}",
           f"  c2.J as CYTools' second_chern_class: {count(done, 'c2_matches_cytools')} polytopes",
           f"  triangles on the 2-faces as CYTools' simplices(on_faces_dim=2): "
           f"{count(done, 'two_faces_match_cytools')} polytopes",
           f"  chi(O(J_a)) integral: {count(done, 'riemann_roch_integral')}; "
           f"a class's polytopes in one phase: {count(done, 'same_two_faces_as_representative')}",
           f"  heights that give the simplices: {sum(1 for d in phased if d['heights']):,} "
           f"of {len(phased):,} phases",
           f"  chart_choice from: {tally(Counter(str(d['chart_choice_from']) for d in charted))}"]
    notes = Counter(x.split(":")[0] for q in polys for x in q.get("notes") or ())
    if notes:
        out.append(f"  could not be computed (notes): {tally(notes)}")
    timed = sorted((d["seconds"], d["glsm_id"]) for d in D if d.get("seconds") is not None)
    if timed:
        out.append(f"  computed in this run: {len(timed):,} classes, "
                   f"median {statistics.median(t for t, _ in timed):.1f} s, "
                   f"longest {timed[-1][0]:.1f} s ({timed[-1][1]})")
    other = Counter(str(d["code"]) for d in D if code is not None and d["code"] != code)
    if other:
        out.append(f"  {sum(other.values()):,} lines were made by another version of this script "
                   f"({tally(other)}; this one is {code}): --rerun computes them again")

    def where(key):
        return [d["glsm_id"] for d in charted if any(q[key] is False for q in d["polytopes"])]

    lists = [("no phase accepted", [d["glsm_id"] for d in charted if not d["phase"]]),
             ("a polytope without kappa", [d["glsm_id"] for d in phased
                                           if any(not q["found_by"] for q in d["polytopes"])]),
             ("chart not a Z-basis of the relations",
              [d["glsm_id"] for d in charted if d["relation_index"] != 1]),
             ("COVER NOT p x QUOTIENT", [d["glsm_id"] for d in charted
                                         if d["cover"] and not all(d["cover"].values())]),
             ("polytopes of a class in different phases", where("same_two_faces_as_representative")),
             ("2-face triangles differ from CYTools'", where("two_faces_match_cytools")),
             ("c2.J differs from CYTools'", where("c2_matches_cytools")),
             ("no heights", [d["glsm_id"] for d in phased if not d["heights"]])]
    lists += [(f"record_agrees.{k} false", [d["glsm_id"] for d in charted if d["agrees"][k] is False])
              for k in ("mori_coords", "c3_kappa", "kappa_concise")]
    for name, items in lists:
        if items:
            out.append(f"  {name}: {len(items):,}: {ids(items)}")
    why = Counter(f"{c[0].split()[0]}: {c[1]}" for d in charted for q in d["polytopes"]
                  for c in q.get("passed_over") or ())
    if why:
        out.append("  candidates passed over, and why:")
        out += [f"    {k:,} x {reason}" for reason, k in why.most_common(8)]
    for g, e in sorted(errors)[:20]:
        out.append(f"  ERROR {g}: {e}")
    hard = any(d["cover"] and not all(d["cover"].values()) for d in charted)
    return out, hard


def export(n, out_dir=OUTPUTS, cores=1, max_tri=50, only=None, rerun=False, opts=None, say=print) -> int:
    """classes.jsonl of the folder out_dir/h11_n; returns 0 when it is complete and clean, 1 when a
    class has no line or a cover is not p times its quotient, 2 when the folder cannot be used."""
    d = Path(out_dir) / f"h11_{n}"
    if not (d / "glsm_classes.json").exists():
        say(f"h11 = {n}: no glsm_classes.json in {d}")
        return 2
    t0 = time.time()
    classes = {c["glsm_id"]: c for c in json.loads((d / "glsm_classes.json").read_text())["classes"]}
    current = scan_ledgers(d)
    final, partial = d / "classes.jsonl", d / "classes.partial.jsonl"
    lines, _, entries = _read_lines(final, classes, current)
    whole = set(lines) == set(classes) and entries == len(classes)     # complete as it is
    later, failed, _ = _read_lines(partial, classes, current)
    lines.update(later)
    for g in failed:
        lines.pop(g, None)
    if only:
        missing = [x for x in only if not any(g.startswith(x) for g in classes)]
        if missing:
            say(f"h11 = {n}: no class named {', '.join(missing)}")
        todo = sorted(g for g in classes if any(g.startswith(x) for x in only))
    else:
        todo = sorted(g for g in classes if rerun or g not in lines)
    say(f"h11 = {n}: {len(classes):,} classes in {d}, {len(current):,} with a record; "
        f"{len(lines):,} have a line, {len(todo):,} to compute on "
        f"{cores} process{'es' if cores > 1 else ''}  [{_took(time.time() - t0)}]")
    opts = dict(opts or {}, max_tri=max_tri)
    if "export" not in opts:
        opts["export"] = export_provenance()
    tasks = [{"cls": classes[g], "opts": opts, **({k: current[g][k] for k in ("file", "offset", "inherit")}
                                                  if g in current else {})} for g in todo]
    errors, done = {}, 0
    if tasks:
        with open(partial, "ab+") as fh:
            try:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except ImportError:                              # not on macOS / Linux
                pass
            except OSError:
                say(f"h11 = {n}: {partial} is being written by another run")
                return 2
            if fh.seek(0, os.SEEK_END):                      # a line cut short by a kill: end it
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    fh.write(b"\n")

            def keep(result):
                nonlocal done
                g, text, extra = result
                done += 1
                if text is None:
                    errors[g] = extra
                    lines.pop(g, None)
                    fh.write((json.dumps({"glsm_id": g, "error": extra}) + "\n").encode())
                else:
                    errors.pop(g, None)
                    lines[g] = (text, extra)
                    fh.write((text + "\n").encode())
                fh.flush()
                odd = text is None or (extra["chart"] and (
                    not extra["phase"] or False in extra["agrees"].values()
                    or (extra["cover"] and not all(extra["cover"].values()))))
                if odd or done % 200 == 0 or done == len(tasks):
                    what = (f"ERROR {extra}" if text is None else "" if not odd else
                            "no phase accepted" if not extra["phase"] else f"record_agrees {extra['agrees']}"
                            + (f", cover_is_p_times {extra['cover']}" if extra["cover"] else ""))
                    say(f"[{done:>{len(str(len(tasks)))}}/{len(tasks)}] {g} {what}  "
                        f"[{_took(time.time() - t0)}]")
            try:
                _run(tasks, cores, keep)
            except KeyboardInterrupt:
                say(f"\ninterrupted: {done} of {len(tasks)} computed, kept in {partial.name}; "
                    f"the same command takes up the rest")
                raise
            finally:
                fh.flush()
                os.fsync(fh.fileno())
    complete = set(lines) == set(classes)
    if complete and (tasks or not whole):
        _write_whole(final, (lines[g][0] for g in sorted(lines)))
    if complete and partial.exists():
        partial.unlink()
    text, hard = summary(n, [v[1] for v in lines.values()], len(classes), errors.items(),
                         (opts["export"] or {}).get("code"))
    for row in text:
        say(row)
    say(f"  -> {final}  [{_took(time.time() - t0)}]" if complete else
        f"  NOT COMPLETE: {len(classes) - len(lines):,} classes have no line; what is done is in "
        f"{partial.name}, and the same command takes up the rest")
    return 0 if complete and not hard else 1


def topcom_works() -> bool:
    """Whether Polytope.all_triangulations (TOPCOM) gives a triangulation on this machine."""
    try:
        from cytools import Polytope
        found = Polytope(MODELS["quintic"]["polytopes"][0]["vertices"]).all_triangulations(
            only_fine=True, only_regular=True, only_star=True, as_list=False)
        return next(iter(found), None) is not None
    except Exception:                                        # noqa: BLE001
        return False


def export_provenance() -> dict:
    """What made a line: this script, at the commit of its checkout ("+dirty" with uncommitted
    changes under src/ or scripts/), the installed toricpf and CYTools, and whether
    all_triangulations works here."""
    env = _common.environment()
    git = env.get("git")
    return {"script": SCRIPT, "toricpf": _common._dist_version("toricpf"),
            "code": None if git is None else git + ("+dirty" if env.get("git_dirty") else ""),
            "cytools": env.get("cytools"), "topcom": topcom_works(), "date": time.strftime("%Y-%m-%d")}


# ---------------------------------------------------------------- the self-test

def _poly(*factors):
    """A product of linear forms in theta: each factor (coefficients, constant)."""
    h = len(factors[0][0])
    out = {(0,) * h: 1}
    for coeffs, const in factors:
        lin = {tuple(int(i == a) for i in range(h)): c for a, c in enumerate(coeffs) if c}
        if const:
            lin[(0,) * h] = const
        new = {}
        for a, x in out.items():
            for b, y in lin.items():
                k = tuple(i + j for i, j in zip(a, b))
                new[k] = new.get(k, 0) + x * y
        out = {k: v for k, v in new.items() if v}
    return out


def _operator(*parts):
    """basis_terms of sum over parts (z-exponent, coefficient, theta-polynomial)."""
    acc = {}
    for m, c, poly in parts:
        for b, v in poly.items():
            acc[(tuple(m), b)] = acc.get((tuple(m), b), 0) + c * v
    return [[list(m), list(b), str(v)] for (m, b), v in sorted(acc.items()) if v]


def _four_theta(a):
    """(4 theta_a + 1)(4 theta_a + 2)(4 theta_a + 3) in two variables."""
    return _poly(*[([4 * int(i == a) for i in range(2)], k) for k in (1, 2, 3)])


# Models with known operators.  "chart": the charges of each non-origin point of the representative
# (the first polytope), one entry per row; a record's charges list them in CYTools' order of the
# points, origin first.  In each chart the rows are the generators of the Mori cone.  "expect":
# kappa, c2.J, chi and h21 of each polytope, from the literature.
MODELS = {
    # P^4[5] and its free Z/5 quotient (polys1.txt, 5 and 3): one GLSM, kappa 5 and 1
    "quintic": {
        "polytopes": [
            {"index": 5, "lattice_index": 1,
             "vertices": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-1, -1, -1, -1]]},
            {"index": 3, "lattice_index": 5,
             "vertices": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 2, 3, 5], [-2, -3, -4, -5]]}],
        "chart": {(1, 0, 0, 0): [1], (0, 1, 0, 0): [1], (0, 0, 1, 0): [1], (0, 0, 0, 1): [1],
                  (-1, -1, -1, -1): [1]},
        "operators": [_operator(([0], 1, _poly(*[([1], 0)] * 4)),
                                ([1], -5, _poly(*[([5], k) for k in (1, 2, 3, 4)])))],
        "c3": 0, "c3_kappa": None,
        "expect": [{"kappa": [[0, 0, 0, 5]], "c2_J": [50], "chi": -200, "h21": 101},
                   {"kappa": [[0, 0, 0, 1]], "c2_J": [10], "chi": -40, "h21": 21}]},
    # the bicubic in P^2 x P^2 and its free Z/3 quotient (polys2.txt, 30 and 16)
    "bicubic": {
        "polytopes": [
            {"index": 30, "lattice_index": 1,
             "vertices": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, -1, -1, 0], [0, 0, 0, 1],
                          [-1, 0, 0, -1]]},
            {"index": 16, "lattice_index": 3,
             "vertices": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, -1, -1, 0], [1, 1, 2, 3],
                          [-2, -1, -2, -3]]}],
        "chart": {(1, 0, 0, 0): [1, 0], (0, 0, 0, 1): [1, 0], (-1, 0, 0, -1): [1, 0],
                  (0, 1, 0, 0): [0, 1], (0, 0, 1, 0): [0, 1], (0, -1, -1, 0): [0, 1]},
        "operators": [
            _operator(([0, 0], 1, {(2, 0): 1, (1, 1): -1, (0, 2): 1}),
                      ([1, 0], -3, _poly(([3, 3], 1), ([3, 3], 2))),
                      ([0, 1], -3, _poly(([3, 3], 1), ([3, 3], 2)))),
            _operator(([0, 0], 1, {(3, 0): 1}), ([1, 0], -1, _poly(*[([3, 3], k) for k in (1, 2, 3)])))],
        "c3": 1, "c3_kappa": 1,
        "expect": [{"kappa": [[0, 0, 1, 3], [0, 1, 1, 3]], "c2_J": [36, 36], "chi": -162, "h21": 83},
                   {"kappa": [[0, 0, 1, 1], [0, 1, 1, 1]], "c2_J": [12, 12], "chi": -54, "h21": 29}]},
    # P(1,1,2,2,2)[8]: a point on an edge, one phase
    "octic": {
        "polytopes": [
            {"index": 1, "lattice_index": 1,
             "vertices": [[0, 0, 0, 1], [-2, -2, -2, -1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}],
        "chart": {(0, 0, 0, 1): [0, 1], (-2, -2, -2, -1): [0, 1], (1, 0, 0, 0): [1, 0], (0, 1, 0, 0): [1, 0],
                  (0, 0, 1, 0): [1, 0], (-1, -1, -1, 0): [1, -2]},
        "operators": [
            _operator(([0, 0], 1, _poly(([0, 1], 0), ([0, 1], 0))),
                      ([0, 1], -1, _poly(([1, -2], 0), ([1, -2], -1)))),
            _operator(([0, 0], 1, _poly(([1, 0], 0), ([1, 0], 0), ([1, -2], 0))),
                      ([1, 0], -4, _four_theta(0)))],
        "c3": 1, "c3_kappa": 1,
        "expect": [{"kappa": [[0, 0, 0, 8], [0, 0, 1, 4]], "c2_J": [56, 24], "chi": -168, "h21": 86}]},
}
# A polytope with two phases: the parallelogram a + b = c + d is a 2-face, and the two fine regular
# star triangulations differ by its diagonal.  One class, two MUM charts; in each the same numbers.
_FLOP = {"a": (1, 0, 0, 0), "b": (-1, -1, -1, 0), "c": (0, 0, 0, 1), "d": (0, -1, -1, -1),
         "e": (0, 1, 0, 0), "f": (0, 0, 1, 0)}
for _name, _up, _down in (("flop, diagonal c-d", "ab", "cd"), ("flop, diagonal a-b", "cd", "ab")):
    MODELS[_name] = {
        "polytopes": [{"index": 1, "lattice_index": 1, "vertices": [list(_FLOP[x]) for x in "abcdef"]}],
        "chart": {_FLOP[x]: [int(x in _up) - int(x in _down), int(x in _down + "ef")] for x in "abcdef"},
        "operators": [
            _operator(([0, 0], 1, _poly(([1, 0], 0), ([1, 0], 0))),
                      ([1, 0], -1, _poly(([1, -1], 0), ([1, -1], 0)))),
            _operator(([0, 0], 1, _poly(([0, 1], 0), ([-1, 1], 0), ([-1, 1], 0))),
                      ([0, 1], -4, _four_theta(1)))],
        "c3": 1, "c3_kappa": 1,
        "expect": [{"kappa": [[0, 1, 1, 4], [1, 1, 1, 8]], "c2_J": [24, 56], "chi": -168, "h21": 86}]}
del _name, _up, _down


def model_chart(name, points) -> list:
    """A model's chart with its columns in the order of `points` (the origin first)."""
    chart = MODELS[name]["chart"]
    h = len(next(iter(chart.values())))
    return [[-sum(v[a] for v in chart.values())] + [chart[tuple(q)][a] for q in points[1:]] for a in range(h)]


def model_class(name, glsm_id=None, **record) -> tuple:
    """(a class as glsm_classes.json lists it, its record) for a model: the record's chart has its
    columns in the order CYTools gives the representative's points."""
    from cytools import Polytope
    m = MODELS[name]
    rep = m["polytopes"][0]
    Q = model_chart(name, _points(Polytope(rep["vertices"]).points_not_interior_to_facets()))
    h = len(Q)
    gid = glsm_id or _common.glsm_id(Q)
    cls = {"glsm_id": gid, "h11": h, "kind": "points", "n_points": len(Q[0]), "glsm": Q,
           "polytopes": [dict(q, h21=None) for q in m["polytopes"]], "representative": rep["index"]}
    rec = {"glsm_id": gid, "h11": h, "status": "proven", "proven": True, "route": "filtration",
           "filled": True, "c3": m["c3"], "c3_kappa": m["c3_kappa"], "kappa_concise": True,
           "charges": Q, "negative": [0],
           "mori_coords": [[int(i == a) for i in range(h)] for a in range(h)],
           "orders": [max(sum(b) for _, b, _ in op) for op in m["operators"]], "fingerprint": "selftest",
           "basis_terms": m["operators"], "chart_choice": {"method": "min_degree", "index": 0},
           "finished_ts": 1.0, "environment": {"git": "selftest", "toricpf": "0"}}
    rec.update(record)
    return cls, rec


def selftest(say=print) -> bool:
    """Without CYTools: the algebra on the models.  With CYTools (or a stand-in for it): every
    model through class_line, which makes each CYTools call the export makes -- the default
    triangulation, heights lifted from a chart, another polytope triangulated by simplices,
    all_triangulations, the simplices on the 2-faces, the heights -- against the literature's
    numbers."""
    ok = True

    def check(cond, what):
        nonlocal ok
        ok &= bool(cond)
        if not cond:
            say(f"  FAILED: {what}")

    quintic, quotient = [q["vertices"] for q in MODELS["quintic"]["polytopes"]]
    check(relation_index([[-5, 1, 1, 1, 1, 1]]) == 1 and relation_index([[-25, 5, 5, 5, 5, 5]]) == 5
          and relation_index([[-3, 1, 1, 1, 0, 0, 0], [-9, 1, 1, 1, 2, 2, 2]]) == 2, "relation_index")
    O = [[0, 0, 0, 0]]
    check(len(facet_normals(quintic)) == 5 and all(c == -1 for _, c in facet_normals(quotient)),
          "facet_normals")
    star = [[0] + list(s) for s in itertools.combinations(range(1, 6), 4)]
    ten = two_face_triangles(star, facets_through(O + quintic, quintic))
    check(len(ten) == 10 and two_face_triangles(star, facets_through(O + quotient, quotient)) == ten,
          "two_face_triangles: the ten triangles of a 4-simplex")
    cols = match_points(O + quintic, O + quotient[::-1])
    check(cols[0] == 0 and sorted(cols) == list(range(6))
          and annihilates(in_columns([[-5, 1, 1, 1, 1, 1]], cols), O + quotient[::-1]), "match_points")
    try:
        match_points(O + quintic, O + MODELS["octic"]["polytopes"][0]["vertices"])
        check(False, "match_points takes the quintic's points onto the octic's")
    except ValueError:
        pass
    square = [(0, 0, 0, 0)] + [_FLOP[x] for x in "abcdef"]       # a + b = c + d
    on = facets_through(square, square[1:])
    cd = [[0, 1, 3, 4, 5], [0, 1, 3, 4, 6], [0, 1, 3, 5, 6], [0, 1, 4, 5, 6],
          [0, 2, 3, 4, 5], [0, 2, 3, 4, 6], [0, 2, 3, 5, 6], [0, 2, 4, 5, 6]]
    check(heights_give(cd, [0, 5, 5, 0, 0, 1, 2], square, on)
          and not heights_give(cd, [0, 0, 0, 5, 5, 1, 2], square, on)
          and not heights_give(cd, [0] * 7, square, on), "heights_give: the two diagonals of a parallelogram")
    for name, m in MODELS.items():
        pts = [(0, 0, 0, 0)] + list(m["chart"])
        Q = model_chart(name, pts)
        h, e = len(Q), m["expect"][0]
        check(annihilates(Q, pts) and relation_index(Q) == 1, f"{name}: the chart")
        check(c2_from_kappa(e["kappa"], Q) == e["c2_J"] and chi_from_kappa(e["kappa"], Q) == e["chi"]
              and e["chi"] == 2 * (h - e["h21"]), f"{name}: c2.J and chi from kappa")
        good = transversality(m["operators"], e["kappa"], h)
        other = [e["kappa"][0][:3] + [e["kappa"][0][3] + 1]] + e["kappa"][1:]
        bad = transversality(m["operators"], other, h)
        check(good[1] == 0 and (h == 1 or (good[0] == len(m["operators"]) and bad[1] > 0)),
              f"{name}: transversality {good}, with another kappa {bad}")
        hts = chart_heights(Q, name)
        check(all(_dot(row, hts) > 0 for row in Q) and hts[0] == 0, f"{name}: chart_heights")
    say("the algebra on the models: " + ("ok" if ok else "FAILED"))
    try:
        import cytools
    except ImportError:
        say("CYTools is not importable: the CYTools calls were not tested")
        say("SELFTEST " + ("PASSED (without CYTools)" if ok else "FAILED"))
        return ok
    topcom = topcom_works()
    say(f"CYTools {_common._dist_version('cytools') or getattr(cytools, '__version__', '?')}; "
        f"all_triangulations (TOPCOM) works: {topcom}")
    phases = {}
    for kinds in (CANDIDATES, ("default", "search")):
        for name, m in MODELS.items():
            if kinds != CANDIDATES and not name.startswith("flop"):
                continue
            try:
                cls, rec = model_class(name)
                line = class_line(cls, rec, {}, {"candidates": kinds, "max_tri": 50, "export": None},
                                  "selftest")
            except Exception as e:                           # noqa: BLE001
                check(False, f"{name}: {type(e).__name__}: {e}")
                continue
            line = json.loads(json.dumps(line))               # as it is written
            mp_ = line["mum_points"][0]
            ph, ck = mp_["phase"], mp_["checks"]
            got = [{k: q[k] for k in ("kappa", "c2_J", "chi")} for q in mp_["polytopes"]]
            want = [{k: e[k] for k in ("kappa", "c2_J", "chi")} for e in m["expect"]]
            more = [f"{k} {q['checks'][k]}" for q in mp_["polytopes"] for k in ("notes", "passed_over")
                    if q["checks"].get(k)]
            say(f"{name}{'' if kinds == CANDIDATES else ' (without the heights)'}: phase found by "
                f"{ph and ph['found_by']}; polytopes "
                + ", ".join(f"#{q['index']} by {q['found_by']}"
                            + (" (columns matched)" if q["columns_matched"] else "")
                            for q in mp_["polytopes"])
                + f"; record_agrees {ck['record_agrees']}"
                + (f"; cover_is_p_times {ck['cover_is_p_times']}" if ck["cover_is_p_times"] else "")
                + ("; " + "; ".join(more) if more else ""))
            if kinds != CANDIDATES and ph is None and not topcom:
                say("  (no TOPCOM: the search was not tested)")
                continue
            check(got == want, f"{name}: kappa, c2.J, chi {got}, expected {want}")
            check([q["h21"] for q in line["polytopes"]] == [e["h21"] for e in m["expect"]], f"{name}: h21")
            check(ph is not None and ck["chart_relation_index"] == 1
                  and ck["record_agrees"]["mori_coords"] is True
                  and False not in ck["record_agrees"].values(), f"{name}: the checks {ck}")
            check(all(q["checks"].get(k) is True for q in mp_["polytopes"] for k in
                      ("integral", "mori_cone_cap_in_orthant", "riemann_roch_integral",
                       "same_two_faces_as_representative"))
                  and all(q["checks"].get(k) is not False for q in mp_["polytopes"] for k in
                          ("c2_matches_cytools", "two_faces_match_cytools")),
                  f"{name}: {[q['checks'] for q in mp_['polytopes']]}")
            missing = [k for k in ("c2_matches_cytools", "two_faces_match_cytools")
                       if any(q["checks"].get(k) is None for q in mp_["polytopes"])]
            if ph is not None and (missing or ph["heights"] is None):
                say("  note: " + ", ".join(missing + ["heights"] * (ph["heights"] is None))
                    + " not available from this CYTools (the lines say null)")
            if len(m["expect"]) > 1:
                check(ck["cover_is_p_times"] == {"kappa": True, "c2_J": True, "chi": True}
                      and mp_["polytopes"][1]["found_by"] == "representative", f"{name}: the quotient")
            if ph is not None:
                phases[(name, kinds)] = (ph["found_by"].split()[0], ph["two_faces"])
    flops = [name for name in MODELS if name.startswith("flop")]
    for kinds, second in ((CANDIDATES, "heights"), (("default", "search"), "search")):
        got = [phases.get((name, kinds)) for name in flops]
        if all(got):
            check(sorted(f[0] for f in got) == ["default", second],
                  f"the two charts of the polytope with two phases were found by {[f[0] for f in got]}: "
                  f"one is the default triangulation's, the other needs the {second}")
            check(got[0][1] != got[1][1], "the two charts of the polytope with two phases are in one phase")
    say("SELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, nargs="?", help="h11 (or the smallest h11, with m)")
    ap.add_argument("m", type=int, nargs="?", help="the largest h11 (default: n)")
    ap.add_argument("--out", default=str(OUTPUTS), help="the outputs folder, with h11_N/ in it")
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--max-triangulations", type=int, default=50,
                    help="triangulations of all_triangulations to try when neither the default one nor "
                         "the heights give the record's phase (0: none)")
    ap.add_argument("--only", help="a comma list of glsm_ids or prefixes: these classes, again")
    ap.add_argument("--rerun", action="store_true", help="every class again")
    ap.add_argument("--debug", action="store_true", help="print the traceback of what fails")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    os.environ["JOBLIB_MULTIPROCESSING"] = "0"               # with --cores 1 as in a worker
    if a.selftest:
        return 0 if selftest() else 1
    if a.n is None:
        ap.error("give h11 (or --selftest)")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")
    stop_on_signals()                         # kill or a closed terminal: as Ctrl-C
    opts = {"export": export_provenance(), "debug": a.debug}
    print(f"{SCRIPT} at {opts['export']['code']}: CYTools {opts['export']['cytools']}, "
          f"all_triangulations (TOPCOM) works: {opts['export']['topcom']}", flush=True)
    only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
    worst = 0
    try:
        for n in range(a.n, (a.m or a.n) + 1):
            worst = max(worst, export(n, a.out, cores=a.cores, max_tri=a.max_triangulations, rerun=a.rerun,
                                      only=only, opts=opts, say=lambda s: print(s, flush=True)))
    except KeyboardInterrupt:
        return 130
    return worst


if __name__ == "__main__":
    sys.exit(main())
