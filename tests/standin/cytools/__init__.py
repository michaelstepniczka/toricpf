"""A stand-in for the CYTools calls scripts/export_classes.py makes, for tests without CYTools.

Its geometry is real and exact (rational arithmetic, brute force), and meant for the small
reflexive 4-polytopes of the tests only:
  * the facets, the lattice points and the face each lies on; the points not interior to facets
    in CYTools' order (the origin, then by the number of facets through them, then by
    coordinates); h11 and h21 by Batyrev's formulas;
  * fine star triangulations: from heights (the regular triangulation of each facet's points,
    coned from the origin -- what CYTools' make_star gives), from simplices, a default one, and
    all that a grid of heights finds;
  * the hypersurface of a triangulation: a charge matrix that is the identity on a divisor
    basis, the triple intersection numbers from the fan (1/|det| on the maximal cones, the linear
    relations for the rest), c2 as the sum of D_i D_j over i < j, and the Mori cone from the walls.

Nothing is taken from scripts/export_classes.py, so the numbers it reads here are an
independent check of what it does with them.  tests/test_export_classes.py compares them with
the literature's.

The switches below make it behave like other versions of CYTools.  Three more are read from the
environment, so that they reach worker processes:
  * CYTOOLS_STANDIN_EXIT, a JSON list of vertices: a worker process that is asked for that
    polytope exits at once, as a crash in a library would make it;
  * CYTOOLS_STANDIN_CHILD, seconds: a worker process starts, with its first polytope, a process
    of its own that runs that long, as joblib's processes stay after the step that used them;
  * CYTOOLS_STANDIN_SIGINT: importing this module sets a handler for SIGINT, as importing
    cysignals (which CYTools loads) does.
"""
from __future__ import annotations

import itertools
import json
import multiprocessing
import os
import random
import signal
import time
from fractions import Fraction
from math import gcd

import numpy as np

STANDIN = True
LABEL_SHIFT = 0           # the label of point j > 0 is j + LABEL_SHIFT (CYTools: labels, not positions)
SIMPLICES_AS_INDICES = True   # False: Triangulation.simplices() takes no as_indices= (older CYTools)
TOPCOM = True             # False: all_triangulations raises, as without TOPCOM
MORI_CONE_CAP = True      # False: CalabiYau.mori_cone_cap raises, as a CYTools without it
WRONG_HEIGHTS = False     # True: Triangulation.heights() gives heights of no use
CALLS = []                # what was asked of Polytope.triangulate, for the tests

_UNSET = object()
ORIGIN = (0, 0, 0, 0)
_CHILDREN = []

if os.environ.get("CYTOOLS_STANDIN_SIGINT"):
    signal.signal(signal.SIGINT, signal.default_int_handler)


# ---------------------------------------------------------------- exact algebra

def _dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def _solve(A, b):
    """x with A x = b for a square matrix A, as Fractions; ValueError if A is singular."""
    n = len(A)
    M = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(A, b)]
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None:
            raise ValueError("singular")
        M[c], M[p] = M[p], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [row[n] for row in M]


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


def _det(M):
    """The determinant of a square matrix (Fractions)."""
    A = [[Fraction(x) for x in r] for r in M]
    n, d = len(A), Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            A[c], A[p] = A[p], A[c]
            d = -d
        d *= A[c][c]
        for r in range(c + 1, n):
            if A[r][c] != 0:
                f = A[r][c] / A[c][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return d


def _primitive(v):
    """A rational vector scaled by a positive number to coprime integers."""
    den = 1
    for x in v:
        den = den * Fraction(x).denominator // gcd(den, Fraction(x).denominator)
    w = [int(Fraction(x) * den) for x in v]
    g = 0
    for x in w:
        g = gcd(g, x)
    return tuple(x // (g or 1) for x in w)


def _edge_points(a, b):
    """The number of lattice points in the interior of the segment from a to b."""
    g = 0
    for x, y in zip(a, b):
        g = gcd(g, x - y)
    return g - 1


def _walls(vectors):
    """The facets of the pointed cone of full dimension that the integer vectors generate, as
    primitive inward normals: the hyperplanes spanned by dim - 1 independent generators with
    the cone on one side."""
    G = sorted({_primitive(v) for v in vectors if any(v)})
    d = len(G[0])
    if d == 1:
        if len(G) != 1:
            raise ValueError("not a pointed cone")
        return {G[0]}
    walls = set()
    for S in itertools.combinations(G, d - 1):
        if _rank(S) < d - 1:
            continue
        w = _normal(S)
        signs = {(_dot(w, g) > 0) - (_dot(w, g) < 0) for g in G}
        if signs <= {0, 1}:
            walls.add(_primitive(w))
        elif signs <= {0, -1}:
            walls.add(_primitive([-x for x in w]))
    return walls


def _rays(walls):
    """The extremal rays (primitive) of the pointed cone {x : <w, x> >= 0 for every wall w}."""
    W = sorted(walls)
    d = len(W[0])
    if d == 1:
        return [W[0]]
    rays = set()
    for S in itertools.combinations(W, d - 1):
        if _rank(S) < d - 1:
            continue
        x = _normal(S)
        signs = {(_dot(w, x) > 0) - (_dot(w, x) < 0) for w in W}
        if signs <= {0, 1}:
            rays.add(_primitive(x))
        elif signs <= {0, -1}:
            rays.add(_primitive([-c for c in x]))
    return sorted(rays)


def _normal(S):
    """A nonzero vector orthogonal to the d - 1 independent vectors of S in Q^d."""
    d = len(S[0])
    for i in range(d):                     # w_i = 1, and the rest from the equations
        A = [[v[j] for j in range(d) if j != i] for v in S]
        try:
            rest = _solve(A, [-v[i] for v in S])
        except ValueError:
            continue
        return rest[:i] + [Fraction(1)] + rest[i:]
    raise ValueError("dependent vectors")


# ---------------------------------------------------------------- a reflexive 4-polytope

_GEOMETRY = {}


class _Geometry:
    """What does not depend on the triangulation, computed once per polytope."""

    def __init__(self, V):
        normals = set()
        for S in itertools.combinations(V, 4):
            try:
                m = _solve(S, [-1] * 4)               # the hyperplane <m, x> = -1 through S
            except ValueError:
                continue
            if all(_dot(m, v) >= -1 for v in V):
                normals.add(tuple(m))
        if not normals or any(x.denominator != 1 for m in normals for x in m):
            raise ValueError("not a reflexive polytope")
        self.normals = sorted(tuple(int(x) for x in m) for m in normals)
        self.vertices = [v for v in V
                         if _rank([m for m in self.normals if _dot(m, v) == -1]) == 4]
        self.facets_of = {}
        for x in self._lattice_points(V, self.normals):
            self.facets_of[x] = tuple(k for k, m in enumerate(self.normals) if _dot(m, x) == -1)
        boundary = sorted((x for x in self.facets_of if any(x)),
                          key=lambda x: (-len(self.facets_of[x]), x))
        self.all_points = [ORIGIN] + boundary
        self.points = [x for x in self.all_points if len(self.facets_of[x]) != 1]
        n = len(self.points)
        self.facets = []                        # per facet: its points, and its possible cells
        for k in range(len(self.normals)):
            idx = [j for j in range(1, n) if k in self.facets_of[self.points[j]]]
            cells = []
            for F in itertools.combinations(idx, 4):
                A = [[self.points[j][i] for j in F] for i in range(4)]
                if _det(A) == 0:
                    continue
                cells.append((F, {q: _solve(A, self.points[q]) for q in idx if q not in F}))
            self.facets.append((idx, cells))
        self.volume = sum(self.cell_volume(c) for c in self.star_cells(self.default_heights()))
        self._hodge = self._frsts = None

    @staticmethod
    def _lattice_points(V, normals):
        box = [range(min(v[i] for v in V), max(v[i] for v in V) + 1) for i in range(4)]
        return [x for x in itertools.product(*box) if all(_dot(m, x) >= -1 for m in normals)]

    def cell_volume(self, cell):
        return abs(_det([self.points[j] for j in cell if j != 0]))

    def default_heights(self):
        """Near the Delaunay heights |p|^2, pushed off the walls in a fixed way."""
        for seed in range(50):
            rng = random.Random(seed)
            heights = [10 ** 7 * _dot(p, p) + int(10 ** 6 * rng.random()) for p in self.points]
            try:
                self.star_cells(heights)
                return heights
            except ValueError:
                continue
        raise ValueError("no default heights off the walls")

    def star_cells(self, heights):
        """The star triangulation whose boundary is, in each facet, the regular triangulation
        of the facet's points for these heights (the origin's height plays no part: this is
        the triangulation of the heights with the origin's lowered).  ValueError on a tie."""
        cells = set()
        for _, candidates in self.facets:
            for F, lam in candidates:
                gaps = [heights[q] - sum(c * heights[j] for c, j in zip(lam[q], F)) for q in lam]
                if all(g > 0 for g in gaps):
                    cells.add((0,) + F)
                elif all(g >= 0 for g in gaps):
                    raise ValueError("the heights do not define a unique triangulation")
        return sorted(cells)

    def is_fine(self, cells):
        return {j for c in cells for j in c} == set(range(len(self.points)))

    def check_cells(self, cells):
        """ValueError unless the cells are a star triangulation: each the origin with four
        independent points of one facet, no cell twice, and the facets' volumes add up."""
        if len(set(cells)) != len(cells):
            raise ValueError("a simplex is given twice")
        for c in cells:
            if len(c) != 5 or c[0] != 0 or len(set(c)) != 5:
                raise ValueError(f"{c} is not a simplex with the origin")
            if not set.intersection(*(set(self.facets_of[self.points[j]]) for j in c[1:])):
                raise ValueError(f"{c} does not lie in a facet")
            if self.cell_volume(c) == 0:
                raise ValueError(f"{c} is degenerate")
        if sum(self.cell_volume(c) for c in cells) != self.volume:
            raise ValueError("the simplices do not fill the polytope")
        walls = {}
        for c in cells:
            for w in itertools.combinations(c[1:], 3):
                walls[w] = walls.get(w, 0) + 1
        if any(k != 2 for k in walls.values()):
            raise ValueError("the simplices do not meet face to face")

    def frsts(self):
        """The fine regular star triangulations that heights on a small grid give, sorted."""
        if self._frsts is None:
            n, found = len(self.points), set()
            rng = random.Random(1)
            jiggle = [int(7 * rng.random()) for _ in range(n)]
            for grid in itertools.product(range(3), repeat=n - 1):
                heights = [0] + [100 * a + jiggle[j] for j, a in enumerate(grid, 1)]
                try:
                    cells = self.star_cells(heights)
                except ValueError:
                    continue
                if self.is_fine(cells):
                    found.add(tuple(cells))
            self._frsts = sorted(found)
        return self._frsts

    def two_faces(self):
        """The 2-faces, each as the set of the points (positions) on it."""
        out = []
        for a, b in itertools.combinations(range(len(self.normals)), 2):
            on = [j for j, p in enumerate(self.points) if j and {a, b} <= set(self.facets_of[p])]
            if len(on) >= 3 and _rank([[x - y for x, y in zip(self.points[j], self.points[on[0]])]
                                       for j in on[1:]]) == 2:
                out.append(frozenset(on))
        return out

    def triangles(self, cells):
        """The triangles of the cells that lie in 2-faces."""
        faces = self.two_faces()
        return sorted({t for c in cells for t in itertools.combinations(c[1:], 3)
                       if any(set(t) <= f for f in faces)})

    def hodge(self):
        """(h11, h21, favorable) by Batyrev's formulas: l - 5 - (points interior to facets)
        + (over the points interior to 2-faces: the interior points of the dual edge)."""
        if self._hodge is None:
            def count(facets_of, duals):
                inner = sum(1 for f in facets_of.values() if len(f) == 1)
                extra = sum(_edge_points(duals[f[0]], duals[f[1]])
                            for f in facets_of.values() if len(f) == 2)
                return len(facets_of) - 5 - inner + extra, extra
            h11, extra = count(self.facets_of, self.normals)
            dual = {y: tuple(k for k, v in enumerate(self.vertices) if _dot(v, y) == -1)
                    for y in self._lattice_points(self.normals, self.vertices)}
            h21, _ = count(dual, self.vertices)
            self._hodge = (h11, h21, extra == 0)
        return self._hodge


def _geometry(points):
    V = tuple(sorted({tuple(int(x) for x in p) for p in points}))
    if any(len(v) != 4 for v in V):
        raise ValueError("the stand-in knows polytopes of dimension 4 only")
    if V not in _GEOMETRY:
        _GEOMETRY[V] = _Geometry(V)
    return _GEOMETRY[V]


class Polytope:
    def __init__(self, points, labels=None, backend=None):
        points = points.tolist() if hasattr(points, "tolist") else points
        fatal = os.environ.get("CYTOOLS_STANDIN_EXIT")
        if fatal and multiprocessing.parent_process() is not None and \
                sorted(tuple(v) for v in json.loads(fatal)) == \
                sorted(tuple(int(x) for x in v) for v in points):
            os._exit(3)
        child = os.environ.get("CYTOOLS_STANDIN_CHILD")
        if child and not _CHILDREN and multiprocessing.parent_process() is not None:
            p = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(float(child),))
            p.start()
            _CHILDREN.append(p)
        self._g = _geometry(points)

    def _label(self, j):
        return j if j == 0 else j + LABEL_SHIFT

    @property
    def labels_not_facet(self):
        return tuple(self._label(j) for j in range(len(self._g.points)))

    def points_not_interior_to_facets(self, as_indices=False):
        return np.array(self._g.points)

    pts_not_facets = points_not_interior_to_facets

    def points(self, as_indices=False):
        return np.array(self._g.all_points)

    def vertices(self, as_indices=False):
        return np.array(self._g.vertices)

    def is_reflexive(self):
        return True

    def h11(self, lattice="N"):
        return self._g.hodge()[0]

    def h12(self, lattice="N"):
        return self._g.hodge()[1]

    h21 = h12

    def is_favorable(self, lattice):
        return self._g.hodge()[2]

    def triangulate(self, *, include_points_interior_to_facets=None, points=None, make_star=None,
                    simplices=None, check_input_simplices=True, heights=None, check_heights=True,
                    backend="cgal", verbosity=1, seed=None):
        g = self._g
        n = len(g.points)
        if include_points_interior_to_facets or points is not None:
            raise NotImplementedError("the stand-in triangulates the points not interior to facets")
        CALLS.append("simplices" if simplices is not None else "heights" if heights is not None
                     else "default")
        if simplices is not None:
            where = {self._label(j): j for j in range(n)}
            S = [[int(x) for x in s] for s in (simplices.tolist() if hasattr(simplices, "tolist")
                                              else simplices)]
            if any(x not in where for s in S for x in s):
                raise ValueError("a simplex names a point that is not a label of this polytope")
            cells = sorted(tuple(sorted(where[x] for x in s)) for s in S)
            if check_input_simplices:
                g.check_cells(cells)
            return Triangulation(self, cells, None)
        if heights is None:
            hs = g.default_heights()
            return Triangulation(self, g.star_cells(hs), hs)
        hs = [Fraction(x) for x in (heights.tolist() if hasattr(heights, "tolist") else heights)]
        if len(hs) == len(g.all_points) != n:               # given for every lattice point
            hs = [hs[g.all_points.index(p)] for p in g.points]
        if len(hs) != n:
            raise ValueError(f"{len(hs)} heights for {n} points")
        if not make_star:
            raise NotImplementedError("the stand-in makes star triangulations: make_star=True")
        return Triangulation(self, g.star_cells(hs), hs)

    def all_triangulations(self, points=None, only_fine=True, only_regular=True, only_star=None,
                           star_origin=None, include_points_interior_to_facets=None, backend=None,
                           as_list=False, raw_output=False):
        if not TOPCOM:
            raise FileNotFoundError("[Errno 2] No such file or directory: 'topcom-points2finetriangs'")
        if not (only_fine and only_regular and only_star):
            raise NotImplementedError("the stand-in lists fine regular star triangulations")
        found = [Triangulation(self, list(cells), None) for cells in self._g.frsts()]
        return found if as_list else iter(found)


class Triangulation:
    def __init__(self, poly, cells, heights):
        self._p, self._cells, self._heights = poly, [tuple(c) for c in cells], heights

    def polytope(self):
        return self._p

    poly = polytope

    @property
    def labels(self):
        return self._p.labels_not_facet

    def points(self, which=None, optimal=False, as_poly_indices=False, as_triang_indices=False,
               check_labels=True):
        return np.array(self._p._g.points)

    def is_fine(self):
        return self._p._g.is_fine(self._cells)

    def is_star(self, star_origin=None):
        return True

    def is_regular(self, backend=None):
        return True

    def simplices(self, on_faces_dim=None, on_faces_codim=None, split_by_face=False,
                  as_np_array=True, as_indices=_UNSET):
        if as_indices is not _UNSET and not SIMPLICES_AS_INDICES:
            raise TypeError("simplices() got an unexpected keyword argument 'as_indices'")
        if on_faces_codim is not None or split_by_face:
            raise NotImplementedError("the stand-in knows on_faces_dim=2 only")
        if on_faces_dim is None:
            S = self._cells
        elif on_faces_dim == 2:
            S = self._p._g.triangles(self._cells)
        else:
            raise NotImplementedError("the stand-in knows on_faces_dim=2 only")
        if as_indices is not True:
            S = [[self._p._label(j) for j in s] for s in S]
        return np.array(S, dtype=np.uint8) if as_np_array else {frozenset(s) for s in S}

    def heights(self, integral=False, backend=None):
        """Heights that give this triangulation once the origin's is lowered."""
        g = self._p._g
        if WRONG_HEIGHTS:
            return np.zeros(len(g.points))
        if self._heights is None:
            rng = random.Random(2)
            for _ in range(20000):
                hs = [0] + [int(1000 * rng.random()) for _ in g.points[1:]]
                try:
                    if g.star_cells(hs) == sorted(self._cells):
                        self._heights = hs
                        break
                except ValueError:
                    continue
            else:
                raise RuntimeError("no heights found for this triangulation")
        low = min(self._heights)
        return np.array([float(x - low) for x in self._heights])

    def get_cy(self, nef_partition=None):
        return CalabiYau(self)

    cy = compute_cy = get_cy


class Cone:
    def __init__(self, rays):
        self._rays = [list(r) for r in rays]

    def rays(self):
        return np.array(self._rays)

    extremal_rays = rays


class CalabiYau:
    """The anticanonical hypersurface of the toric variety of a fine star triangulation."""

    def __init__(self, t):
        self._t = t
        g = self._g = t._p._g
        if not t.is_fine():
            raise ValueError("the stand-in wants a fine triangulation")
        self._cones = {frozenset(c[1:]) for c in t._cells}
        self._faces = {frozenset(s) for c in self._cones for k in (1, 2, 3, 4)
                       for s in itertools.combinations(sorted(c), k)}
        self._memo = {}
        n = len(g.points)
        A = [[1] * n] + [[p[i] for p in g.points] for i in range(4)]     # the (1, point) as columns
        minors = {C: abs(_det([[row[c] for c in C] for row in A]))
                  for C in itertools.combinations(range(n), 5) if 0 in C}
        index = 0
        for d in minors.values():
            index = gcd(index, int(d))
        h = n - 5
        for S in reversed(list(itertools.combinations(range(1, n), h))):
            C = tuple(c for c in range(n) if c not in S)
            if minors[C] == index:              # the other five columns span the points' lattice
                break
        else:
            raise ValueError("no divisor basis")
        AC = [[row[c] for c in C] for row in A]
        self._basis, self._Q = list(S), []
        for s in S:
            x = _solve(AC, [row[s] for row in A])
            row = [0] * n
            row[s] = 1
            for c, v in zip(C, x):
                if v.denominator != 1:
                    raise ValueError("no integral basis of the relations")
                row[c] = -int(v)
            self._Q.append(row)

    def polytope(self):
        return self._t._p

    def triangulation(self):
        return self._t

    def h11(self):
        return self._t._p.h11()

    def h12(self):
        return self._t._p.h12()

    h21 = h12

    def chi(self):
        return 2 * (self.h11() - self.h12())

    def glsm_charge_matrix(self, include_origin=True):
        return np.array(self._Q if include_origin else [r[1:] for r in self._Q])

    def divisor_basis(self, include_origin=True, as_matrix=False):
        return np.array(self._basis if include_origin else [b - 1 for b in self._basis])

    def _quadruple(self, key):
        """D_a D_b D_c D_d on the toric variety, for a sorted tuple of four divisors (positions
        of their points).  Distinct: 1/|det| on a cone, else 0.  A repeated one is replaced by
        its linear equivalent on the other rays, by a relation that vanishes on the rest."""
        if key in self._memo:
            return self._memo[key]
        P, S = self._g.points, sorted(set(key))
        if frozenset(S) not in self._faces:
            value = Fraction(0)
        elif len(S) == 4:
            value = 1 / abs(_det([P[j] for j in S]))
        else:
            a = next(j for j in S if key.count(j) > 1)
            rest = list(key)
            rest.remove(a)
            rows, rhs = [list(P[j]) for j in S], [int(j == a) for j in S]
            for e in range(4):                              # complete to a square system
                if len(rows) < 4 and _rank(rows + [[int(i == e) for i in range(4)]]) > len(rows):
                    rows.append([int(i == e) for i in range(4)])
                    rhs.append(0)
            m = _solve(rows, rhs)                           # <m, v_a> = 1, <m, v_s> = 0 on S - {a}
            value = -sum(_dot(m, P[i]) * self._quadruple(tuple(sorted(rest + [i])))
                         for i in range(1, len(P)) if i not in S and _dot(m, P[i]) != 0)
        self._memo[key] = value
        return value

    def _kappa(self, a, b, c):
        """D_a D_b D_c on the hypersurface, whose class is the sum of the toric divisors."""
        return sum(self._quadruple(tuple(sorted((a, b, c, i)))) for i in range(1, len(self._g.points)))

    def intersection_numbers(self, in_basis=False, format="dok", **options):
        if format != "dok":
            raise NotImplementedError("the stand-in gives a dictionary")
        div = self._basis if in_basis else list(range(1, len(self._g.points)))
        out = {}
        for i, j, k in itertools.combinations_with_replacement(range(len(div)), 3):
            v = self._kappa(div[i], div[j], div[k])
            if v:
                key = (i, j, k) if in_basis else (div[i], div[j], div[k])
                out[key] = int(v) if v.denominator == 1 else float(v)
        return out

    def second_chern_class(self, in_basis=False, include_origin=True):
        m = len(self._g.points)
        c2 = [sum(self._kappa(i, j, k) for i in range(1, m) for j in range(i + 1, m)) for k in range(1, m)]
        if in_basis:
            return np.array([float(c2[b - 1]) for b in self._basis])
        return np.array([float(x) for x in ([-sum(c2)] + c2 if include_origin else c2)])

    def _mori_rays(self, cells):
        """The relations of the walls of a triangulation, as vectors on the points: for two
        cells that share three rays, the relation among their five rays that is positive on the
        two rays not shared."""
        P, n, rays = self._g.points, len(self._g.points), set()
        cones = [frozenset(c[1:]) for c in cells]
        for s, t in itertools.combinations(cones, 2):
            if len(s & t) != 3:
                continue
            (p,), (q,), w = tuple(s - t), tuple(t - s), sorted(s & t)
            x = _solve([[P[j][i] for j in w + [p]] for i in range(4)], [-c for c in P[q]])
            r = [Fraction(0)] * n
            r[q] = Fraction(1)
            for j, v in zip(w + [p], x):
                r[j] = v
            if r[p] <= 0:
                raise ValueError("two cells on one side of a wall")
            r[0] = -sum(r[1:])
            rays.add(_primitive(r))
        return rays

    def toric_mori_cone(self, in_basis=False, include_origin=True):
        return self._cone([self._mori_rays(self._t._cells)], in_basis, not include_origin)

    def mori_cone_cap(self, in_basis=False, exclude_origin=False, format=None, verbosity=0):
        """The intersection of the Mori cones of the triangulations with these triangles on the
        2-faces (those among the ones the grid of heights finds)."""
        if not MORI_CONE_CAP:
            raise AttributeError("'CalabiYau' object has no attribute 'mori_cone_cap'")
        g = self._g
        mine = g.triangles(self._t._cells)
        same = [cells for cells in g.frsts() if g.triangles(list(cells)) == mine]
        return self._cone([self._mori_rays(cells) for cells in same] or [self._mori_rays(self._t._cells)],
                          in_basis, exclude_origin)

    def _cone(self, cones, in_basis, exclude_origin):
        """The intersection of cones of relations, each given by rays.  In coordinates: the
        charge matrix is the identity on the basis columns, so a relation's entries there are
        its coordinates in the matrix's rows."""
        walls = set()
        for rays in cones:
            walls |= _walls([tuple(r[b] for b in self._basis) for r in rays])
        coords = _rays(walls)
        if in_basis:
            return Cone([list(c) for c in coords])
        full = [[sum(c[a] * self._Q[a][j] for a in range(len(c))) for j in range(len(self._Q[0]))]
                for c in coords]
        return Cone([r[1:] if exclude_origin else r for r in full])
