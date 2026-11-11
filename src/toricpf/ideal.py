"""
toricpf.ideal -- Picard-Fuchs operators and PF ideals of toric hypersurface CY3s about MUM.

Version 3 (October 2026).  New in this version, relative to the one in the note:
  * mum_bases / mum_setup find a MUM chart for every Kahler cone: rays, pairwise sums,
    the lattice points of the fundamental parallelepipeds (needed when the Mori cone is
    simplicial but not unimodular, e.g. X_30 in P(1,2,2,10,15)), and as a last resort a
    stellar-subdivision descent (unimodular_subcone) that always terminates.
  * PFOperator.change_chart / PFIdeal.change_chart: the monomial change of coordinates
    between two charge matrices, with strip_content for the monomial content it creates.
  * PFIdeal.saturate: the z-adic completion (W G : z_b^infty) that produces the initial
    forms a MUM chart needs after a change of chart.
  * PFIdeal.holonomic_rank_bound / rank_certificate: a proof (not a probabilistic
    check) that the ideal generated has holonomic rank <= 2 h11 + 2, hence equals the
    Picard-Fuchs ideal over C(z) when every generator annihilates the period.
  * PFIdeal.cz_minimal (reduction over C(z)), compare_cz,
    check_indicial (against the intersection ring of X), report().
  * support-cone enumeration (lattice points of the support cone layer by layer, by
    Fourier-Motzkin bounds) so that thin supports -- the rule in MUM charts of
    non-unimodular models -- cost rows only where the period is nonzero.
  * discriminant_meets_origin: the tropical (Horn-Kapranov / Dickenstein-Feichtner-
    Sturmfels) test that the principal A-discriminant stays away from z = 0.

Data model
----------
PFOperator
    An element of the polynomial Weyl algebra C[z]<theta>, theta_i = z_i d/dz_i, stored
    normal-ordered (every z to the LEFT of every theta):

        L = sum_{a,b} c[a,b] z^a theta^b = sum_a z^a P_a(theta).

    A monomial is the pair (a, b) = (z-exponent, theta-exponent): z first, theta second,
    everywhere in this module.  Coefficients are flint.fmpz.

TermOrder
    Block order: the theta-part decides first (theta_i > z_j always), the z-part breaks
    ties.  Each block is lex / grlex / grevlex with a variable priority (default
    theta_0 > theta_1 > ...).  Because theta_i z^a = z^a (theta_i + a_i) only produces
    terms whose theta-exponent divides the top one, LM(z^c theta^d L) = z^c theta^d LM(L).

Ansatz
    The finite monomial set V = {z^a theta^b : b within `order`, a within `zdeg`}, each
    bound either an int (total degree), a tuple (per-variable box) or an explicit set of
    z-exponents (e.g. the Markov monomials).

PFIdeal
    Owns the fundamental-period object, the generators found so far, the gauge tables
    and the kernels.  The sweep is order by order and, within an order, degree by
    degree: search(k, D) / build().

Gauging (per order k, cached in a _GaugeTable and never rebuilt)
    The unknowns at box V(k, D) are the monomials of V minus the leading monomials of
    span{z^c theta^d g : g a generator, product inside V}.  The table is the echelon
    form of those products, grown by the new (c, d) when D increases and by the new
    generators when they appear; its pivots are the "gauge nodes".  A product whose
    nominal leading monomial z^c theta^d LM(g) is already a node reduces to a row with
    a smaller leading monomial -- that row is the S-polynomial of the two and becomes a
    node of kind 'S' (gauge_nodes() lists them with their parents).

Null space (search -> _kernel)
    Columns = unknowns, rows = coefficients of z^N in L w0, added in layers |N| = M and
    only at N = m + a with m in the support of c(n).  method='modular' (default): the
    rank bookkeeping per layer runs mod 2^61 - 1 (flint.nmod_mat); the exact kernel is
    computed once over Z (flint.fmpz_mat) on a maximal set of independent rows and
    checked against all rows.  method='exact': exact kernel of the first block, refined
    layer by layer.

Action on the fundamental period  w0 = sum_n c(n) z^n :

    [z^N] (z^a theta^b w0) = (N - a)^b c(N - a).

How many rows
-------------
A search never stops before M = max|a| + unisolvent_depth(order) + margin, where
unisolvent_depth(k) is the first depth at which no nonzero degree-k polynomial vanishes
on the support of c(n) up to that depth, and the last `margin` layers must add no
condition.  This rules out every spurious operator of the form z^a P(theta) and is a
heuristic beyond that; certify() is the proof.

Where the large-complex-structure (MUM) assumption enters
----------------------------------------------------------
Three conditions on a charge matrix Q (rows = a Z-basis of the relation lattice, dual
basis J_a of divisor classes):
 (a) the orthant contains the support cone S = Eff^v  <=>  every J_a effective.  Then
     the orthant sum is the fundamental period.  PFIdeal refuses a chart that fails it
     (support_in_orthant; before 1.0.0rc1 it tested only that S meets the orthant in
     dimension h, support_dimension, which a chart can pass with S outside the orthant);
     an LLL-reduced basis typically fails here.
 (b) the orthant contains the Mori cone  <=>  every J_a nef.  Then z = 0 is a point of
     maximal unipotent monodromy, the principal A-determinant is a unit times a monomial
     near 0, and the z^0 parts of the polynomial annihilators form the indicial ideal
     ker(C[theta] -> H^{2*}(X)) with Hilbert function (1, h, h, 1, 0).  check_mum_basis
     tests (b); mum_bases / mum_setup construct such charts (for a non-simplicial or
     non-unimodular Mori cone there is no canonical one).
 (c) the rows (or the Mori rays) are a Markov basis of the toric ideal: this is what
     makes 'degree 1 in the Markov monomials' a sufficient ansatz for the GKZ part.
Everything over C(z) -- the dimensions of the order-filtered pieces, the holonomic
rank, the C(z)-minimal generating set -- is chart-independent (monomial changes of
coordinates act linearly on the theta's); only the polynomial ideal and its initial
forms depend on the chart.  The workflow for a thin-support MUM chart is therefore:
compute in a chart satisfying (a) with a dense support, certify the rank, change_chart
to the MUM chart, saturate, and read the Hilbert function there.

Period interface
----------------
PFIdeal touches the period object only through `_PeriodView` (below), which accepts a
period object (h11 + coeff(n) [+ extend(degree)]), a callable
n -> c(n), or an array indexed by exponent tuples; see its docstring.  GLSMPeriod at
the end of the file builds the HKTY period from a charge matrix.
"""

from __future__ import annotations

import itertools
import math
import numbers
import time
import warnings
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

from math import comb, lcm
from typing import Callable, Mapping, Sequence

from flint import fmpz, fmpz_mat, nmod_mat

from . import linalg as _la

try:
    from ._version import __version__      # written by hatch-vcs when the package is installed
except ImportError:                       # pragma: no cover - a source tree never installed
    __version__ = "0+unknown"

factorial = fmpz.fac_ui      # n! as an fmpz (n a small non-negative int)

__all__ = [
    "TermOrder",
    "Ansatz",
    "PFOperator",
    "PFIdeal",
    "CzBasis",
    "SearchStep",
    "GLSMPeriod",
    "Certificate",
    "RegionCheck",
    "certify_annihilation",
    "support_dimension",
    "support_in_orthant",
    "star_condition",
    "kappa_is_concise",
    "require_favorable",
    "support_points",
    "forced_factors",
    "support_core",
    "mum_bases",
    "mum_setup",
    "setup_monomials",
    "unimodular_subcone",
    "parallelepiped_points",
    "check_mum_basis",
    "discriminant_meets_origin",
    "graver_monomials",
    "graver_monomials_4ti2",
    "graver_elements_scan",
    "graver_elements_4ti2",
    "graver_monomials_radius",
    "GRAVER_SOURCES",
    "markov_monomials",
    "markov_basis_4ti2",
    "four_ti_2_available",
    "four_ti_2_info",
    "lattice_basis_is_markov",
    "mixed_square_submatrix",
    "chart_change_matrix",
    "support_chart",
    "dense_chart",
    "support_density",
    "kappa_in_chart",
    "kappa_change_chart",
    "indicial_from_kappa",
    "from_cytools",
    "box_operator",
    "gkz_operators",
    "exponents_of_degree",
    "exponents_upto",
    "box_monomials",
    "GradedSet",
    "graded_monomials",
    "ansatz_size",
]

_ZERO = fmpz(0)
_ONE = fmpz(1)
_P61 = (1 << 61) - 1


# --------------------------------------------------------------------------------------
# exponent helpers
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def exponents_of_degree(h: int, d: int) -> tuple:
    """All e in Z_{>=0}^h with |e| = d."""
    if d < 0:
        return ()
    if h == 0:
        return ((),) if d == 0 else ()
    out = []
    for bars in itertools.combinations(range(d + h - 1), h - 1):
        e, prev = [], -1
        for b in bars:
            e.append(b - prev - 1)
            prev = b
        e.append(d + h - 2 - prev)
        out.append(tuple(e))
    return tuple(out)


def exponents_upto(h: int, d: int) -> list:
    """All e in Z_{>=0}^h with |e| <= d, by increasing total degree."""
    return [e for k in range(d + 1) for e in exponents_of_degree(h, k)]


def box_monomials(h: int, degree: int, extra=()) -> frozenset:
    """{a : |a| <= degree} as an explicit set, united with `extra` (e.g. the Markov or
    Graver monomials).  Passing an explicit set rather than the integer `degree` to
    search() costs nothing and makes the two kinds of ansatz combinable: the gauge
    table at one order requires its successive z-bounds to be nested AND of one kind
    (int / box tuple / explicit set), so a box sweep that should also reach the
    high-degree Markov monomials must be run as a growing family of explicit sets

        for D in range(Dmax + 1):
            I.search(k, box_monomials(h, D, setup["markov_monomials"]))

    which is nested in D and therefore reuses the gauge table across steps."""
    out = set(exponents_upto(h, degree))
    for e in extra:
        e = tuple(int(x) for x in e)
        if len(e) != h or min(e) < 0:
            raise ValueError(f"extra monomial {e} is not a length-{h} exponent tuple >= 0")
        out.add(e)
    return frozenset(out)


class GradedSet(frozenset):
    """An explicit set of z-exponents for an Ansatz in which the monomials of `low` carry only
    theta-terms of order below the ansatz's order (r3.10m.1, draft; DESIGN_r3.10m.md (b)).

    The set itself is top | low; `top` keeps every theta-monomial up to the order.  With
    order 2 a monomial of `low` gets theta^1 and theta^0 terms only, h + 1 unknowns instead of
    C(h + 2, 2): an order-2 search whose symbol lies on `top` (say the toric part and the
    gate's minimal S) and whose lower-order part may use a much wider set.  Any operator such a
    search returns is an annihilator found and certified as by any search; it only does not
    look for operators with theta^2-terms on `low`.

    Equality and hashing include `low` (a GradedSet with low = {} equals the frozenset of its
    monomials); set operations return plain frozensets."""

    def __new__(cls, top=(), low=()):
        top = frozenset(tuple(int(x) for x in e) for e in top)
        low = frozenset(tuple(int(x) for x in e) for e in low) - top
        self = super().__new__(cls, top | low)
        self.low = low
        return self

    @property
    def top(self) -> frozenset:
        return frozenset(self) - self.low

    def __eq__(self, other):
        if isinstance(other, GradedSet):
            return frozenset.__eq__(self, other) and self.low == other.low
        if isinstance(other, frozenset):
            return not self.low and frozenset.__eq__(self, other)
        return NotImplemented

    def __ne__(self, other):
        r = self.__eq__(other)
        return r if r is NotImplemented else not r

    def __hash__(self):
        return hash((frozenset(self), self.low)) if self.low else frozenset.__hash__(self)

    def __reduce__(self):
        return (GradedSet, (self.top, self.low))

    def __repr__(self):
        return f"GradedSet({len(self) - len(self.low)} monomials, {len(self.low)} low)"


def graded_monomials(top, low=()) -> GradedSet:
    """GradedSet(top, low): the z-set of a mixed-order ansatz (full theta-order on `top`, one
    less on the monomials of `low` not in `top`)."""
    return GradedSet(top, low)


def ansatz_size(h: int, order: int, zdeg) -> int:
    """The number of unknowns of an order-`order` ansatz on the explicit z-set `zdeg` (a
    GradedSet counts its low monomials with order - 1)."""
    from math import comb
    n = comb(order + h, h)
    low = getattr(zdeg, "low", None)
    if not low:
        return len(zdeg) * n
    return (len(zdeg) - len(low)) * n + len(low) * comb(order - 1 + h, h)


def _exponents(h, bound) -> list:
    if isinstance(bound, int):
        return exponents_upto(h, bound)
    if isinstance(bound, frozenset):                 # explicit set of z-exponents
        return sorted(bound, key=lambda e: (sum(e), e))
    box = itertools.product(*(range(B + 1) for B in bound))
    return sorted(box, key=lambda e: (sum(e), e))


def _within(e, bound) -> bool:
    if isinstance(bound, int):
        return sum(e) <= bound
    if isinstance(bound, frozenset):
        return tuple(e) in bound
    return all(x <= B for x, B in zip(e, bound))


def _add(e, f):
    return tuple(x + y for x, y in zip(e, f))


def _sub(e, f):
    return tuple(x - y for x, y in zip(e, f))


def _fz(c) -> fmpz:
    """Coefficient -> fmpz: int, fmpz, numpy / sympy integers, integer strings, and floats or
    rationals of integral value.  Anything else raises -- r3.11.76: int() had truncated a
    non-integral Fraction (7/2 -> 3) silently, where a float raised."""
    if isinstance(c, fmpz):
        return c
    if type(c) is int:
        return fmpz(c)
    i = int(c)
    if not isinstance(c, str) and i != c:
        raise ValueError(f"non-integer coefficient {c!r}")
    return fmpz(i)


def _content(values) -> fmpz:
    """gcd of the values (0 if all vanish)."""
    g = fmpz(0)
    for v in values:
        g = g.gcd(v)
        if g == 1:
            break
    return g


def _as_bound(x, h, name):
    """int (total degree), length-h tuple (box) or a set/list of exponent tuples
    (explicit monomial set, e.g. the Markov monomials)."""
    if isinstance(x, numbers.Integral) and not isinstance(x, bool):
        if x < 0:
            raise ValueError(f"{name} must be >= 0")
        return int(x)
    if isinstance(x, GradedSet):
        if any(len(e) != h or min(e) < 0 for e in x):
            raise ValueError(f"{name}: every exponent must be a length-{h} tuple of ints >= 0")
        return x
    if isinstance(x, (set, frozenset, list)) and x and not isinstance(next(iter(x)), numbers.Integral):
        S = frozenset(tuple(int(v) for v in e) for e in x)
        if any(len(e) != h or min(e) < 0 for e in S):
            raise ValueError(f"{name}: every exponent must be a length-{h} tuple of ints >= 0")
        return S
    t = tuple(int(v) for v in x)
    if len(t) != h or min(t) < 0:
        raise ValueError(f"{name} must be an int, a length-{h} tuple of ints >= 0, or a "
                         f"set of exponent tuples")
    return t


# --------------------------------------------------------------------------------------
# small exact linear algebra over Q (lists of Fractions), used by the geometry helpers:
# FLINT's, through toricpf.linalg (the hand-written eliminations these replaced gave the same
# results: tests/test_linalg.py keeps them as the reference)
# --------------------------------------------------------------------------------------

def _det_frac(M) -> Fraction:
    return _la.det_q(M)


def _inv_frac(M) -> list:
    return _la.inv_q(M)


def _rank_frac(rows) -> int:
    return _la.rank_q(rows)


def _nullspace_frac(rows, n) -> list:
    """Rational basis of {v : row . v = 0 for all rows} (lists of Fractions; the canonical
    basis of the reduced row echelon form)."""
    return _la.kernel_q(rows, n)


def _clear_denominators(v) -> list:
    return _la.primitive(v)


# --------------------------------------------------------------------------------------
# term order and ansatz
# --------------------------------------------------------------------------------------

class TermOrder:
    """Monomial order on z^a theta^b: compare theta-parts first, then z-parts.

    Parameters
    ----------
    h : number of variables
    theta, z : 'lex', 'grlex' or 'grevlex' for each block (default grevlex for both)
    priority : permutation of range(h); priority[0] is the biggest variable in both
        blocks (default 0 > 1 > ... > h-1, i.e. theta_i > theta_j and z_i > z_j for i < j)
    """

    BLOCKS = ("lex", "grlex", "grevlex")

    def __init__(self, h: int, theta: str = "grevlex", z: str = "grevlex",
                 priority: Sequence[int] | None = None):
        if theta not in self.BLOCKS or z not in self.BLOCKS:
            raise ValueError(f"block orders must be one of {self.BLOCKS}")
        self.h = int(h)
        self.theta, self.z = theta, z
        self.priority = tuple(range(self.h)) if priority is None else tuple(int(i) for i in priority)
        if sorted(self.priority) != list(range(self.h)):
            raise ValueError("priority must be a permutation of range(h)")
        self._kc, self._nc = {}, {}

    # The sparse reductions (the gauge tables, _accept, leading monomials) compare the same
    # monomials over and over: before r3.8c, max(t, key=key) inside the reduction loops
    # rebuilt every key at every step -- 1.2 million key computations, more Python time than
    # all the identity rows, on the h11 = 4 class e832337e750d.  So the keys are cached, and the
    # cache is cleared when it reaches _CACHE_MAX entries: with the negated keys about 620 bytes
    # a monomial, so at most about 40 MB, while a solve keys hundreds to tens of thousands.
    _CACHE_MAX = 1 << 16

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_kc"], state["_nc"] = {}, {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("_kc", {})
        self.__dict__.setdefault("_nc", {})

    def _block(self, e, kind):
        p = self.priority
        if kind == "lex":
            return tuple(e[i] for i in p)
        if kind == "grlex":
            return (sum(e),) + tuple(e[i] for i in p)
        return (sum(e),) + tuple(-e[i] for i in reversed(p))  # grevlex

    def key(self, mono):
        """Sort key: bigger key = bigger monomial (cached)."""
        try:
            k = self._kc.get(mono)
        except TypeError:                     # an unhashable monomial (lists): not cached
            a, b = mono
            return (self._block(b, self.theta), self._block(a, self.z))
        if k is None:
            if len(self._kc) >= self._CACHE_MAX:
                self._kc.clear()
            a, b = mono
            k = self._kc[mono] = (self._block(b, self.theta), self._block(a, self.z))
        return k

    def neg_key(self, mono):
        """key(mono) with every entry negated: the reverse order, for heapq (a min-heap)
        to pop the biggest monomial first (cached)."""
        k = self._nc.get(mono)
        if k is None:
            if len(self._nc) >= self._CACHE_MAX:
                self._nc.clear()
            kb, ka = self.key(mono)
            k = self._nc[mono] = (tuple(-x for x in kb), tuple(-x for x in ka))
        return k

    def theta_key(self, b):
        return self._block(b, self.theta)

    def z_key(self, a):
        return self._block(a, self.z)

    def sorted(self, monos, descending=False):
        return sorted(monos, key=self.key, reverse=descending)

    def leading(self, monos):
        return max(monos, key=self.key)

    def _sig(self):
        return (self.h, self.theta, self.z, self.priority)

    def __eq__(self, other):
        return isinstance(other, TermOrder) and self._sig() == other._sig()

    def __hash__(self):
        return hash(self._sig())

    def __repr__(self):
        return (f"TermOrder(h={self.h}, theta={self.theta!r}, z={self.z!r}, "
                f"priority={self.priority})")


class Ansatz:
    """Monomials z^a theta^b with b within `order` and a within `zdeg`.

    Each bound is an int (total degree <= bound) or a tuple (componentwise <= bound);
    `zdeg` may also be an explicit set of z-exponent tuples, e.g. {0} and the
    coefficient vectors of the Mori-cone rays (see PFIdeal.mori_monomials).
    """

    def __init__(self, h: int, order, zdeg):
        self.h = int(h)
        self.order = _as_bound(order, self.h, "order")
        self.zdeg = _as_bound(zdeg, self.h, "zdeg")
        if getattr(self.zdeg, "low", None) and not (isinstance(self.order, int) and self.order >= 1):
            raise ValueError("a GradedSet z-bound needs an integer order >= 1")

    @property
    def low(self) -> frozenset:
        """The z-exponents with theta-terms of order below self.order only (GradedSet)."""
        return getattr(self.zdeg, "low", None) or frozenset()

    def theta_exponents(self) -> list:
        return _exponents(self.h, self.order)

    def z_exponents(self) -> list:
        return _exponents(self.h, self.zdeg)

    def monomials(self) -> list:
        thetas = self.theta_exponents()
        low = self.low
        if not low:
            return [(a, b) for a in self.z_exponents() for b in thetas]
        lo = self.order - 1
        return [(a, b) for a in self.z_exponents() for b in thetas if a not in low or sum(b) <= lo]

    def __contains__(self, mono) -> bool:
        a, b = mono
        if not (_within(a, self.zdeg) and _within(b, self.order)):
            return False
        low = self.low
        return not low or tuple(a) not in low or sum(b) <= self.order - 1

    def __len__(self):
        low = self.low
        n = len(self.theta_exponents())
        if not low:
            return len(self.z_exponents()) * n
        return (len(self.zdeg) - len(low)) * n + len(low) * len(exponents_upto(self.h, self.order - 1))

    def __repr__(self):
        return f"Ansatz(h={self.h}, order={self.order}, zdeg={self.zdeg})"


# --------------------------------------------------------------------------------------
# operators
# --------------------------------------------------------------------------------------

class PFOperator:
    """L = sum c[a,b] z^a theta^b in C[z]<theta>, normal-ordered, fmpz coefficients.

    Build from a mapping {(z_exp, theta_exp): coeff}; see also `monomial`, `theta`, `z`,
    `from_string`.  Products are compositions: (A * B) w = A(B w).
    """

    __slots__ = ("h", "_t", "term_order", "_shape", "_zord")

    def __init__(self, terms: Mapping = (), h: int | None = None,
                 term_order: TermOrder | None = None):
        t = {}
        for (a, b), c in dict(terms).items():
            key = (tuple(int(x) for x in a), tuple(int(x) for x in b))
            c = _fz(c)
            t[key] = t[key] + c if key in t else c
        t = {k: v for k, v in t.items() if v != 0}
        if h is None:
            if term_order is not None:
                h = term_order.h
            elif t:
                h = len(next(iter(t))[0])
            else:
                raise ValueError("the zero operator needs h")
        h = int(h)
        for a, b in t:
            if len(a) != h or len(b) != h or min(a + b, default=0) < 0:
                raise ValueError(f"bad monomial {(a, b)} for h={h}")
        self.h = h
        self._t = t
        self.term_order = term_order if term_order is not None else TermOrder(h)
        if self.term_order.h != h:
            raise ValueError("term order has the wrong number of variables")

    def _new(self, t) -> "PFOperator":
        op = PFOperator.__new__(PFOperator)
        op.h = self.h
        op._t = {k: v for k, v in t.items() if v != 0}
        op.term_order = self.term_order
        return op

    # ---------------------------------------------------------------- constructors
    @classmethod
    def zero(cls, h, term_order=None):
        return cls({}, h=h, term_order=term_order)

    @classmethod
    def monomial(cls, a, b, coeff=1, term_order=None):
        return cls({(tuple(a), tuple(b)): coeff}, h=len(a), term_order=term_order)

    @classmethod
    def theta(cls, i, h, term_order=None):
        e = tuple(int(j == i) for j in range(h))
        return cls.monomial((0,) * h, e, term_order=term_order)

    @classmethod
    def z(cls, i, h, term_order=None):
        e = tuple(int(j == i) for j in range(h))
        return cls.monomial(e, (0,) * h, term_order=term_order)

    @property
    def terms(self) -> dict:
        return dict(self._t)

    @property
    def support(self) -> list:
        return list(self._t)

    def __len__(self):
        return len(self._t)

    def __bool__(self):
        return bool(self._t)

    def is_zero(self) -> bool:
        return not self._t

    def _shape_(self) -> tuple:
        """(order, the set of z-exponents), computed once: operators are not changed in
        place (every operation returns a new one), and the gauge tables ask for these for
        every product z^c theta^d g they consider (r3.8c)."""
        try:
            return self._shape
        except AttributeError:
            sh = self._shape = (max((sum(b) for _, b in self._t), default=-1),
                                frozenset(a for a, _ in self._t))
            return sh

    def _zorders_(self) -> dict:
        """{z-exponent: the largest theta-order of its terms}, computed once (for a
        GradedSet's low monomials in PFIdeal._product_fits, r3.10m.1)."""
        try:
            return self._zord
        except AttributeError:
            z = {}
            for a, b in self._t:
                s = sum(b)
                if s > z.get(a, -1):
                    z[a] = s
            self._zord = z
            return z

    @property
    def order(self) -> int:
        """Total theta-order (-1 for the zero operator)."""
        return self._shape_()[0]

    @property
    def z_degree(self) -> int:
        """Total z-degree (-1 for the zero operator)."""
        return max((sum(a) for a, _ in self._t), default=-1)

    @property
    def multi_order(self) -> tuple:
        return tuple(max((b[i] for _, b in self._t), default=0) for i in range(self.h))

    @property
    def z_multidegree(self) -> tuple:
        return tuple(max((a[i] for a, _ in self._t), default=0) for i in range(self.h))

    @property
    def monomial_content(self) -> tuple:
        """The exponent m of the largest monomial z^m dividing every term (0 for the
        zero operator)."""
        if not self._t:
            return (0,) * self.h
        return tuple(min(a[i] for a, _ in self._t) for i in range(self.h))

    def coefficient(self, a, b) -> fmpz:
        return self._t.get((tuple(a), tuple(b)), _ZERO)

    @property
    def leading_monomial(self):
        return self.term_order.leading(self._t) if self._t else None

    def by_z(self) -> dict:
        """{a: {b: c}} -- L = sum_a z^a P_a(theta), a by increasing z-degree (z0 first)."""
        out = {}
        for (a, b), c in self._t.items():
            out.setdefault(a, {})[b] = c
        return {a: out[a] for a in sorted(out, key=lambda a: (sum(a), tuple(-x for x in a)))}

    def theta_part(self, a) -> dict:
        """P_a(theta) as {b: c}."""
        a = tuple(a)
        return {b: c for (a2, b), c in self._t.items() if a2 == a}

    def indicial(self) -> dict:
        """P_0(theta) = L restricted to z = 0, as {b: c}."""
        return self.theta_part((0,) * self.h)

    def symbol(self) -> dict:
        """Principal symbol: the terms of top theta-order, {(a, b): c}."""
        k = self.order
        return {m: c for m, c in self._t.items() if sum(m[1]) == k}

    # ---------------------------------------------------------------- algebra
    def _same_ring(self, other):
        if other.h != self.h:
            raise ValueError("operators in different numbers of variables")

    def __add__(self, other):
        if not isinstance(other, PFOperator):
            return NotImplemented
        self._same_ring(other)
        t = dict(self._t)
        for k, v in other._t.items():
            t[k] = t[k] + v if k in t else v
        return self._new(t)

    def __neg__(self):
        return self._new({k: -v for k, v in self._t.items()})

    def __sub__(self, other):
        if not isinstance(other, PFOperator):
            return NotImplemented
        return self + (-other)

    def __mul__(self, other):
        if isinstance(other, PFOperator):
            return self.compose(other)
        if isinstance(other, (numbers.Integral, fmpz)):
            c = _fz(other)
            return self._new({k: v * c for k, v in self._t.items()})
        return NotImplemented

    def __rmul__(self, other):
        if isinstance(other, (numbers.Integral, fmpz)):
            return self.__mul__(other)
        return NotImplemented

    def theta_mul(self, i: int) -> "PFOperator":
        """theta_i * L, using theta_i z^a = z^a (theta_i + a_i)."""
        t = {}
        for (a, b), c in self._t.items():
            k = (a, b[:i] + (b[i] + 1,) + b[i + 1:])
            t[k] = t[k] + c if k in t else c
            if a[i]:
                k, w = (a, b), c * a[i]
                t[k] = t[k] + w if k in t else w
        return self._new(t)

    def theta_power_mul(self, d) -> "PFOperator":
        """theta^d * L."""
        op = self
        for i, di in enumerate(d):
            for _ in range(di):
                op = op.theta_mul(i)
        return op

    def z_mul(self, c) -> "PFOperator":
        """z^c * L (just a shift in normal order)."""
        c = tuple(c)
        return self._new({(_add(a, c), b): v for (a, b), v in self._t.items()})

    def compose(self, other: "PFOperator") -> "PFOperator":
        """self * other in C[z]<theta>."""
        self._same_ring(other)
        cache = {(0,) * self.h: other}

        def th(b):  # theta^b * other, built from theta^(b - e_i) * other
            r = cache.get(b)
            if r is None:
                i = next(j for j, x in enumerate(b) if x)
                r = th(b[:i] + (b[i] - 1,) + b[i + 1:]).theta_mul(i)
                cache[b] = r
            return r

        t = {}
        for (a, b), c in self._t.items():
            for (a2, b2), c2 in th(b)._t.items():
                k = (_add(a, a2), b2)
                w = c * c2
                t[k] = t[k] + w if k in t else w
        return self._new(t)

    def with_order(self, term_order: TermOrder) -> "PFOperator":
        op = self._new(self._t)
        op.term_order = term_order
        return op

    def normalized(self) -> "PFOperator":
        """Content 1; sign fixed so that the lowest z-part (the indicial part P_0 when
        it is nonzero) has a positive coefficient on its leading theta-monomial."""
        if not self._t:
            return self
        g = _content(self._t.values())
        tord = self.term_order
        a_low = min((a for a, _ in self._t), key=tord.z_key)
        b_top = max((b for a, b in self._t if a == a_low), key=tord.theta_key)
        s = -1 if self._t[(a_low, b_top)] < 0 else 1
        return self._new({k: (v // g) * s for k, v in self._t.items()})

    def strip_content(self) -> "PFOperator":
        """L / z^m for the monomial content z^m (z^m is injective on power series, so
        L w0 = 0 iff (L / z^m) w0 = 0; the quotient has the smaller z-degree and, in a
        MUM chart, the initial form that was hidden behind the monomial factor)."""
        m = self.monomial_content
        if not any(m):
            return self
        return self._new({(_sub(a, m), b): v for (a, b), v in self._t.items()})

    def change_chart(self, N) -> "PFOperator":
        """The same operator in the coordinates of another charge matrix.

        If Q_old = N Q_new (N an integer matrix with det +-1, N[a][b] the coefficient of
        row b of Q_new in row a of Q_old; see chart_change_matrix), then
            z_old^a = z_new^{N^T a},     theta_old,a = sum_b (N^{-1})_{ba} theta_new,b,
        and the normal order is preserved (the theta's commute among themselves and the
        substitution is linear with constant coefficients).  A negative entry of N
        produces Laurent monomials; they are cleared by a left monomial factor z^s, which
        changes the polynomial ideal only by a unit of C[z^{+-1}].  Apply strip_content
        afterwards to remove the monomial content the change typically creates."""
        h = self.h
        N = [[int(x) for x in r] for r in N]
        Ninv = _inv_frac(N)
        if any(x.denominator != 1 for r in Ninv for x in r):
            raise ValueError("N is not unimodular: the two charge matrices span different lattices")
        Ninv = [[int(x) for x in r] for r in Ninv]
        # theta_old,a as a dict {theta_new exponent: coefficient}
        lin = [{tuple(int(j == b) for j in range(h)): Ninv[b][a] for b in range(h) if Ninv[b][a]}
               for a in range(h)]
        cache = {}

        def theta_poly(bexp):
            p = cache.get(bexp)
            if p is None:
                if not any(bexp):
                    p = {(0,) * h: 1}
                else:
                    i = next(j for j, x in enumerate(bexp) if x)
                    prev = theta_poly(bexp[:i] + (bexp[i] - 1,) + bexp[i + 1:])
                    p = {}
                    for e, v in prev.items():
                        for e2, w in lin[i].items():
                            k = _add(e, e2)
                            p[k] = p.get(k, 0) + v * w
                    p = {k: v for k, v in p.items() if v}
                cache[bexp] = p
            return p

        t = {}
        for (a, b), c in self._t.items():
            a2 = tuple(sum(N[i][j] * a[i] for i in range(h)) for j in range(h))
            for e, v in theta_poly(b).items():
                k = (a2, e)
                t[k] = t[k] + c * v if k in t else c * v
        t = {k: v for k, v in t.items() if v != 0}
        if not t:
            return self._new({})
        shift = tuple(max(0, -min(a[j] for a, _ in t)) for j in range(h))
        return self._new({(_add(a, shift), b): v for (a, b), v in t.items()})

    def __eq__(self, other):
        if not isinstance(other, PFOperator):
            return NotImplemented
        return self.h == other.h and self._t == other._t

    def __hash__(self):
        return hash(frozenset((k, int(v)) for k, v in self._t.items()))

    # ---------------------------------------------------------------- action on series
    def act(self, c: Callable, N) -> fmpz:
        """[z^N](L w) for w = sum_n c(n) z^n, with c(n) = 0 off the positive orthant."""
        N = tuple(N)
        s = fmpz(0)
        for (a, b), v in self._t.items():
            m = _sub(N, a)
            if min(m) < 0:
                continue
            w = 1
            for mi, bi in zip(m, b):
                if bi:
                    w *= mi ** bi
            if w:
                cm = c(m)
                if cm != 0:
                    s += v * w * cm
        return s

    # ---------------------------------------------------------------- display
    def to_str(self, factor: bool = True, z: str = "z", theta: str = "θ",
               index_base: int = 0) -> str:
        """sum_a z^a P_a(theta), z's printed left of theta's.  With factor=True (and
        sympy available) each P_a is factored -- legitimate because the theta's commute
        among themselves; mixed z/theta factorizations are never attempted."""
        if not self._t:
            return "0"
        pieces = []
        for a, P in self.by_z().items():
            s, sign, is_sum = _theta_poly_str(P, self.h, factor, theta, self.term_order, index_base)
            zs = "*".join(f"{z}{i + index_base}" + (f"^{e}" if e > 1 else "") for i, e in enumerate(a) if e)
            if not zs:
                body = f"({s})" if (is_sum and sign < 0) else s
            elif s == "1":
                body = zs
            elif s.isdigit():
                body = f"{s}*{zs}"
            else:
                num, rest = _split_int_prefix(s) if not is_sum else ("", s)
                rest = f"({rest})" if is_sum else rest
                body = f"{num}*{zs}*{rest}" if num else f"{zs}*{rest}"
            pieces.append((sign, body))
        out = ("-" if pieces[0][0] < 0 else "") + pieces[0][1]
        for sign, body in pieces[1:]:
            out += (" - " if sign < 0 else " + ") + body
        return out

    def __str__(self):
        return self.to_str()

    def __repr__(self):
        s = self.to_str(factor=False)
        if len(s) > 100:
            s = s[:97] + "..."
        return f"<PFOperator order={self.order} zdeg={self.z_degree} terms={len(self)}: {s}>"

    def to_mathematica(self, index_base: int = 1, z: str = "z", theta: str = "theta",
                       factor: bool = True) -> str:
        """Input form for Mathematica, z left of theta, variables z1.., theta1.. by
        default (index_base=0 for z0..)."""
        return self.to_str(factor=factor, z=z, theta=theta, index_base=index_base)

    @classmethod
    def from_string(cls, s: str, h: int, index_base: int = 1, z: str = "z",
                    theta: str = "theta", term_order=None):
        """Parse an operator written with commuting symbols, z's understood to the LEFT
        of theta's.  Accepts the plain spelling 'theta1^2 - z2*(theta1^2 - 4*theta1*theta2)'
        ('^' or '**', '*' or a space for products, rational coefficients), the Greek
        spelling of to_str ('θ0', index_base=0), and Mathematica's InputForm with
        Subscript[\\[Theta], i], Subsuperscript[\\[Theta], i, k] and \\[Phi] / \\[Zeta] / z
        for the coordinates.  No sympy needed."""
        return cls(_parse_operator(s, h, index_base, z, theta), h=h, term_order=term_order)

    from_mathematica = from_string

_MMA_SUBS = [
    (r"Subsuperscript\[\\\[Theta\],\s*(\d+),\s*(\d+)\]", r"(T\1**\2)"),
    (r"Subscript\[\\\[Theta\],\s*(\d+)\]", r"T\1"),
    (r"Subsuperscript\[\\\[(?:Phi|Zeta)\],\s*(\d+),\s*(\d+)\]", r"(Z\1**\2)"),
    (r"Subscript\[\\\[(?:Phi|Zeta)\],\s*(\d+)\]", r"Z\1"),
    (r"Subsuperscript\[z,\s*(\d+),\s*(\d+)\]", r"(Z\1**\2)"),
    (r"Subscript\[z,\s*(\d+)\]", r"Z\1"),
    (r"\\\[Theta\](\d+)", r"T\1"),
    (r"\\\[(?:Phi|Zeta)\](\d+)", r"Z\1"),
]


class _CPoly:
    """Commutative polynomial {(a, b): Fraction} in z^a theta^b, for parsing only."""

    __slots__ = ("h", "t")

    def __init__(self, h, t=None):
        self.h, self.t = h, ({} if t is None else {k: v for k, v in t.items() if v})

    @classmethod
    def const(cls, h, c):
        return cls(h, {((0,) * h, (0,) * h): Fraction(c)})

    def _coerce(self, other):
        if isinstance(other, _CPoly):
            return other
        if isinstance(other, (numbers.Rational, int)):
            return _CPoly.const(self.h, other)
        return NotImplemented

    def __add__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return other
        t = dict(self.t)
        for k, v in other.t.items():
            t[k] = t.get(k, 0) + v
        return _CPoly(self.h, t)

    __radd__ = __add__

    def __neg__(self):
        return _CPoly(self.h, {k: -v for k, v in self.t.items()})

    def __sub__(self, other):
        other = self._coerce(other)
        return other if other is NotImplemented else self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return other
        t = {}
        for (a, b), v in self.t.items():
            for (a2, b2), w in other.t.items():
                k = (_add(a, a2), _add(b, b2))
                t[k] = t.get(k, 0) + v * w
        return _CPoly(self.h, t)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, _CPoly):
            if len(other.t) == 1 and next(iter(other.t)) == ((0,) * self.h, (0,) * self.h):
                other = next(iter(other.t.values()))
            else:
                raise ValueError("division by a non-constant")
        c = Fraction(other)
        return _CPoly(self.h, {k: v / c for k, v in self.t.items()})

    def __rtruediv__(self, other):
        return _CPoly.const(self.h, other) / self

    def __pow__(self, e):
        e = int(e)
        out = _CPoly.const(self.h, 1)
        for _ in range(e):
            out = out * self
        return out


_MMA_SUBS = [
    (r"Subsuperscript\[\\\[Theta\],\s*(\d+),\s*(\d+)\]", r"(T\1**\2)"),
    (r"Subscript\[\\\[Theta\],\s*(\d+)\]", r"T\1"),
    (r"Subsuperscript\[\\\[(?:Phi|Zeta)\],\s*(\d+),\s*(\d+)\]", r"(Z\1**\2)"),
    (r"Subscript\[\\\[(?:Phi|Zeta)\],\s*(\d+)\]", r"Z\1"),
    (r"Subsuperscript\[z,\s*(\d+),\s*(\d+)\]", r"(Z\1**\2)"),
    (r"Subscript\[z,\s*(\d+)\]", r"Z\1"),
    (r"\\\[Theta\](\d+)", r"T\1"),
    (r"\\\[(?:Phi|Zeta)\](\d+)", r"Z\1"),
]


def _parse_operator(s: str, h: int, index_base: int, z: str, theta: str) -> dict:
    """{(a, b): fmpz} from a commutative expression, denominators cleared."""
    import re

    txt = s.strip()
    if txt.startswith("{") and txt.endswith("}"):
        txt = txt[1:-1]
    for pat, rep in _MMA_SUBS:
        txt = re.sub(pat, rep, txt)
    txt = txt.replace("θ", theta)                      # the Greek spelling of to_str
    txt = re.sub(rf"\b{re.escape(theta)}(\d+)\b", r"T\1", txt)
    txt = re.sub(rf"\b{re.escape(z)}(\d+)\b", r"Z\1", txt)
    txt = txt.replace("^", "**")
    # implicit multiplication: a space between two operands
    txt = re.sub(r"(?<=[\w\)\]])\s+(?=[\w\(])", "*", txt)
    txt = re.sub(r"\s+", "", txt)
    if not re.fullmatch(r"[TZ0-9+\-*/().]*", txt):
        bad = sorted(set(re.findall(r"[^TZ0-9+\-*/().]", txt)))
        raise ValueError(f"cannot parse operator: unexpected characters {bad}")
    txt = re.sub(r"(?<![\w.])(\d+)(?![\w.])", r"_F(\1)", txt)   # exact rationals
    txt = re.sub(r"_F\((\d+)\)(?=\*\*)", r"\1", txt)          # ...but integer exponents
    txt = re.sub(r"\*\*_F\((\d+)\)", r"**\1", txt)
    env = {"_F": Fraction, "__builtins__": {}}
    for i in range(h):
        e = tuple(int(j == i) for j in range(h))
        env[f"T{i + index_base}"] = _CPoly(h, {((0,) * h, e): Fraction(1)})
        env[f"Z{i + index_base}"] = _CPoly(h, {(e, (0,) * h): Fraction(1)})
    try:
        val = eval(txt, env)
    except NameError as e:
        raise ValueError(f"cannot parse operator: {e} (index_base={index_base}, h={h})") from None
    if not isinstance(val, _CPoly):
        val = _CPoly.const(h, val)
    den = 1
    for v in val.t.values():
        den = lcm(den, v.denominator)
    return {k: fmpz(int(v * den)) for k, v in val.t.items()}


def _mono_str(b, theta, base=0) -> str:
    parts = [f"{theta}{i + base}" + (f"^{e}" if e > 1 else "") for i, e in enumerate(b) if e]
    return "*".join(parts) if parts else "1"


def _split_int_prefix(s):
    """'5*(...)' -> ('5', '(...)'); anything else -> ('', s)."""
    head, sep, rest = s.partition("*")
    if sep and head.isdigit():
        return head, rest
    return "", s


def _theta_poly_str(P, h, factor, theta, tord, base=0):
    """(string, sign, is_sum) with P = sign * string."""
    if factor:
        try:
            import sympy
        except ImportError:
            factor = False
    if factor:
        th = [sympy.Symbol(f"{theta}{i + base}") for i in range(h)]
        expr = sympy.Add(*[sympy.Integer(int(c)) * sympy.Mul(*[t ** e for t, e in zip(th, b)])
                           for b, c in P.items()])
        f = sympy.factor(expr)
        sign = 1
        if f.could_extract_minus_sign():
            f, sign = -f, -1
        return sympy.sstr(f).replace("**", "^"), sign, bool(f.is_Add)
    items = sorted(P.items(), key=lambda bc: tord.theta_key(bc[0]), reverse=True)
    sign = -1 if items[0][1] < 0 else 1
    out = ""
    for k, (b, c) in enumerate(items):
        c = c * sign
        neg, mag = c < 0, abs(int(c))
        ms = _mono_str(b, theta, base)
        term = ms if mag == 1 and ms != "1" else (f"{mag}" if ms == "1" else f"{mag}*{ms}")
        out += (("-" if neg else "") if k == 0 else (" - " if neg else " + ")) + term
    return out, sign, len(items) > 1


# --------------------------------------------------------------------------------------
# exact linear algebra
# --------------------------------------------------------------------------------------

def _dense(rows, cols) -> fmpz_mat:
    """fmpz_mat with one row per dict {monomial: value}, columns in the order `cols`."""
    idx = {m: i for i, m in enumerate(cols)}
    n = len(cols)
    flat = [0] * (len(rows) * n)
    for i, r in enumerate(rows):
        base = i * n
        for m, v in r.items():
            flat[base + idx[m]] = v
    return fmpz_mat(len(rows), n, flat)


def _rref_rows(rows, key) -> list:
    """Reduced row echelon form of sparse rows {monomial: fmpz} with the columns
    ordered by `key` descending (flint's fraction-free rref, rows made primitive).
    Returns [(leading monomial, row dict)] by decreasing leading monomial; the leading
    monomials are exactly those of the span and no row contains another's."""
    rows = [r for r in rows if r]
    if not rows:
        return []
    cols = sorted({m for r in rows for m in r}, key=key, reverse=True)
    res = _dense(rows, cols).rref()          # (rref, den, rank) in python-flint 0.9
    R, rank = res[0], res[-1]
    n = len(cols)
    out = []
    for i in range(rank):
        row = {}
        for j in range(n):
            v = R[i, j]
            if v != 0:
                row[cols[j]] = v
        g = _content(row.values())
        if g > 1:
            row = {m: v // g for m, v in row.items()}
        out.append((cols[min(cols.index(m) for m in row)], row))
    return out


def _reduce_by_pivots(target: dict, piv: dict, key) -> dict:
    """Remainder of the sparse row `target` modulo the echelon rows `piv` ({leading
    monomial: row}, each row's leading monomial being its largest monomial for `key`
    and distinct), with integer (fmpz) arithmetic.  Pivot monomials are eliminated in
    decreasing order, so it is correct for reduced and for merely triangular rows;
    empty iff target lies in their span."""
    t = {m: _fz(v) for m, v in target.items() if v != 0}
    while True:
        hits = [m for m in t if m in piv]
        if not hits:
            return t
        m = max(hits, key=key)
        c, row = t[m], piv[m]
        p = _fz(row[m])
        g = c.gcd(p)
        c, p = c // g, p // g
        t = {k: p * v for k, v in t.items()}
        for k, v in row.items():
            t[k] = t.get(k, fmpz(0)) - c * _fz(v)
        t = {k: v for k, v in t.items() if v != 0}


def _rank_rows(rows, extra=None) -> tuple:
    """(rank of rows, rank of rows + [extra]) for sparse dict rows; extra may be None."""
    rows = [r for r in rows if r]
    cols = sorted({m for r in rows for m in r} | (set(extra) if extra else set()))
    if not rows:
        return 0, (1 if extra else 0)
    r0 = _dense(rows, cols).rank()
    if extra is None:
        return r0, r0
    return r0, _dense(rows + [extra], cols).rank()


def _primitive_columns(X: fmpz_mat, ncols: int | None = None) -> fmpz_mat:
    n = X.nrows()
    k = X.ncols() if ncols is None else ncols
    K = fmpz_mat(n, k)
    for j in range(k):
        col = [X[i, j] for i in range(n)]
        g = _content(col)
        for i in range(n):
            K[i, j] = col[i] // g if g > 1 else col[i]
    return K


def _identity(n: int) -> fmpz_mat:
    I = fmpz_mat(n, n)
    for i in range(n):
        I[i, i] = 1
    return I


def _kernel_of_rows(rows: list, n: int) -> fmpz_mat:
    """n x r matrix whose primitive columns span {v : row . v = 0 for all rows}."""
    if not rows:
        return _identity(n)
    A = fmpz_mat(len(rows), n, [x for r in rows for x in r])
    X, k = A.nullspace()
    return _primitive_columns(X, k)


def _kernel_of_mat(C: fmpz_mat) -> fmpz_mat:
    X, k = C.nullspace()
    return _primitive_columns(X, k)


def _is_zero_mat(C: fmpz_mat) -> bool:
    return all(C[i, j] == 0 for i in range(C.nrows()) for j in range(C.ncols()))


def _nmod_kernel(rows, ncols, p) -> list:
    """Basis of {x : rows . x = 0 mod p} as lists of ints (flint.nmod_mat rref; the canonical
    basis, toricpf.linalg.kernel_mod_p)."""
    return _la.kernel_mod_p(rows, ncols, p)


def _nmod_poly(a, p):
    from flint import nmod_poly
    return nmod_poly([int(x) % p for x in a], p)


def _poly_lcm_mod(a, b, p):
    """A least common multiple of two polynomials mod p (coefficient lists, constant term
    first), by flint.nmod_poly: a * (b / gcd(a, b)); its degree is what the Macaulay step uses."""
    A, B = _nmod_poly(a, p), _nmod_poly(b, p)
    return [int(c) for c in (A * (B // A.gcd(B))).coeffs()]


def _poly_eval_mod(a, t, p) -> int:
    """sum_i a_i t^i mod p, by flint.nmod_poly."""
    return int(_nmod_poly(a, p)(t)) if any(a) else 0


# r3.11.41: the CRT and rational reconstruction live in toricpf.linalg (multimodular had a copy)
_crt_vec = _la.crt_vectors
_ratrec_local = _la.rational_reconstruction


def _bump(x):
    return x + 1 if isinstance(x, int) else tuple(v + 1 for v in x)


class _ModularBackend:
    """Word-size linear algebra mod p = 2^61 - 1 through flint.nmod_mat, used only for
    ranks and for picking independent rows; every exact result is recomputed over Z."""

    def __init__(self):
        from flint import nmod_mat
        self.nmod_mat = nmod_mat
        self.p = _P61
        res = nmod_mat(2, 2, [1, 2, 2, 4], self.p).rref()    # probe the API once
        R, r = res[0], res[-1]
        if r != 1 or int(R[0, 0]) != 1 or int(R[1, 1]) != 0:
            raise RuntimeError("unexpected nmod_mat behaviour")

    def _mat(self, rows, n):
        p = self.p
        return self.nmod_mat(len(rows), n, [int(x) % p for r in rows for x in r], p)

    def rank(self, rows, n) -> int:
        return 0 if not rows else self._mat(rows, n).rank()

    def tracker(self, n) -> "_RankTracker":
        return _RankTracker(self, n)

    def independent_rows(self, rows, n) -> list:
        """Indices of a maximal set of rows independent mod p (pivot columns of the
        transpose's reduced row echelon form)."""
        m = len(rows)
        p = self.p
        T = self.nmod_mat(n, m, [int(rows[i][j]) % p for j in range(n) for i in range(m)], p)
        res = T.rref()
        R, r = res[0], res[-1]
        out, j = [], 0
        for i in range(r):
            while j < m and int(R[i, j]) == 0:
                j += 1
            out.append(j)
            j += 1
        return out


class _RankTracker:
    """Rank mod p of a growing set of rows, kept as the reduced echelon form of what
    was seen so far (at most n rows), so each new layer costs O((rank + new) n rank)
    instead of a rank of all rows from scratch."""

    def __init__(self, mb, n):
        self.mb, self.n, self.p = mb, n, mb.p
        self.R = []            # reduced rows (python ints mod p)
        self.rank = 0

    def add(self, rows) -> int:
        if not rows:
            return self.rank
        p, n = self.p, self.n
        flat = [x for r in self.R for x in r] + [int(x) % p for r in rows for x in r]
        M = self.mb.nmod_mat(len(self.R) + len(rows), n, flat, p)
        res = M.rref()
        R, r = res[0], res[-1]
        self.R = [[int(R[i, j]) for j in range(n)] for i in range(r)]
        self.rank = r
        return r


_MODULAR = None


def _modular_backend():
    """The modular backend, or None (with one warning) if flint.nmod_mat is unusable."""
    global _MODULAR
    if _MODULAR is None:
        try:
            _MODULAR = _ModularBackend()
        except Exception as e:  # pragma: no cover - depends on the flint build
            warnings.warn(f"modular backend unavailable ({e!r}); using exact kernels")
            _MODULAR = False
    return _MODULAR or None


# --------------------------------------------------------------------------------------
# the support cone, enumerated layer by layer
# --------------------------------------------------------------------------------------

class _SupportEnumerator:
    """Lattice points of {n >= 0 : l_j . n >= 0 (divisor columns), l_e . n <= 0 (equation
    columns)} with |n| = M, enumerated coordinate by coordinate with the bounds given by
    Fourier-Motzkin projections of the polyhedron (computed once, with M as an extra
    variable).  For a thin support -- the rule in MUM charts of non-unimodular models,
    where the first nonzero coefficient after c(0) can sit at |n| = 15 and the next at 30 -- this
    visits only the points that exist instead of all C(M+h-1, h-1) exponents.

    The projections are computed on the first layer() (r3.11.18), not in the constructor:
    PFIdeal builds an enumerator for every ideal with known charges, but with identity rows
    (the scans' and targeted_solve's default) no layer is ever asked for, and at h11 = 7 the
    elimination took 1-36 s per ideal -- and gave up (more than max_ineqs inequalities at
    a late step) on all eleven classes of the tail, so the brute-force layers were used
    anyway.  A step stops as soon as it passes max_ineqs (_fm_eliminate's limit)."""

    def __init__(self, charges, negative=(0,), max_ineqs: int = 4000):
        Q = [tuple(int(x) for x in r) for r in charges]
        self.Q, self.h = Q, len(Q)
        self.neg = set(negative)
        h, ncol = self.h, len(Q[0])
        self.cols = [tuple(Q[a][j] for a in range(h)) for j in range(ncol)]
        self.max_ineqs = max_ineqs
        self._ok = None                   # None: the projections are not computed yet

    @property
    def ok(self) -> bool:
        """Whether the projections are used (False: more than max_ineqs inequalities at
        some step, or the elimination failed; layer() then filters all exponents)."""
        if self._ok is None:
            try:
                self._project()
            except Exception:  # pragma: no cover - fall back to brute-force layers
                self.proj, self._ok = [None] * self.h, False
        return self._ok

    def _project(self):
        Q, h, ncol, max_ineqs = self.Q, self.h, len(self.Q[0]), self.max_ineqs
        ineqs = []
        for i in range(h):
            ineqs.append(([Fraction(int(p == i)) for p in range(h)] + [Fraction(0)], Fraction(0)))
        for j in range(ncol):
            s = -1 if j in self.neg else 1
            ineqs.append(([Fraction(s * Q[a][j]) for a in range(h)] + [Fraction(0)], Fraction(0)))
        ineqs.append(([Fraction(1)] * h + [Fraction(-1)], Fraction(0)))      # sum n - M >= 0
        ineqs.append(([Fraction(-1)] * h + [Fraction(1)], Fraction(0)))      # M - sum n >= 0
        proj = [None] * h                 # proj[k]: variables n_0..n_k, then M (index k+1)
        proj[h - 1] = ineqs
        cur = ineqs
        ok = True
        for k in range(h - 1, 0, -1):
            cur = _fm_eliminate(cur, k, limit=max_ineqs)
            if cur is None:
                ok = False
                break
            proj[k - 1] = cur
        self.proj, self._ok = proj, ok

    def in_support(self, n) -> bool:
        for j, l in enumerate(self.cols):
            d = sum(x * y for x, y in zip(l, n))
            if (d > 0) if j in self.neg else (d < 0):
                return False
        return True

    def layer(self, M: int) -> list:
        """Support points with |n| = M, sorted."""
        h = self.h
        if not self.ok:
            return [n for n in exponents_of_degree(h, M) if self.in_support(n)]
        out = []

        def rec(k, prefix):
            lo, hi = 0, M - sum(prefix)
            for a, c in self.proj[k]:
                rest = c + a[k + 1] * M
                for i in range(k):
                    if a[i]:
                        rest += a[i] * prefix[i]
                ak = a[k]
                if ak > 0:
                    b = math.ceil(-rest / ak)
                    if b > lo:
                        lo = b
                elif ak < 0:
                    b = math.floor(rest / (-ak))
                    if b < hi:
                        hi = b
                elif rest < 0:
                    return
            if lo > hi:
                return
            if k == h - 1:
                for v in range(lo, hi + 1):
                    out.append(prefix + (v,))
            else:
                for v in range(lo, hi + 1):
                    rec(k + 1, prefix + (v,))

        rec(0, ())
        return sorted(out)

def support_points(charges, degree: int, negative=(0,)) -> list:
    """Lattice points of the support cone with total degree exactly `degree`."""
    return _SupportEnumerator(charges, negative).layer(degree)


# --------------------------------------------------------------------------------------
# the period view
# --------------------------------------------------------------------------------------

class _PeriodView:
    """The one place PFIdeal talks to the fundamental-period object.

    Accepts, in this order of preference:
      * an object with a coefficient method named coeff / coefficient / get_coefficient /
        c, taking the exponent tuple n, plus an optional extend / extend_to /
        compute(degree);
      * a plain callable n -> c(n);
      * an array-like indexed by the exponent tuple; indices outside its shape read
        as 0, so pass a big enough `order` or supply a callable instead.
    Values may be fmpz, int, fmpq or Fraction; a rational c(n) is stored as a
    (numerator, denominator) pair and the rows are cleared of denominators (so a
    "rational null space" is just the integral one).  When the charge matrix is known
    (PFIdeal sets `enumerator`), the support is enumerated from the cone inequalities
    instead of by testing every exponent.
    """

    _COEFF_NAMES = ("coeff", "coefficient", "get_coefficient", "c")
    _EXTEND_NAMES = ("extend", "extend_to", "compute")

    def __init__(self, period, h=None, coeff=None):
        self.period = period
        if h is None:
            h = getattr(period, "h11", None)
            if callable(h):
                h = h()
        if h is None and hasattr(period, "shape"):
            h = len(period.shape)
        if h is None:
            raise ValueError("cannot read h11 from the period object; pass h11=...")
        self.h = int(h)
        self._extended = -1
        self._c = {}
        self._den = {}          # m -> denominator of c(m) when it is not 1
        self._layers = {}       # M -> support points of total degree M
        self.rational = False   # set once any c(m) with denominator > 1 is seen
        self.enumerator = None  # _SupportEnumerator when the charges are known
        if coeff is not None:
            self._get = coeff
        else:
            for name in self._COEFF_NAMES:
                f = getattr(period, name, None)
                if callable(f):
                    self._get = f
                    break
            else:
                if callable(period):
                    self._get = period
                elif hasattr(period, "__getitem__"):
                    self._get = self._array_getter(period)
                else:
                    raise ValueError("period object has no coeff(n) method, is not "
                                     "callable and is not indexable")
        self._ext = None
        for name in self._EXTEND_NAMES:
            f = getattr(period, name, None)
            if callable(f):
                self._ext = f
                break

    @staticmethod
    def _array_getter(arr):
        shape = getattr(arr, "shape", None)

        def get(m):
            if shape is not None and any(x >= s for x, s in zip(m, shape)):
                return 0
            try:
                return arr[tuple(m)]
            except (IndexError, KeyError):
                return 0
        return get

    def ensure(self, degree: int):
        """Make every c(n) with |n| <= degree available."""
        if degree <= self._extended:
            return
        if self._ext is not None:
            self._ext(degree)
        self._extended = degree

    def support_layer(self, M: int) -> list:
        """The support points with |m| = M (cached): the only N - a that can give a
        nonzero row entry."""
        L = self._layers.get(M)
        if L is None:
            self.ensure(M)
            cand = self.enumerator.layer(M) if self.enumerator is not None else exponents_of_degree(self.h, M)
            L = self._layers[M] = [m for m in cand if self(m) != 0]
        return L

    def _store(self, m, v):
        p, q = _num_den(v)
        if q != 1:
            self._den[m] = q
            self.rational = True
        self._c[m] = p
        return p

    def __call__(self, m) -> fmpz:
        """Numerator of c(m) (c(m) itself when integral)."""
        v = self._c.get(m)
        if v is None:
            v = self._store(m, self._get(m))
        return v

    def den(self, m) -> fmpz:
        """Denominator of c(m) (1 unless the period has rational coefficients)."""
        if m not in self._c:
            self(m)
        return self._den.get(m, _ONE)


def _num_den(v):
    """(numerator, denominator) as fmpz for int / fmpz / fmpq / Fraction / numpy ints."""
    if isinstance(v, fmpz):
        return v, _ONE
    if isinstance(v, numbers.Integral):
        return fmpz(int(v)), _ONE
    p, q = getattr(v, "p", None), getattr(v, "q", None)           # flint fmpq
    if p is None:
        p, q = getattr(v, "numerator", None), getattr(v, "denominator", None)
    if p is None:
        if isinstance(v, float) and v.is_integer():
            return fmpz(int(v)), _ONE
        raise TypeError(f"period coefficient of unsupported type {type(v).__name__}")
    p, q = fmpz(int(p)), fmpz(int(q))
    if q < 0:
        p, q = -p, -q
    g = p.gcd(q)
    if g > 1:
        p, q = p // g, q // g
    return p, q


class _GaugeTable:
    """The products z^c theta^d g that fit in the boxes V(order, D) searched so far at
    one order bound, grown degree by degree and generator by generator, with their
    reduced row echelon form (flint rref, recomputed lazily when rows were added).

    piv       {leading monomial: primitive reduced row}  -- the gauge nodes
    parent    {leading monomial: (generator index, c, d) or None}
    is_s_node {leading monomial: bool}  -- True when no product has this nominal leading
              monomial z^c theta^d LM(g): the node arose from a cancellation between
              products (an S-polynomial remainder) and has no single parent
    done      {(generator index, c, d)} already inserted
    """

    def __init__(self, order, term_order: TermOrder):
        self.order = order
        self.key = term_order.key
        self.rows, self.done = [], set()        # rows: (dict, nominal LM, (gi, c, d))
        self.zdeg = None
        self._dirty = True
        self._piv, self._parent, self._s = {}, {}, {}

    def extend(self, ideal: "PFIdeal", V: Ansatz):
        """Insert every product inside V not inserted yet (V must contain the boxes
        seen before at this order; a smaller box just adds nothing new)."""
        if self.zdeg is not None and not _box_contains(V.zdeg, self.zdeg):
            V = Ansatz(V.h, V.order, _box_union(V.zdeg, self.zdeg))
        self.zdeg = V.zdeg
        thetas, zs = V.theta_exponents(), V.z_exponents()
        for gi, g in enumerate(ideal._gens):
            a0, b0 = g.leading_monomial
            for d in thetas:
                if not ideal._product_fits(g, (0,) * V.h, d, V):
                    continue
                T = None
                for c in zs:
                    if (gi, c, d) in self.done or not ideal._product_fits(g, c, d, V):
                        continue
                    self.done.add((gi, c, d))
                    if T is None:
                        T = ideal._theta_multiple(gi, d)
                    row = {(_add(a, c), b): v for (a, b), v in T._t.items()}
                    self.rows.append((row, (_add(a0, c), _add(b0, d)), (gi, c, d)))
                    self._dirty = True

    def _reduce(self):
        if not self._dirty:
            return
        nominal = {}
        for _, lm, par in self.rows:
            nominal.setdefault(lm, par)
        self._piv, self._parent, self._s = {}, {}, {}
        for lm, row in _rref_rows((r for r, _, _ in self.rows), self.key):
            self._piv[lm] = row
            self._parent[lm] = nominal.get(lm)
            self._s[lm] = lm not in nominal
        self._dirty = False

    @property
    def piv(self) -> dict:
        self._reduce()
        return self._piv

    @property
    def parent(self) -> dict:
        self._reduce()
        return self._parent

    @property
    def is_s_node(self) -> dict:
        self._reduce()
        return self._s

    def __len__(self):
        return len(self.piv)


def _full_part(x) -> frozenset:
    """The monomials of an explicit z-set with every theta-order (a GradedSet's top)."""
    low = getattr(x, "low", None)
    return frozenset(x) - low if low else frozenset(x)


def _box_contains(outer, inner) -> bool:
    if isinstance(outer, int) and isinstance(inner, int):
        return outer >= inner
    if isinstance(outer, tuple) and isinstance(inner, tuple):
        return all(x >= y for x, y in zip(outer, inner))
    if isinstance(outer, frozenset) and isinstance(inner, frozenset):
        if getattr(outer, "low", None) or getattr(inner, "low", None):   # r3.10m.1
            return frozenset(inner) <= frozenset(outer) and _full_part(inner) <= _full_part(outer)
        return inner <= outer
    raise ValueError("cannot mix kinds of z-bounds (total degree / box / explicit set) "
                     "at one order; use one kind per order")


def _box_union(x, y):
    if isinstance(x, int):
        return max(x, y)
    if isinstance(x, frozenset):
        if getattr(x, "low", None) or getattr(y, "low", None):           # r3.10m.1
            top = _full_part(x) | _full_part(y)
            return GradedSet(top, (frozenset(x) | frozenset(y)) - top)
        return x | y
    return tuple(max(a, b) for a, b in zip(x, y))


@dataclass
class SearchStep:
    """Bookkeeping for one search(order, zdeg) call."""
    order: object
    zdeg: object
    n_monomials: int
    n_gauged: int
    n_columns: int
    row_degree: int = -1
    row_degree_required: int = -1
    found: list = field(default_factory=list)
    box_redundant: int = 0
    seconds: float = 0.0
    own_gauge: bool = False     # r3.11.4: V's own gauge table (V not a superset of the last box)

    def __str__(self):
        extra = f" (+{self.box_redundant} kernel elements redundant within the box)" if self.box_redundant else ""
        if self.own_gauge:
            extra += " (gauged by its own products)"
        return (f"order {self.order}, zdeg {self.zdeg}: {self.n_monomials} monomials, "
                f"{self.n_gauged} gauged, {self.n_columns} unknowns, rows to |N| = "
                f"{self.row_degree} (>= {self.row_degree_required}), new: {len(self.found)}"
                f"{extra}  ({self.seconds:.2f}s)")


# --------------------------------------------------------------------------------------
# the PF ideal
# --------------------------------------------------------------------------------------

def _rref_mod(piv: dict, p: int) -> dict:
    """The reduced row echelon form of the echelon form _rank_mod keeps ({pivot: row}, each
    row normalized to 1 at its pivot = its largest key, every key <= the pivot): the pivot
    keys are eliminated from every other row, smallest pivot first -- at its turn a row holds
    no other pivot key, so nothing is reintroduced.  Canonical for the row space."""
    rows = {m: dict(r) for m, r in piv.items()}
    for m in sorted(rows):
        rm = rows[m]
        for m2, r2 in rows.items():
            if m2 != m and m in r2:
                c = r2[m]
                for key, v in rm.items():
                    r2[key] = (r2.get(key, 0) - c * v) % p
                for key in [key for key, v in r2.items() if not v]:
                    del r2[key]
    return rows


class CzBasis:
    """A C(z)-basis of the order-filtered pieces of an ideal, maintained incrementally.

    Keeps the echelon forms of S_k = span_C(z){theta^d g : g kept, ord g + |d| <= k} for
    k = 1..kmax, with the polynomial coefficients evaluated at one integer point modulo
    p = 2^61 - 1.  offer(g) keeps g iff it is independent of S_{ord g}; then its
    theta-multiples are pushed into every higher S_k.  Each offer costs one sparse
    echelon update of C(kmax - ord g + h, h) short vectors, so the dimensions that
    drive the search (dim S_2 against C(h,2), c_3 = dim I_<=3 - dim F_1 I_<=2, dim S_3
    against dim I_<=3) are always at hand without recomputing anything.

    Soundness: a specialization never has larger rank than the generic one, so an
    operator kept here is certainly independent over C(z); one dropped is dependent
    with overwhelming probability, and if it was not, the dimensions only come out
    SMALLER -- the search goes on longer, but nothing false is ever certified, since
    every proof is about the kept operators themselves.  Offer operators in order of
    increasing order (as the driver does), or the kept set can be redundant."""

    def __init__(self, ideal, kmax: int = 3, seed: int = 1):
        self.I, self.h, self.kmax = ideal, ideal.h, kmax
        self.point = ideal._random_points(self.h, 1, seed)[0]
        self.piv = {k: {} for k in range(1, kmax + 1)}
        self.ops = []

    def dim(self, k: int) -> int:
        return len(self.piv[k])

    def target(self, k: int) -> int:
        return PFIdeal.cz_predicted(self.h, k)

    def filled(self, k: int) -> bool:
        return self.dim(k) >= self.target(k)

    def offer(self, g) -> bool:
        k = g.order
        if k > self.kmax or k < 1 or not g:
            return False
        vecs = self.I._cz_vectors([g], self.kmax, self.point, _P61)
        v0 = next(v for _, d, v in vecs if not any(d))
        r, _ = self.I._rank_mod([v0], _P61, self.piv[k])
        if not r:
            return False
        for k2 in range(k + 1, self.kmax + 1):
            self.I._rank_mod([v for _, d, v in vecs if k + sum(d) <= k2], _P61, self.piv[k2])
        self.ops.append(g)
        return True

    def offer_all(self, ops) -> int:
        return sum(self.offer(g) for g in sorted(ops, key=lambda g: g.order))

    def copy(self) -> "CzBasis":
        """An independent copy (same point, the echelon forms duplicated): a scratch basis
        to try offers on without touching this one -- search_certified(basis=...) uses one
        per round to decide which of the operators a search returns add a C(z)-direction."""
        B = CzBasis.__new__(CzBasis)
        B.I, B.h, B.kmax, B.point = self.I, self.h, self.kmax, self.point
        B.piv = {k: dict(v) for k, v in self.piv.items()}
        B.ops = list(self.ops)
        return B

    def contains(self, g) -> bool:
        """True iff g adds no C(z)-direction to S_{ord g} (nothing is inserted).  As in
        offer, 'contained' is a probabilistic verdict (dependent at one random point mod p:
        dependent over C(z) with probability 1 - O(deg/p)), 'not contained' a proof."""
        k = g.order
        if k > self.kmax or k < 1 or not g:
            return True
        vecs = self.I._cz_vectors([g], self.kmax, self.point, _P61)
        v0 = next(v for _, d, v in vecs if not any(d))
        r, _ = self.I._rank_mod([v0], _P61, dict(self.piv[k]))
        return r == 0

    def fingerprint(self, k=None, seed: int = 1) -> str:
        """A canonical identifier of the C(z)-span S_k of the kept operators (k = kmax by
        default): the reduced row echelon form of S_k in the theta-monomial basis, with the
        polynomial coefficients evaluated at the point of `seed` modulo p, hashed.  Two
        generating sets with the same C(z)-span give the same fingerprint whatever their
        presentation (which operators, how many terms, which degrees), so two proven runs of
        one class must agree on it -- the comparison scripts use it -- and the presentation
        can be chosen for readability alone.  For a complete generating set S_3 is I_PF ∩ F_3,
        which generates I_PF over C(z) (Corollary 'cz'), so the fingerprint identifies the
        ideal; for a short or unproven run it identifies what was found.  The point is fixed
        by `seed`, independent of the basis's own point, so that fingerprints of different
        runs are comparable; a point at which the span's rank drops (probability O(deg/p))
        would give a wrong fingerprint for that ideal, equal for no other."""
        import hashlib
        k = self.kmax if k is None else k
        point = self.I._random_points(self.h, 1, seed)[0]
        vecs = [v for _, _, v in self.I._cz_vectors(self.ops, k, point, _P61)]
        _, piv = self.I._rank_mod(vecs, _P61)
        rows = _rref_mod(piv, _P61)
        data = repr(sorted((m, sorted(row.items())) for m, row in rows.items()))
        return hashlib.sha1(data.encode()).hexdigest()[:16]

    def dim_F1(self, k: int) -> int:
        """dim span{theta^d g : g kept, ord g < k, ord g + |d| <= k}: the part of S_k
        coming from lower orders (for k = 3, dim F_1 I_<=2 once order 2 is filled)."""
        vecs = [v for _, _, v in self.I._cz_vectors([g for g in self.ops if g.order < k],
                                                    k, self.point, _P61)]
        return self.I._rank_of(vecs, _P61)

    def __repr__(self):
        return (f"CzBasis({len(self.ops)} ops, dims "
                + ", ".join(f"S_{k}={self.dim(k)}/{self.target(k)}"
                            for k in range(2, self.kmax + 1)) + ")")


class PFIdeal:
    """Picard-Fuchs ideal about a MUM point, built from the fundamental period.

    Parameters
    ----------
    period : GLSMPeriod (or anything with h11 / coeff(n) / extend)
    h11 : override the number of parameters
    term_order : TermOrder (default: theta-grevlex then z-grevlex, index 0 biggest)
    cy, glsm : kept for reference; default to period.cy / period.glsm when present
    method : 'modular' (default) or 'exact' null-space bookkeeping, or 'multimodular' (the
        backend in toricpf.multimodular, loaded on first use; its options such as
        rows='identity', workers='auto', threads='auto' are passed as keywords)

    Typical use
    -----------
        I = PFIdeal(period)                   # or PFIdeal.from_charges(Q, mori_rays=rays)
        I.build(max_order=3, max_zdeg=2)      # orders 2..3 (outer), z-degree 0..2 (inner)
        print(I.summary())
        I.certify_all()                       # [] once every generator is PROVEN to kill w0
        I.rank_certificate()                  # holonomic rank <= 2h+2: the ideal IS I_PF over C(z)
        I.cz_minimal()                        # C(h,2) operators of order 2 + c_3 of order 3
        I.hilbert_function()                  # (1, h, h, 1, 0) at a MUM point
        J = I.change_chart(Q_mum); J.saturate(); J.hilbert_function()
    """

    def __init__(self, period=None, *, coeff: Callable | None = None, h11: int | None = None,
                 term_order: TermOrder | None = None, cy=None, glsm=None,
                 method: str | None = None, **backend_options):
        if method == "multimodular":
            # The multimodular backend wraps this constructor (toricpf.multimodular.install,
            # idempotent); load it on first use and build the ideal through the wrapper.
            from . import multimodular as _mm
            _mm.install()
            PFIdeal.__init__(self, period, coeff=coeff, h11=h11, term_order=term_order,
                             cy=cy, glsm=glsm, method=method, **backend_options)
            return
        if backend_options:
            if getattr(type(self).__init__, "_mm", False):   # through the backend's wrapper
                raise TypeError(f"unexpected keyword arguments {sorted(backend_options)}: not "
                                f"keywords of solve() or PFIdeal, nor options of the "
                                f"multimodular backend (toricpf.multimodular.MMConfig)")
            raise TypeError(f"unexpected keyword arguments {sorted(backend_options)} (backend "
                            f"options need method='multimodular')")
        method = method or "modular"
        self.period = period
        self.cy = cy if cy is not None else getattr(period, "cy", None)
        self.glsm = glsm if glsm is not None else getattr(period, "glsm", None)
        if h11 is None and getattr(period, "h11", None) is None:
            if self.cy is not None:
                h11 = self.cy.h11()
            elif self.glsm is not None:
                h11 = len(self.glsm)
        self._pv = _PeriodView(period, h11, coeff)
        self.h = self._pv.h
        self.setup = {}
        Q = self.charges
        if Q is not None:
            neg = tuple(getattr(period, "negative", (0,)))
            esc = _orthant_escape(Q, neg)
            d = support_dimension(Q, neg)
            if esc is not None or d < self.h:
                why = (f"n = {list(esc[2])} has n_{esc[0]} < 0 and x_j(n) >= 0 for every divisor "
                       f"column j" if esc is not None else
                       f"the support meets the orthant in dimension {d} < h11 = {self.h}")
                raise ValueError(
                    f"condition (a) fails in this chart: the support cone of c(n) is not "
                    f"contained in the orthant ({why}), so the sum over n >= 0 is not the "
                    f"fundamental period, and what a certificate proves is about that sum.  "
                    f"Use a chart whose dual basis is effective (identity block) or a MUM "
                    f"chart from mum_setup().")
            try:
                self._pv.enumerator = _SupportEnumerator(Q, neg)
            except Exception:  # pragma: no cover - fall back to brute-force layers
                self._pv.enumerator = None
        self.term_order = term_order if term_order is not None else TermOrder(self.h)
        if self.term_order.h != self.h:
            raise ValueError("term order has the wrong number of variables")
        if method not in ("modular", "exact"):
            raise ValueError("method must be 'modular', 'exact' or 'multimodular'")
        self.method = method
        self._gens: list = []
        self.steps: list = []
        self.order = None            # current (order, z-degree) of the sweep
        self.deg = None
        self._tables: dict = {}      # order bound -> _GaugeTable (the gauge cache)
        self.kernels: dict = {}      # (order, zdeg) -> (columns, kernel matrix)
        self.last_system = None      # (columns, last row degree) of the last solve
        self._S = {}         # m -> {b: m^b c(m)} (coefficients of theta^b w0), None if c(m)=0
        self._thetamul = {}  # (generator index, d) -> theta^d * generator
        self._uni = {}       # k -> unisolvence depth of supp(c) for degree-k polynomials

    # ---------------------------------------------------------------- container
    @classmethod
    def from_charges(cls, charges, *, mori_rays=None, period_class=None, **kw) -> "PFIdeal":
        """Build the ideal straight from a charge matrix (origin column first).  The period
        is GLSMPeriod unless period_class (any class taking the charge matrix) says otherwise.

        GLSMPeriod is the default because, with the charge matrix known, the search only
        ever reads c(n) at the support points the cone enumerator lists, and GLSMPeriod
        evaluates the closed form (fmpz.fac_ui) at exactly those points.  A class that
        extends a degree-bounded region must fill all C(M+h, h) exponents with |n| <= M
        before any row of depth M is read: for the thin-support h11 = 5 model THIN5, 641
        coefficients to |n| = 65 against 12.1 million exponents (44 million to |n| = 85),
        which was a 15 s versus 0.4 s first rung.  The coefficients are the same.

        With mori_rays (relation vectors), the basis is first checked to be a MUM basis:
        every Mori ray a nonnegative integer combination of the rows (so z = 0 is a
        large-complex-structure point)."""
        Q = [tuple(int(x) for x in r) for r in charges]
        if any(sum(r) for r in Q):
            Q = [(-sum(r),) + r for r in Q]
        if mori_rays is not None:
            check_mum_basis(Q, mori_rays)
        period_class = period_class or GLSMPeriod
        return cls(period_class(Q), **kw)

    @property
    def gens(self) -> tuple:
        return tuple(self._gens)

    def __len__(self):
        return len(self._gens)

    def __iter__(self):
        return iter(self._gens)

    def __getitem__(self, i):
        return self._gens[i]

    @property
    def charges(self):
        """The GLSM charge matrix (origin column first), from the period object."""
        for name in ("charges", "Q", "glsm"):
            v = getattr(self.period, name, None)
            if v is not None:
                return [tuple(int(x) for x in r) for r in v]
        if self.glsm is not None:
            return [tuple(int(x) for x in r) for r in self.glsm]
        return None

    @property
    def negative(self) -> tuple:
        return tuple(getattr(self.period, "negative", (0,)))

    def mori_monomials(self, mori_rays, degree: int = 1) -> frozenset:
        """z-exponents of Mori degree <= `degree`: 0 and the sums of up to `degree`
        coefficient vectors of the given Mori rays (relation vectors or coefficient
        vectors w.r.t. the charge rows).  Use as the `zdeg` of search()/Ansatz to test
        'degree 1 in the Mori generators' instead of a z-degree bound."""
        Q = self.charges
        vecs = []
        for r in mori_rays:
            r = tuple(int(x) for x in r)
            m = r if len(r) == self.h else _lattice_coordinates(Q, r)
            if m is None or min(m) < 0:
                raise ValueError(f"Mori ray {r} is not a nonnegative integer combination "
                                 f"of the charge rows (is this a MUM basis?)")
            vecs.append(tuple(m))
        out = {(0,) * self.h}
        layer = {(0,) * self.h}
        for _ in range(degree):
            layer = {_add(e, m) for e in layer for m in vecs}
            out |= layer
        return frozenset(out)

    def seed_gkz(self, relations=None, certify: bool = True,
                 check_contained: bool = True) -> list:
        """Add the GKZ box operators (of the charge rows, or of `relations`) as
        generators before searching: everything they generate is then gauged away and
        the searches only look for HKTY's "supplement".  With certify=True each box
        operator is first proven to annihilate the period.

        check_contained=True skips a box operator that already lies in the polynomial
        span of the products of the seeds before it (a membership test in
        V(order, z-degree), which for high-order boxes is by far the most expensive part
        of seeding: 175 of 200 s on the five-ray example).  It only keeps the polynomial
        generating set free of redundancy; over C(z) it is not needed -- a CzBasis
        decides redundancy for the basis, and a redundant seed only adds rows to the
        gauge table -- so solve() passes False."""
        Q = self.charges
        if Q is None:
            raise ValueError("no charge matrix available")
        ops = gkz_operators(Q, relations, term_order=self.term_order, negative=self.negative)
        added = []
        for op in ops:
            if certify and not self.certify(op).ok:
                raise ValueError(f"box operator does not annihilate the period: {op}")
            if not check_contained or not self.contains(op):
                added.append(self.add(op))
        self._tables.clear()
        return added

    def add(self, op: PFOperator, verify_degree: int | None = None) -> PFOperator:
        """Append a known operator (e.g. from the literature), normalized."""
        op = op.with_order(self.term_order).normalized()
        if verify_degree is not None:
            for M in range(verify_degree + 1):
                if self.residual(op, M):
                    raise ValueError(f"operator does not annihilate w0 at |N| = {M}")
        self._gens.append(op)
        self._tables.clear()
        return op

    def remove(self, i: int) -> PFOperator:
        """Drop generator i (the gauge tables are rebuilt lazily)."""
        self._thetamul.clear()
        self._tables.clear()
        return self._gens.pop(i)

    def _series_at(self, m):
        """Cache slot {b: m^b c(m)} for the support point m, or None if c(m) = 0."""
        S = self._S.get(m, False)
        if S is False:
            S = {} if self._pv(m) != 0 else None
            self._S[m] = S
        return S

    def _theta_value(self, m, b, S) -> fmpz:
        """[z^m] theta^b w0 = m^b c(m), stored in the slot S of m."""
        v = S.get(b)
        if v is None:
            w = 1
            for mi, bi in zip(m, b):
                if bi:
                    w *= mi ** bi
            v = S[b] = self._pv(m) * w if w else _ZERO
        return v

    @staticmethod
    def _group(cols) -> list:
        """[(a, [(column index, b), ...]), ...]: columns grouped by z-exponent."""
        g = {}
        for idx, (a, b) in enumerate(cols):
            g.setdefault(a, []).append((idx, b))
        return list(g.items())

    def _row(self, N, groups, n):
        """Row N of the constraint matrix for the grouped columns: entry (a, b) is
        (N-a)^b c(N-a); denominators cleared, content divided out; None if zero."""
        row, nonzero = [_ZERO] * n, False
        dens = {}
        for a, entries in groups:
            m = tuple(x - y for x, y in zip(N, a))
            if min(m) < 0:
                continue
            S = self._series_at(m)
            if S is None:
                continue
            hit = False
            for idx, b in entries:
                v = S.get(b)
                if v is None:
                    v = self._theta_value(m, b, S)
                if v != 0:
                    row[idx] = v
                    nonzero = hit = True
            if hit and self._pv.rational:
                q = self._pv.den(m)
                if q != 1:
                    dens[a] = q
        if not nonzero:
            return None
        if dens:
            L = _ONE
            for q in dens.values():
                L = L * q // L.gcd(q)
            for a, entries in groups:
                f = L // dens.get(a, _ONE)
                if f != 1:
                    for idx, _ in entries:
                        if row[idx] != 0:
                            row[idx] = row[idx] * f
        g = _content(row)
        return [x // g for x in row] if g > 1 else row

    def _layer(self, M, groups, n) -> list:
        """Constraint rows [z^N] L w0 = 0 for all |N| = M (zero rows dropped).  Only
        N = m + a with m in the support and a a z-exponent of the columns can be
        nonzero, so those are the only N visited."""
        self._pv.ensure(M)
        cand = set()
        for a, _ in groups:
            d = M - sum(a)
            if d >= 0:
                for m in self._pv.support_layer(d):
                    cand.add(tuple(x + y for x, y in zip(m, a)))
        rows = []
        for N in sorted(cand):
            r = self._row(N, groups, n)
            if r is not None:
                rows.append(r)
        return rows

    def matrix(self, cols, degree: int) -> tuple:
        """The constraint matrix for the monomials `cols` with all rows |N| <= degree:
        (fmpz_mat, [N per row]).  This is what search() solves; exposed for re-use."""
        cols = list(cols)
        groups = self._group(cols)
        rows, labels = [], []
        for M in range(degree + 1):
            self._pv.ensure(M)
            cand = set()
            for a, _ in groups:
                d = M - sum(a)
                if d >= 0:
                    for m in self._pv.support_layer(d):
                        cand.add(_add(m, a))
            for N in sorted(cand):
                r = self._row(N, groups, len(cols))
                if r is not None:
                    rows.append(r)
                    labels.append(N)
        A = fmpz_mat(len(rows), len(cols), [x for r in rows for x in r])
        return A, labels

    def residual(self, op: PFOperator, degree: int) -> dict:
        """Nonzero coefficients {N: [z^N] op w0} over |N| = degree (numerators scaled
        by the common denominator of the row when the period is rational)."""
        self._pv.ensure(degree)
        groups = [(a, [(b, v) for b, v in P.items()]) for a, P in op.by_z().items()]
        cand = set()
        for a, _ in groups:
            d = degree - sum(a)
            if d >= 0:
                for m in self._pv.support_layer(d):
                    cand.add(_add(m, a))
        out = {}
        for N in sorted(cand):
            terms = []
            for a, P in groups:
                m = tuple(x - y for x, y in zip(N, a))
                if min(m) < 0:
                    continue
                S = self._series_at(m)
                if S is None:
                    continue
                t = _ZERO
                for b, v in P:
                    w = S.get(b)
                    if w is None:
                        w = self._theta_value(m, b, S)
                    if w != 0:
                        t += v * w
                if t != 0:
                    terms.append((t, self._pv.den(m) if self._pv.rational else _ONE))
            if not terms:
                continue
            if all(q == 1 for _, q in terms):
                s = sum((t for t, _ in terms), _ZERO)
            else:
                L = _ONE
                for _, q in terms:
                    L = L * q // L.gcd(q)
                s = sum((t * (L // q) for t, q in terms), _ZERO)
            if s != 0:
                out[N] = s
        return out

    def unisolvent_depth(self, k: int, cap: int = 2000) -> int:
        """Smallest M such that no nonzero polynomial of degree <= k vanishes on
        {m in supp(c) : |m| <= M}.

        Below this depth an operator z^a P(theta) with P vanishing on the shallow part of
        the support passes every row -- e.g. theta_3(theta_3 - 1) for X24(1,1,2,8,12),
        whose support n1 >= 2 n2 >= 4 n3 has n3 <= 1 for all |n| <= 13.  The search never
        stops below max|a| + unisolvent_depth(order).  Thin supports (MUM charts of
        non-unimodular models) push this depth into the hundreds; the support is then
        enumerated from the cone, not by testing every exponent."""
        if k in self._uni:
            return self._uni[k]
        mons = exponents_upto(self.h, k)
        rows, M, rank = [], 0, 0
        while True:
            new = []
            for m in self._pv.support_layer(M):
                row = {}
                for b in mons:
                    w = 1
                    for mi, bi in zip(m, b):
                        w *= mi ** bi
                    if w:
                        row[b] = fmpz(w)
                new.append(row)
            if new:
                rows.extend(new)
                rank = _dense(rows, mons).rank()
                if rank == len(mons):
                    break
            if M >= cap:
                pts = [m for d in range(min(cap, 12) + 1) for m in self._pv.support_layer(d)]
                raise ValueError(
                    f"the support of c(n) is degenerate: no nonzero polynomial of degree "
                    f"{k} is ruled out by the first {cap} layers (support up to |n| <= 12: "
                    f"{pts[:12]}{'...' if len(pts) > 12 else ''}).  A support inside a "
                    f"hyperplane usually means the charge matrix is laid out wrongly "
                    f"(origin column / not a MUM or effective basis), see GLSMPeriod.")
            M += 1
        self._uni[k] = M
        return M

    def _theta_multiple(self, gi, d) -> PFOperator:
        key = (gi, d)
        T = self._thetamul.get(key)
        if T is None:
            if not any(d):
                T = self._gens[gi]
            else:
                i = next(j for j, x in enumerate(d) if x)
                T = self._theta_multiple(gi, d[:i] + (d[i] - 1,) + d[i + 1:]).theta_mul(i)
            self._thetamul[key] = T
        return T

    def _products(self, V: Ansatz, exclude=(), gens=None) -> list:
        """All z^c theta^d g (as dicts) lying entirely inside V."""
        rows = []
        thetas, zs = V.theta_exponents(), V.z_exponents()
        gens = self._gens if gens is None else list(gens)
        for gi, g in enumerate(gens):
            if gi in exclude:
                continue
            for d in thetas:
                if isinstance(V.order, int):
                    if g.order + sum(d) > V.order:
                        continue
                elif not _within(_add(g.multi_order, d), V.order):
                    continue
                T = self._theta_multiple(gi, d) if gens is self._gens else (g.theta_power_mul(d) if any(d) else g)
                for c in zs:
                    if not self._product_fits(g, c, d, V):
                        continue
                    rows.append({(_add(a, c), b): v for (a, b), v in T._t.items()})
        return rows

    def _product_fits(self, g, c, d, V: Ansatz) -> bool:
        """Does z^c theta^d g lie entirely inside V?  (theta^d g has theta-exponents
        b + d' with d' <= d and the z-support of g; z^c just shifts z-exponents.)"""
        if isinstance(V.order, int):
            if g.order + sum(d) > V.order:
                return False
        elif not _within(_add(g.multi_order, d), V.order):
            return False
        if isinstance(V.zdeg, int):
            return g.z_degree + sum(c) <= V.zdeg
        if isinstance(V.zdeg, frozenset):
            if not all(_add(a, c) in V.zdeg for a in g._shape_()[1]):
                return False
            low = getattr(V.zdeg, "low", None)
            if low:                       # r3.10m.1: low monomials take theta-order <= order - 1
                lo = V.order - 1 - sum(d)
                for a, s in g._zorders_().items():
                    if s > lo and _add(a, c) in low:
                        return False
            return True
        return _within(_add(g.z_multidegree, c), V.zdeg)

    def _new_table(self, order) -> "_GaugeTable":
        """An empty gauge table of this ideal's kind (the multimodular backend's is mod p)."""
        return _GaugeTable(order, self.term_order)

    def _table(self, order) -> "_GaugeTable":
        """The gauge table for this order bound, grown to the current generators and
        every z-degree searched so far at this order."""
        T = self._tables.get(order)
        if T is None:
            T = self._tables[order] = self._new_table(order)
        return T

    def _search_table(self, V) -> "_GaugeTable":
        """The gauge table a search on V uses, grown to V's products: the order's own when V
        contains every set searched before at this order (the ladder's rungs are nested), else
        a table of V's own products, which leaves the order's table as it was.

        Why (r3.11.4).  The unknowns are V's monomials minus the leading monomials of the span
        of the products inside V.  Until r3.11.4 a search on a set V that does not contain the
        earlier ones (the hook's targeted sets, the box route's S) grew the order's table to the
        union and took its pivots: a pivot whose row leaves V gauged a column that no product
        inside V reduces, so an operator of V could be lost -- never a false one, every operator
        is certified, only completeness was at stake.  Measured on 55ba90d91e04 (4 Nov): its
        box's minimal S, 16 monomials, holds the missing operator after the Mori rung (12 of 336
        columns gauged, three operators found); after the table grew over the rest of the box
        (the known operators' products only, no search), 58 were gauged and none found -- how
        the box route missed it from the ladder's '+ graver' rung, while targeted_solve.py on
        the same S proved the class."""
        T = self._table(V.order)
        if T.zdeg is not None and not _box_contains(V.zdeg, T.zdeg):
            T = self._new_table(V.order)
        T.extend(self, V)
        return T

    def gauge_nodes(self, order=None) -> list:
        """[(leading monomial, kind, parent)] for the gauge table of `order` (default:
        the current order), biggest first.  kind is 'generator', 'product' (z^c theta^d g
        with its nominal leading monomial; parent = (index of g, c, d)) or 'S' (a
        leading monomial that is nobody's nominal one: an S-polynomial remainder)."""
        T = self._table(self.order if order is None else order)
        out = []
        for lm in self.term_order.sorted(T.piv, descending=True):
            par = T.parent[lm]
            if T.is_s_node[lm]:
                kind = "S"
            else:
                gi, c, d = par
                kind = "generator" if not any(c + d) else "product"
            out.append((lm, kind, par))
        return out

    # ---------------------------------------------------------------- searching
    def _kernel(self, cols, margin, max_row_degree, min_row_degree=None):
        """Annihilators of w0 supported on `cols`.

        Rows come in layers |N| = M: an initial block with at least as many nonzero rows
        as unknowns, then one layer at a time.  Let required = max|a| +
        unisolvent_depth(order).  Stop at M >= required + margin once the last `margin`
        layers added no condition.  Returns (n x r kernel matrix, last row degree,
        required)."""
        n = len(cols)
        groups = self._group(cols)
        zmax = max(sum(a) for a in dict(groups))
        required = zmax + self.unisolvent_depth(max(sum(b) for _, b in cols))
        if min_row_degree is not None:          # set by search_certified after a failure
            required = max(required, int(min_row_degree))
        rows, M = [], -1
        while True:
            M += 1
            rows.extend(self._layer(M, groups, n))
            if M >= zmax and (len(rows) >= n or M >= required):
                break
            if max_row_degree is not None and M >= max_row_degree:
                break
        if self.method == "modular" and _modular_backend() is not None:
            K, M = self._kernel_modular(rows, M, groups, n, margin, required, max_row_degree)
        else:
            K, M = self._kernel_exact(rows, M, groups, n, margin, required, max_row_degree)
        self.last_system = (cols, M)
        return K, M, required

    def _stop_warning(self, M, required, margin):
        warnings.warn(f"stopped at |N| = {M} (wanted {required} + {margin} with {margin} "
                      f"quiet layers); some operators may be spurious")

    def _kernel_exact(self, rows, M, groups, n, margin, required, max_row_degree):
        """Exact kernel of the initial block, refined layer by layer: K <- K ker(B K)."""
        K = _kernel_of_rows(rows, n)
        stable = 0
        while K.ncols() and (stable < margin or M < required + margin):
            if max_row_degree is not None and M >= max_row_degree:
                self._stop_warning(M, required, margin)
                break
            M += 1
            B = self._layer(M, groups, n)
            if B:
                C = fmpz_mat(len(B), n, [x for r in B for x in r]) * K
                if not _is_zero_mat(C):
                    K = _primitive_columns(K * _kernel_of_mat(C))
                    stable = 0
                    continue
            stable += 1
        return K, M

    def _kernel_modular(self, rows, M, groups, n, margin, required, max_row_degree):
        """Same stopping rule, but the layer-by-layer bookkeeping runs mod p = 2^61 - 1;
        the exact null space is computed once, on a maximal independent set of rows
        found mod p, and checked against every row.  A bad prime (rank drop mod p) is
        caught by the check and handled exactly."""
        mb = _modular_backend()
        tracker = mb.tracker(n)
        rank = tracker.add(rows)
        stable = 0
        while rank < n and (stable < margin or M < required + margin):
            if max_row_degree is not None and M >= max_row_degree:
                self._stop_warning(M, required, margin)
                break
            M += 1
            B = self._layer(M, groups, n)
            if B:
                rows.extend(B)
                r = tracker.add(B)
                if r > rank:
                    rank, stable = r, 0
                    continue
            stable += 1
        if rank >= n:
            return fmpz_mat(n, 0), M
        pivot_rows = mb.independent_rows(rows, n)
        K = _kernel_of_rows([rows[i] for i in pivot_rows], n)
        A = fmpz_mat(len(rows), n, [x for r in rows for x in r])
        if not _is_zero_mat(A * K):              # the prime lied: redo exactly
            K = _kernel_of_rows(rows, n)
        return K, M

    def _operators_from_kernel(self, K, cols) -> list:
        n = len(cols)
        vecs = [{cols[i]: K[i, j] for i in range(n) if K[i, j] != 0} for j in range(K.ncols())]
        return [PFOperator(row, h=self.h, term_order=self.term_order).normalized()
                for _, row in reversed(_rref_rows(vecs, self.term_order.key))]

    def search(self, order, zdeg, *, margin: int = 3, max_row_degree: int | None = None,
               min_row_degree: int | None = None, reduce_new: bool = True,
               verbose: bool = False) -> list:
        """Find the annihilators of w0 in V(order, zdeg) not spanned by products of the
        current generators; append them (reduced echelon, distinct leading monomials).

        Unknowns: monomials of V minus the leading monomials of span{z^c theta^d g in V}.
        With reduce_new (default) the new operators are also reduced against each
        other's multiples inside V, so no generator added at this step lies in the
        span of products (inside V) of the others -- 'minimal within the box'.
        """
        t0 = time.perf_counter()
        V = Ansatz(self.h, order, zdeg)
        key = self.term_order.key
        T = self._search_table(V)
        monos = sorted(V.monomials(), key=key)
        cols = [m for m in monos if m not in T.piv]
        step = SearchStep(V.order, V.zdeg, len(monos), len(monos) - len(cols), len(cols))
        step.own_gauge = T is not self._tables.get(V.order)
        new = []
        if cols:
            K, step.row_degree, step.row_degree_required = self._kernel(
                cols, margin, max_row_degree, min_row_degree)
            self.kernels[(V.order, V.zdeg)] = (cols, K)
            new = self._operators_from_kernel(K, cols)
        return self._accept(new, V, T, step, reduce_new, t0, verbose)

    def _accept(self, new, V, T, step, reduce_new, t0, verbose) -> list:
        """The end of a search: reduce the new operators against one another's products
        inside V, append them, let them gauge themselves, and log the step."""
        key = self.term_order.key
        if reduce_new:
            kept, dropped = [], []
            piv = dict(T.piv)            # echelon rows, grown incrementally below
            thetas, zs = V.theta_exponents(), V.z_exponents()
            for g in sorted(new, key=lambda g: key(g.leading_monomial)):
                if kept and not _reduce_by_pivots(g._t, piv, key):
                    dropped.append(g)
                    continue
                kept.append(g)
                for d in thetas:                     # products of g inside V
                    if not self._product_fits(g, (0,) * V.h, d, V):
                        continue
                    Td = g.theta_power_mul(d)
                    for c in zs:
                        if not self._product_fits(g, c, d, V):
                            continue
                        r = _reduce_by_pivots(Td.z_mul(c)._t, piv, key)
                        if r:
                            piv[max(r, key=key)] = r
            self._gens.extend(kept)
            if kept:
                T.extend(self, V)      # the new generators gauge themselves from now on
            step.box_redundant = len(dropped)
            new = kept
        else:
            self._gens.extend(new)
            if new:
                T.extend(self, V)
        self.order, self.deg = V.order, V.zdeg
        step.found = [g.leading_monomial for g in new]
        step.seconds = time.perf_counter() - t0
        self.steps.append(step)
        if verbose:
            print(step)
        return new

    def deepen_search(self, order, zdeg, depth: int, *, reduce_new: bool = True,
                      verbose: bool = False) -> list | None:
        """Continue the last search in V(order, zdeg) to rows of degree `depth`, starting
        from its stored kernel K and row degree M:  K <- K ker(B K)  for each further
        layer B, exactly as the exact kernel is refined inside a search.  The operators
        that search added must already have been removed from the generators (so the
        gauge table, rebuilt from the same generators, gives the same columns).

        Every annihilator of the deeper rows lies in the old kernel, so this finds the
        same operators as a fresh search to that depth, at the cost of the new layers
        times dim K instead of a new null space on all the columns -- for the Graver rung
        of THIN5, 22 kernel dimensions against about 2500 columns.  Returns None if the
        stored kernel cannot be used (then search again with min_row_degree)."""
        t0 = time.perf_counter()
        V = Ansatz(self.h, order, zdeg)
        stored = self.kernels.get((V.order, V.zdeg))
        prev = next((st for st in reversed(self.steps)
                     if st.order == V.order and st.zdeg == V.zdeg), None)
        if stored is None or prev is None or prev.row_degree is None or prev.row_degree < 0:
            return None
        cols, K = stored
        T = self._search_table(V)
        monos = sorted(V.monomials(), key=self.term_order.key)
        if [m for m in monos if m not in T.piv] != list(cols):
            return None                       # the gauge changed: the old kernel is stale
        groups, n, M = self._group(cols), len(cols), prev.row_degree
        while K.ncols() and M < depth:
            M += 1
            B = self._layer(M, groups, n)
            if B:
                C = fmpz_mat(len(B), n, [x for r in B for x in r]) * K
                if not _is_zero_mat(C):
                    K = _primitive_columns(K * _kernel_of_mat(C))
        self.kernels[(V.order, V.zdeg)] = (cols, K)
        step = SearchStep(V.order, V.zdeg, len(monos), len(monos) - len(cols), len(cols))
        step.row_degree, step.row_degree_required = M, depth
        step.own_gauge = T is not self._tables.get(V.order)
        new = self._operators_from_kernel(K, cols) if K.ncols() else []
        return self._accept(new, V, T, step, reduce_new, t0, verbose)

    _screen_false = False   # set by search_certified once a false operator has been seen
    last_uncertified = ()   # search_certified(basis=...): the operators it did not certify
    # Novelty-first (r3.8b).  While search_certified(basis=...) runs its search, a backend
    # may return operators known only modulo primes -- toricpf.multimodular with
    # mm.novelty_first keeps the C(z)-redundant ones modulo p1 p2, which is all the gauge and
    # the C(z)-counts read -- and search_certified passes everything it certifies or screens
    # through _make_exact first.  This backend's operators are exact: nothing to do.
    _deferred_ok = False

    def _make_exact(self, ops, new) -> list:
        """`ops` (operators of `new`, the current search's) made exact; a backend that kept
        some of them modulo primes replaces those, in `new` and in the generators."""
        return list(ops)

    def failure_depth(self, op: PFOperator, start: int = 0, cap: int = 4000) -> int | None:
        """The first |N| >= start with [z^N] op w0 != 0, or None if there is none below
        cap.  For an operator the certificate rejects such an N exists; this finds the
        shallowest one by scanning the support layer by layer (cheap on thin supports)."""
        for M in range(max(0, start), cap + 1):
            if self.residual(op, M):
                return M
        return None

    def search_certified(self, order, zdeg, *, margin: int = 3, max_rounds: int = 6,
                         verbose: bool = False, basis=None) -> list:
        """search(order, zdeg), then certify every operator found, to all orders; if any
        fails, find the depth of its first nonzero coefficient, remove the failures from
        the generators (they would poison the gauge table), and search again with rows
        past that depth.  Returns the operators found: all of them certified, proven
        annihilators -- or, with `basis`, only those that add a C(z)-direction.

        basis (a CzBasis, not modified): certify only the operators that add a
        C(z)-direction to it -- the smallest ones first (order, z-degree, terms), tried on
        a scratch copy -- and keep the others as generators without a certificate; they
        are in self.last_uncertified afterwards.  What the ladder gains: on a rung where
        order 2 is filled and order 3 is one direction short, a search returns dozens of
        polynomial operators that are new within the box but C(z)-redundant (the h11 = 4
        class 08a503fbf590 certified 113 operators for a basis of 9, 611 of its 1424 s),
        all of them needed only for the gauge.  What the proof keeps: an operator that is
        dependent at a random point modulo p on certified annihilators is a C(z)-combination
        of them with probability 1 - O(deg/p) (Schwartz-Zippel), hence an annihilator; it
        never enters a proven basis without a certificate (solve certifies anything it
        returns), and the one thing a false uncertified operator could do is gauge away a
        column of a later box -- a missed direction the C(z)-counts detect, never a wrong
        result.  With identity rows a false kernel element is itself a p^-1 event per row.

        Novelty-first (r3.8b, toricpf.multimodular with mm.novelty_first, which solve()
        sets by default since r3.8b.3): with `basis`, a null space that the first two primes
        do not settle is kept modulo p1 p2, and only the operators chosen for certification
        here are reconstructed (_make_exact) -- the C(z)-redundant ones, which carry the large
        coefficients, stay residues and serve only the gauge.  Once the screen below is on,
        every operator of a round is made exact first; a deepening reconstructs the whole
        stored kernel.  The certified operators, the gauge and every count are the same as
        without it; the uncertified operators are residues instead of exact.

        Why it is needed.  The search stops adding rows at max|a| + u_k, where u_k is the
        unisolvence depth for polynomials of degree k = the order.  That is exact for a
        single z-term; for an operator sum_a z^a P_a the identity it must satisfy also
        carries the ratios c(N)/c(N - a), whose degree adds to k, and on a thin support
        the extra degree can first be tested very deep.  Example: for the h11 = 5 model
        with points (1,0,0,0),(0,1,0,0),(0,0,1,0),(-1,0,-1,0),(-3,-3,-2,0),(0,0,0,1),
        (-4,-4,-3,-1), n_0 = k first occurs at |n| = 26k; the Graver rung returned four
        order-2 operators that vanish on every row the search used (to |n| ~ 65) and
        first fail at |N| = 82, where n_0 = 3 enters -- e.g. one of them requires
        (x+1)(x+2)(x+3) = 3(M_3+1)P(M), which holds exactly for M_0 in {0,1,2}."""
        rounds, min_deg, new, timing = [], None, None, []
        self.last_uncertified = []
        for r in range(max_rounds):
            if new is None:
                # with a basis, the search may leave the C(z)-redundant operators modulo
                # primes (novelty-first, r3.8b): only what is certified below is made exact
                self._deferred_ok = basis is not None
                try:
                    new = self.search(order, zdeg, margin=margin, min_row_degree=min_deg)
                finally:
                    self._deferred_ok = False
            step = self.steps[-1]
            start = max(step.row_degree or 0, 0)
            tm = {"rows": step.row_degree, "found": len(new),
                  ("search" if r == 0 else "deepen"): step.seconds}
            if self._screen_false:
                self._make_exact(new, new)          # the screen reads exact residuals
            # With a basis: the operators to certify are those that add a C(z)-direction,
            # smallest first, decided on a scratch copy; the rest only serve the gauge.
            # (Each round starts afresh: a redone round re-derives all of `new`.)
            if basis is not None:
                scratch = basis.copy()
                to_certify = [g for g in sorted(new, key=lambda g: (g.order, g.z_degree, len(g)))
                              if scratch.offer(g)]
                to_certify = self._make_exact(to_certify, new)
                skipped = [g for g in new if not any(g is c for c in to_certify)]
            else:
                to_certify, skipped = list(new), []
            # Adaptive screening.  A false operator shows itself cheaply -- a nonzero
            # coefficient a few dozen layers past the rows (|N| = 82 against rows to 59 for
            # THIN5), found by a residual scan in 0.1-0.8 s -- whereas proving it false with
            # the certificate costs 12-16 s, since the first region already fails slowly.
            # But for a TRUE operator the scan is pure overhead (~0.5 s, where a passing
            # certificate is often 0.2 s).  So certify first, and switch the screen on for
            # the rest of the run only once this model has produced a false operator.
            #
            # And never certify in a round that is going to be redone: once any operator of
            # a round is false, the whole round is taken back and re-derived from a deeper
            # kernel, so its true operators would be certified twice (for THIN5's three long
            # operators that is ~25 s per pass).  With the screen on, every operator of the
            # round is screened first and certification starts only if all pass.
            screen = start + 30         # THIN5's false operators fail 18-23 layers out
            bad, depths = [], []
            t0 = time.perf_counter()
            if self._screen_false:
                for g in new:
                    d = self.failure_depth(g, start, cap=screen)
                    if d is not None:
                        bad.append(g)
                        depths.append(d)
            tm["screen"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            if not bad:
                for i, g in enumerate(to_certify):
                    if self.certify(g, stop_on_failure=True).ok:
                        continue
                    self._screen_false = True
                    d = self.failure_depth(g, start, cap=4000)
                    bad.append(g)
                    depths.append(d)
                    # the round will be redone: screen the rest instead of certifying them
                    for g2 in to_certify[i + 1:]:
                        d2 = self.failure_depth(g2, start, cap=screen)
                        if d2 is not None:
                            bad.append(g2)
                            depths.append(d2)
                    break
            tm["certify"] = time.perf_counter() - t0
            tm["false"] = len(bad)
            tm["certified"] = len(to_certify)
            tm["uncertified"] = len(skipped)
            timing.append(tm)
            rounds.append((step.row_degree, len(new), len(bad)))
            if not bad:
                self.last_uncertified = skipped
                if verbose and basis is not None and skipped:
                    print(f"    order {order}: {len(to_certify)} of {len(new)} operators add a "
                          f"C(z)-direction and are certified; {len(skipped)} kept for the "
                          f"gauge without a certificate")
                if verbose and r > 0:
                    print(f"    order {order}: " + "; ".join(
                        f"rows {t['rows']}: {t['found']} found, {t['false']} false "
                        f"[{'search' if 'search' in t else 'deepen'} "
                        f"{t.get('search', t.get('deepen', 0)):.1f}s, screen {t['screen']:.1f}s, "
                        f"certify {t['certify']:.1f}s]" for t in timing))
                break
            known = [d for d in depths if d is not None]
            if not known:
                raise RuntimeError(
                    f"search at order {order}: {len(bad)} operator(s) fail the all-orders "
                    f"certificate but no nonzero coefficient was found below |N| = 4000")
            min_deg = max(known) + margin
            # take back everything this round added (good and bad: the good ones may have
            # been reduced against the bad), then continue the same kernel to the new depth
            for g in new:
                for i in range(len(self._gens) - 1, -1, -1):
                    if self._gens[i] is g:
                        self.remove(i)
                        break
            if verbose:
                print(f"    order {order}: {len(bad)} of {len(new)} operators fail "
                      f"certification (rows to {start}); first failure at |N| = "
                      f"{max(known)}, continuing the kernel to rows {min_deg}")
            new = self.deepen_search(order, zdeg, min_deg)   # None -> fresh search above
        else:
            raise RuntimeError(f"search at order {order}: operators still failing "
                               f"certification after {max_rounds} deepenings: {rounds}")
        self.last_certified_timing = timing
        self.last_certified_search = rounds
        return new

    def build(self, max_order: int, max_zdeg: int, *, min_order: int = 2,
              verbose: bool = False, **kw) -> "PFIdeal":
        """Order by order (k = min_order..max_order), degree by degree (D = 0..max_zdeg)
        within each order; continues from the current state when called again."""
        for k in range(min_order, max_order + 1):
            for D in range(max_zdeg + 1):
                if (k, D) in self.kernels or any(s.order == k and s.zdeg == D for s in self.steps):
                    continue
                self.search(k, D, verbose=verbose, **kw)
        return self

    def annihilators(self, order, zdeg, *, margin: int = 3, max_row_degree=None) -> list:
        """Reduced basis of ALL annihilators of w0 in V(order, zdeg), no gauging, not
        added -- for cross-checks."""
        V = Ansatz(self.h, order, zdeg)
        cols = sorted(V.monomials(), key=self.term_order.key)
        K, _, _ = self._kernel(cols, margin, max_row_degree)
        return self._operators_from_kernel(K, cols)

    # ---------------------------------------------------------------- membership
    def contains(self, op: PFOperator, *, extra_order: int = 0, extra_zdeg: int = 0,
                 exclude=(), gens=None) -> bool:
        """True if op lies in span{z^c theta^d g} inside V(order(op) + extra_order,
        zdeg(op) + extra_zdeg).  True is a proof of membership; False only means 'not
        within this box'."""
        if op.is_zero():
            return True
        V = Ansatz(self.h, op.order + extra_order, op.z_degree + extra_zdeg)
        r0, r1 = _rank_rows(self._products(V, exclude=exclude, gens=gens), dict(op._t))
        return r1 == r0

    def _multiplier_rows(self, gens, zset, dmax) -> list:
        """Rows z^c theta^d g for c in zset, |d| <= dmax, g in gens (no box restriction)."""
        rows = []
        thetas = exponents_upto(self.h, dmax)
        for g in gens:
            for d in thetas:
                T = g if not any(d) else g.theta_power_mul(d)
                for c in zset:
                    rows.append({(_add(a, c), b): v for (a, b), v in T._t.items()})
        return rows

    def in_span(self, op: PFOperator, gens, *, zset=None, extra_order: int = 1) -> bool:
        """Is op a combination sum f_g(z, theta) g with multipliers z^c theta^d, c in
        `zset` (default: 0 and the z-monomials of op and of the gens, summed pairwise),
        |d| <= extra_order?  True is a proof; False is only 'not with these multipliers'."""
        if op.is_zero():
            return True
        gens = list(gens)
        if zset is None:
            base = {(0,) * self.h} | {a for g in gens for a, _ in g.support} | {a for a, _ in op.support}
            zset = {_add(x, y) for x in base for y in base} | base
        rows = self._multiplier_rows(gens, sorted(zset), extra_order)
        r0, r1 = _rank_rows(rows, dict(op._t))
        return r1 == r0

    def redundant(self, *, extra_order: int = 0, extra_zdeg: int = 1) -> list:
        """Indices of generators implied by the others within the enlarged box."""
        return [i for i, g in enumerate(self._gens)
                if self.contains(g, extra_order=extra_order, extra_zdeg=extra_zdeg,
                                 exclude={i})]

    # ---------------------------------------------------------------- charts
    def change_chart(self, charges_new, *, period=None, period_class=None,
                     strip: bool = True) -> "PFIdeal":
        """The same generators in the coordinates of another charge matrix of the same
        relation lattice (e.g. the MUM chart from mum_setup after a computation in a
        dense chart).  The new period object is built from `charges_new` unless given.
        The generators are transformed (PFOperator.change_chart), stripped of monomial
        content and normalized; the gauge tables start empty.  Over C(z) nothing
        changes; follow with saturate() to complete the polynomial generating set in
        the new chart."""
        Q_old = self.charges
        if Q_old is None:
            raise ValueError("no charge matrix on the current period object")
        Q_new = [tuple(int(x) for x in r) for r in charges_new]
        if any(sum(r) for r in Q_new):
            Q_new = [(-sum(r),) + r for r in Q_new]
        N = chart_change_matrix(Q_old, Q_new)
        if period is None:
            if period_class is None:
                period_class = GLSMPeriod
            period = (period_class(Q_new, negative=self.negative) if period_class is GLSMPeriod
                      else period_class(Q_new))          # a complete intersection stays one
        J = PFIdeal(period, term_order=self.term_order, method=self.method, cy=self.cy)
        J.setup = dict(self.setup, chart_change=N, charges_from=Q_old)
        if self.setup.get("kappa") is not None:
            J.setup["kappa"] = kappa_change_chart(self.setup["kappa"], N)
        for g in self._gens:
            op = g.change_chart(N)
            if strip:
                op = op.strip_content()
            J._gens.append(op.normalized())
        return J

    def saturate(self, *, mode: str = "initial", extra_order: int = 1, zdeg: int = 0,
                 coordinates=None, max_rounds: int = 6, check_extra_order: int = 1,
                 check_extra_zdeg: int = 1, max_deg: int = 4, verbose: bool = False) -> list:
        """Enlarge the generating set towards the Weyl closure (W G : z_1 ... z_h)^infty.

        For each coordinate z_b, the integer combinations of the multiples z^c theta^d g
        (|d| <= extra_order, |c| <= zdeg) that are divisible by z_b are found by an exact
        null-space computation; the quotients (with all monomial content removed) are
        annihilators.  mode='initial' (default) adds a quotient only when one of the
        homogeneous components of its z^0 part is not yet in the ideal of initial forms
        of the current generators: the minimal completion the indicial ideal needs, and
        cheap.  mode='full' adds every quotient not already in the span of the multiples
        z^c theta^d g of the current generators with |c| <= check_extra_zdeg,
        |d| <= check_extra_order (in_span): a step towards the saturated polynomial
        ideal (Lemma 'Weyl closure' of the note), which can add many large operators.
        Smallest z-degree first in both modes.
        Rounds repeat until nothing new appears.  Returns the added operators.

        This is what produces, in a MUM chart reached by change_chart, the initial forms
        that the original chart could not see (they live behind a monomial factor
        there): e.g. for X_30 in P(1,2,2,10,15) the combination g_7 - 6 g_6 of two
        order-3 generators found in the LLL chart is divisible by z_2 in the MUM chart,
        and the quotient carries the missing cubic of the indicial ideal, taking the
        Hilbert function from (1,4,4,2,1) to (1,4,4,1,0).
        """
        added_all = []
        coords = list(range(self.h)) if coordinates is None else list(coordinates)
        key = self.term_order.key
        thetas = exponents_upto(self.h, extra_order)
        zs = exponents_upto(self.h, zdeg)
        zset = exponents_upto(self.h, check_extra_zdeg)
        for _round in range(max_rounds):
            if not self._gens:
                break
            prods = []
            for g in self._gens:
                for d in thetas:
                    T = g.theta_power_mul(d) if any(d) else g
                    for c in zs:
                        prods.append({(_add(a, c), bb): v for (a, bb), v in T._t.items()})
            cands = []
            for b in coords:
                monos0 = sorted({m for P in prods for m in P if m[0][b] == 0}, key=key)
                if not monos0:
                    continue
                idx = {m: i for i, m in enumerate(monos0)}
                rows = [[_ZERO] * len(prods) for _ in monos0]
                for k, P in enumerate(prods):
                    for m, v in P.items():
                        if m[0][b] == 0:
                            rows[idx[m]][k] = v
                K = _kernel_of_rows(rows, len(prods))
                for j in range(K.ncols()):
                    op = {}
                    for k, P in enumerate(prods):
                        x = K[k, j]
                        if x == 0:
                            continue
                        for m, v in P.items():
                            op[m] = op.get(m, _ZERO) + x * v
                    op = {m: v for m, v in op.items() if v != 0}
                    if op:
                        cands.append((b, PFOperator(op, h=self.h, term_order=self.term_order)
                                      .strip_content().normalized()))
            seen, reduced = set(), []
            for b, op in cands:
                if op not in seen:
                    seen.add(op)
                    reduced.append((b, op))
            added, I0_cache = [], None
            for b, op in sorted(reduced, key=lambda t: (t[1].z_degree, len(t[1]))):
                if op in self._gens:
                    continue
                if mode == "initial":
                    z0 = op.indicial()
                    if not z0:
                        continue
                    if I0_cache is None:          # recomputed only after an acceptance
                        I0_cache = self.indicial_ideal(max_deg)
                    I0 = I0_cache
                    novel = False
                    by_deg = {}
                    for bb, c in z0.items():
                        by_deg.setdefault(sum(bb), {})[bb] = c
                    for dd, P in by_deg.items():
                        if dd > max_deg:
                            continue
                        r0, r1 = _rank_rows(I0[dd], {bb: _fz(c) for bb, c in P.items()})
                        if r1 != r0:
                            novel = True
                            break
                    if not novel:
                        continue
                elif self.in_span(op, self._gens, zset=zset, extra_order=check_extra_order):
                    continue
                self._gens.append(op)
                added.append(op)
                I0_cache = None                   # the initial ideal just grew
                if verbose:
                    print(f"saturate: z{b} | combination -> new order-{op.order} operator, "
                          f"zdeg {op.z_degree}, z^0 part {'present' if op.indicial() else 'absent'}")
            if not added:
                break
            added_all.extend(added)
        if added_all:
            self._tables.clear()
            self._thetamul.clear()
        return added_all

    def complete_initial_forms(self, *, zdeg=None, max_order: int = 5,
                               boxes=((0, 1), (1, 1), (1, 2), (2, 2)), rounds: int = 3,
                               check_rank: bool = True, verbose: bool = False) -> dict:
        """Bring the ideal of initial forms at z = 0 up to (1, h, h, 1, 0), once the
        C(z)-ideal is already complete.

        This is the second half of the job and a different problem from the first.  Over
        C(z) no generator of order >= 4 is ever needed (Corollary 'cz'), so the search for
        the ideal itself stops at order 3; but the POLYNOMIAL ideal generated by what that
        search returns need not be saturated, and the initial forms it is missing can sit
        on operators of order 4 or 5.  Two ways to reach them, alternated here until the
        Hilbert function closes:

          A. the z-adic completion with an escalating multiplier box (`boxes`).  Emptiness
             is not monotone in the box: on the five-ray example (0, 1) and (1, 1) are both
             empty while (1, 2) produces the operator that closes it, so an empty box is
             no reason to stop.
          B. a search at the next order in the same z-monomial set, which finds such an
             operator directly and with its own annihilation certificate.

        On the five-ray example in the Mori-and-Markov ansatz this takes the Hilbert
        function from (1,4,4,2,0) to (1,4,4,1,0); the operator it needs has order 4, and
        theta_1 times it is one of the order-5 GKZ box operators -- HKTY's factorization,
        reached automatically.

        With check_rank (default) the rank bound is verified first: if it is not 2h+2 the
        deficiency is a missing operator rather than a missing representative, and no
        amount of completion will fix it (see the remark on saturation and C(z)), so a
        warning is issued -- the work is still done, being cheap and harmless.

        Returns {'hilbert', 'complete', 'rank_bound', 'log'}, log a list of
        ('saturate', (zdeg, extra_order), n_added, hilbert) and
        ('search', order, n_new, hilbert) entries."""
        h = self.h
        want = [1, h, h, 1, 0]
        log = []
        bound = self.holonomic_rank_bound()[0] if check_rank else None
        if check_rank and (bound is None or bound > 2 * h + 2):
            warnings.warn(f"the rank bound is {bound}, not {2 * h + 2}: the C(z)-ideal is not "
                          f"proven complete, so operators are probably missing and completing "
                          f"the initial forms cannot fix that -- widen the ansatz instead")
        zs = self.deg if zdeg is None else zdeg
        searched = {s.order for s in self.steps if zs is not None and s.zdeg == zs}
        next_order = (max(searched) + 1) if searched else 4
        for _ in range(rounds):
            if self.hilbert_function() == want:
                break
            progressed = False
            for zd, eo in boxes:                                    # A
                if self.hilbert_function() == want:
                    break
                added = self.saturate(zdeg=zd, extra_order=eo, verbose=verbose)
                log.append(("saturate", (zd, eo), len(added), self.hilbert_function()))
                if verbose:
                    print(f"  completion: saturate(zdeg={zd}, extra_order={eo}) +{len(added)}"
                          f" -> Hilbert {self.hilbert_function()}")
                if added:
                    progressed = True
            if self.hilbert_function() == want:
                break
            if zs is not None and next_order <= max_order:          # B
                new = self.search(next_order, zs)
                log.append(("search", next_order, len(new), self.hilbert_function()))
                if verbose:
                    print(f"  completion: search(order {next_order}) +{len(new)}"
                          f" -> Hilbert {self.hilbert_function()}")
                next_order += 1
                if new:
                    progressed = True
            elif not progressed:
                break
        H = self.hilbert_function()
        return {"hilbert": H, "complete": H == want, "rank_bound": bound, "log": log}

    # ---------------------------------------------------------------- indicial ideal
    def indicial_ideal(self, max_deg: int = 4) -> dict:
        """{d: reduced basis of I0_d} for the ideal of C[theta] generated by the
        homogeneous components of the z^0 parts of the generators."""
        h, tkey = self.h, self.term_order.theta_key
        comps = []
        for g in self._gens:
            by_deg = {}
            for b, c in g.indicial().items():
                by_deg.setdefault(sum(b), {})[b] = c
            comps.extend(by_deg.items())
        out = {}
        for d in range(max_deg + 1):
            rows = [{_add(b, m): c for b, c in P.items()}
                    for e, P in comps if e <= d for m in exponents_of_degree(h, d - e)]
            out[d] = [row for _, row in _rref_rows(rows, tkey)]
        return out

    def hilbert_function(self, max_deg: int = 4) -> list:
        """dim (C[theta]/I0)_d for d = 0..max_deg; (1, h, h, 1, 0) at a MUM point.
        For a generating set G of annihilators the z^0-part ideal is contained in the
        true initial ideal, so this is >= the true Hilbert function componentwise:
        anything bigger than (1,h,h,1,0) means 'initial forms missing' (widen the
        ansatz / saturate) or 'z = 0 is not a MUM point' (wrong chart)."""
        I0 = self.indicial_ideal(max_deg)
        return [comb(d + self.h - 1, self.h - 1) - len(I0[d]) for d in range(max_deg + 1)]

    def check_indicial(self, kappa, max_deg: int = 4) -> dict:
        """Compare the z^0 parts with the indicial ideal predicted by the intersection
        ring of X: I0 = ker(C[theta] -> H^{2*}(X)), theta_a -> J_a, for the triple
        intersection numbers kappa[(a,b,c)] = J_a.J_b.J_c of the basis dual to the chart
        rows (kappa_in_chart converts CYTools' numbers).  Returns a dict with the
        predicted and found Hilbert functions, whether every generator's z^0 part lies
        in I0 (it must, in a MUM chart) and the number of quadrics / cubics of I0
        missing from the span of the generators' initial forms."""
        h = self.h
        pred = indicial_from_kappa(kappa, h, max_deg)
        found = self.indicial_ideal(max_deg)
        in_I0 = []
        for g in self._gens:
            ok = True
            by_deg = {}
            for b, c in g.indicial().items():
                by_deg.setdefault(sum(b), {})[b] = c
            for d, P in by_deg.items():
                if d > max_deg:
                    continue
                r0, r1 = _rank_rows(pred[d], {b: _fz(c) for b, c in P.items()})
                if r1 != r0:
                    ok = False
            in_I0.append(ok)
        missing = {d: len(pred[d]) - len(found[d]) for d in range(max_deg + 1)}
        HF_pred = [comb(d + h - 1, h - 1) - len(pred[d]) for d in range(max_deg + 1)]
        HF_found = [comb(d + h - 1, h - 1) - len(found[d]) for d in range(max_deg + 1)]
        return {"predicted_hilbert": HF_pred, "found_hilbert": HF_found,
                "z0_parts_in_I0": in_I0, "missing": missing,
                "complete": HF_pred == HF_found and all(in_I0)}

    # ---------------------------------------------------------------- counts over C(z)
    #
    # Over the rational Weyl algebra C(z)<theta> the order filtration F_k (operators of
    # order <= k) is a C(z)-vector space of dimension C(h+k, k), and I_PF ∩ F_k is the
    # kernel of L -> L.Omega into H^3 ⊗ C(z).  Griffiths transversality puts the span of
    # {theta^b Omega : |b| <= k} inside F^{3-k} H^3 (dimensions 1, h+1, 2h+1, 2h+2), and
    # at a MUM point the span is all of it, so
    #       dim_{C(z)} (I_PF ∩ F_k) = C(h+k, k) - (1, h+1, 2h+1, 2h+2)_k   (k = 0..3),
    #                               = C(h+k, k) - (2h+2)                    (k >= 3).
    # The dimensions are computed by evaluating the polynomial coefficients at random
    # points mod p: the rank at a point is <= the generic rank, so a rank that reaches
    # the predicted value is a proof, a smaller one only probable.

    @staticmethod
    def cz_predicted(h: int, k: int) -> int:
        """dim_{C(z)} (I_PF ∩ F_k) predicted at a MUM point."""
        return comb(h + k, k) - min(2 * h + 2, (1, h + 1, 2 * h + 1, 2 * h + 2)[min(k, 3)])

    def _cz_vectors(self, ops, kmax: int, point, p: int) -> list:
        """For each (op, d) with order(op) + |d| <= kmax: the coefficient vector of
        theta^d op in the theta-monomial basis of F_kmax, polynomial coefficients
        evaluated at z = point mod p.  Returns [(op, d, {theta-exponent: value})]."""
        h = self.h
        pt = [int(x) % p for x in point]
        out = []
        for g in ops:
            if g.order > kmax:
                continue
            for d in exponents_upto(h, kmax - g.order):
                gd = g.theta_power_mul(d) if any(d) else g
                vec = {}
                for (a, b), c in gd._t.items():
                    v = int(c) % p
                    for i, ai in enumerate(a):
                        if ai:
                            v = v * pow(pt[i], ai, p) % p
                    vec[b] = (vec.get(b, 0) + v) % p
                out.append((g, d, {b: v for b, v in vec.items() if v}))
        return out

    @staticmethod
    def _rank_mod(vectors, p: int, piv=None) -> tuple:
        """rank of sparse vectors mod p (incremental echelon); returns (rank, pivots)."""
        piv = {} if piv is None else piv
        r = 0
        for vec in vectors:
            t = dict(vec)
            while t:
                m = max(t)
                if m in piv:
                    c, pr = t[m], piv[m]
                    for k, v in pr.items():
                        t[k] = (t.get(k, 0) - c * v) % p
                    t = {k: v for k, v in t.items() if v}
                else:
                    inv = pow(t[m], p - 2, p)
                    piv[m] = {k: v * inv % p for k, v in t.items()}
                    r += 1
                    break
        return r, piv

    @staticmethod
    def _rank_of(vectors, p: int) -> int:
        """rank of sparse vectors mod p -- _rank_mod(vectors, p)[0] -- by FLINT: one nmod_mat
        on the columns the vectors use, instead of _rank_mod's elimination in Python dicts
        (r3.9).  For the batch ranks that need no pivots: the rank bound (every rung of a
        class whose order 2 is filled before S_3), cz_dimensions, compare_cz, dim_F1."""
        rows = [v for v in vectors if v]
        if not rows:
            return 0
        cols = sorted({m for v in rows for m in v})
        at = {m: j for j, m in enumerate(cols)}
        n = len(cols)
        flat = [0] * (len(rows) * n)
        for i, v in enumerate(rows):
            o = i * n
            for m, x in v.items():
                flat[o + at[m]] = int(x) % p
        return int(nmod_mat(len(rows), n, flat, p).rank())

    @staticmethod
    def _random_points(h, trials, seed):
        import random
        rng = random.Random(seed)
        return [[rng.randrange(2, _P61 - 1) for _ in range(h)] for _ in range(trials)]

    def cz_dimensions(self, kmax: int = 3, trials: int = 2, seed: int = 1, ops=None) -> list:
        """[(k, found, predicted)] for k = 2..kmax: THREE-tuples, the first entry being the
        order k, then dim_{C(z)} span{theta^d g : order(g) + |d| <= k} over the generators
        found, then the predicted dim_{C(z)}(I_PF ∩ F_k) of Theorem 'cz'.

        Equality for all k means the generators contain a C(z)-basis of every filtered
        piece.  Inequality does NOT mean the ideal is incomplete: see
        cz_generator_counts, and use holonomic_rank_bound for the verdict."""
        ops = self._gens if ops is None else list(ops)
        out = []
        for k in range(2, kmax + 1):
            best = 0
            for point in self._random_points(self.h, trials, seed):
                vecs = [v for _, _, v in self._cz_vectors(ops, k, point, _P61)]
                best = max(best, self._rank_of(vecs, _P61))
            out.append((k, best, self.cz_predicted(self.h, k)))
        return out

    def cz_minimal(self, kmax: int | None = None, trials: int = 2, seed: int = 1, ops=None,
                   reduce: bool = True) -> list:
        """A generating set of the C(z)-span of the filtered pieces, chosen greedily by
        increasing order: a generator g is kept iff it is not in the C(z)-span of the
        theta-multiples (within F_{order g}) of the generators kept before it.  At a MUM
        point this returns C(h,2) operators of order 2 and, at order 3, the number of
        cubic generators needed (c_3^{C(z)} <= c_3 of the indicial ideal); everything
        else the polynomial sweep found is C(z)-redundant.  An element is dropped only
        if it is dependent at every one of `trials` random points (so a kept element is
        certainly independent; a dropped one is dependent with overwhelming
        probability).

        kmax defaults to 3 when the generators of order <= 3 already fill the filtration
        (Corollary 'cz': nothing of higher order is then needed, so there is no point
        building order-7 theta-multiples to find that out), else to the highest order.
        With reduce=True (default) the result is passed through reduce_presentation,
        which keeps its C(z)-span and replaces elements by smaller ones where a
        combination is divisible by a coordinate."""
        cache = getattr(self, "_cz_cache", None)
        if (ops is None and kmax is None and cache is not None
                and cache[0] == tuple(id(g) for g in self._gens)):
            if len(cache) > 3 and not cache[3]:
                import warnings
                warnings.warn("solve() did not prove this basis generates I_PF (see "
                              "I.setup['cz']); it is certified but may be incomplete",
                              stacklevel=2)
            return list(cache[2] if reduce else cache[1])   # the driver's basis, still valid
        ops = self._gens if ops is None else list(ops)
        if kmax is None:
            kmax = max((g.order for g in ops), default=0)
            if kmax > 3 and self.cz_generator_counts(ops=[g for g in ops if g.order <= 3],
                                                     seed=seed)["filtration_complete"]:
                kmax = 3
        gens = sorted((g for g in ops if g.order <= kmax),
                      key=lambda g: (g.order, not g.indicial(), len(g.by_z())))
        points = self._random_points(self.h, trials, seed)
        kept = []
        for g in gens:
            k = g.order
            independent = False
            for point in points:
                vecs = [v for _, _, v in self._cz_vectors(kept, k, point, _P61)]
                r0, piv = self._rank_mod(vecs, _P61)
                vg = self._cz_vectors([g], k, point, _P61)[0][2]
                r1, _ = self._rank_mod([vg], _P61, piv)
                if r1:
                    independent = True
                    break
            if independent:
                kept.append(g)
        return self.reduce_presentation(kept) if (reduce and kept) else kept

    def reduce_presentation(self, ops=None, *, aux_order: int | None = None, zmult: int = 0,
                            rounds: int = 50, verbose: bool = False) -> list:
        """Shrink a generating set without changing what it generates over C(z).

        For each order k and each coordinate z_b, look for Q-linear relations among the
        z_b-FREE parts of the order-k operators and of the theta-multiples (of total order
        <= k) of the lower-order ones.  A relation sum v_i c_i whose z_b-free part
        vanishes is divisible by z_b; q = (sum v_i c_i) / z_b then annihilates w0 (z_b is
        injective on power series), and since z_b is a unit of C(z), replacing one
        order-k operator g_j with v_j != 0 by q leaves span_C(z){theta^d g} unchanged at
        every order -- the ideal over C(z), the dimensions of Theorem 'cz', the rank
        certificate and the annihilation certificates all survive.  The replacement is
        made only when q has the same order and is strictly smaller in (z-degree, number
        of terms), so the procedure terminates.

        This is the reduction strip_content cannot do, because the monomial factor is a
        factor of a *difference*: two operators with the same z_b-free part differ by
        z_b times an operator of lower z-degree.

        zmult (default 0) lets the OTHER operators of the same order enter with
        multipliers z^c, |c| <= zmult: still span-preserving, since the element replaced
        enters with a nonzero constant and every multiplier is a unit of C(z).

        Returns a new list (the ideal's own generators are untouched); the list has the
        same length and the same orders as the input."""
        ops = [g for g in (self._gens if ops is None else list(ops)) if g]
        h = self.h

        def size(g):
            return (g.z_degree, len(g))

        def quotient(terms, b):
            q = PFOperator.__new__(PFOperator)
            q.h, q.term_order = h, ops[0].term_order
            q._t = {(a[:b] + (a[b] - 1,) + a[b + 1:], th): c for (a, th), c in terms.items()}
            return q.strip_content().normalized()

        done = 0
        for _ in range(rounds):
            changed = False
            for k in sorted({g.order for g in ops}):
                idx = [i for i, g in enumerate(ops) if g.order == k]
                top = k if aux_order is None else min(k, aux_order + 2)
                aux = []
                for g in ops:
                    if g.order < k:
                        for d in exponents_upto(h, top - g.order):
                            aux.append(g.theta_power_mul(d) if any(d) else g)
                zaux = [ops[i].z_mul(c) for i in idx
                        for c in exponents_upto(h, zmult) if any(c)] if zmult else []
                for b in range(h):
                    cand = [ops[i] for i in idx] + aux + zaux
                    free = [{m: c for m, c in g._t.items() if m[0][b] == 0} for g in cand]
                    monos = sorted(set().union(*free))
                    if not monos:
                        continue
                    rows = [[int(f.get(m, 0)) for f in free] for m in monos]
                    for v in _nullspace_frac(rows, len(cand)):
                        v = _clear_denominators(v)
                        if not any(v[:len(idx)]):
                            continue                      # aux-only relation: nothing to replace
                        comb = {}
                        for vi, g in zip(v, cand):
                            if vi:
                                for m, c in g._t.items():
                                    comb[m] = comb.get(m, 0) + vi * int(c)
                        comb = {m: c for m, c in comb.items() if c}
                        if not comb:
                            continue
                        q = quotient(comb, b)
                        if q.order != k:
                            continue
                        j = max((t for t in range(len(idx)) if v[t]),
                                key=lambda t: size(ops[idx[t]]))
                        if size(q) < size(ops[idx[j]]):
                            if verbose:
                                print(f"    reduce: order {k}, /z{b}: "
                                      f"{size(ops[idx[j]])} -> {size(q)}")
                            ops[idx[j]] = q
                            changed, done = True, done + 1
                            break                         # the relations are stale now
                    if changed:
                        break
                if changed:
                    break
            if not changed:
                break
        if verbose:
            print(f"    reduce_presentation: {done} replacement(s)")
        return ops

    def cz_generator_counts(self, trials: int = 2, seed: int = 1, ops=None) -> dict:
        """How far along is this generating set, in the terms of Corollary 'cz': over
        C(z) the Picard-Fuchs ideal needs exactly C(h,2) operators of order 2 and
        c_3 = dim I_<=3 - dim F_1 I_<=2 of order 3, and nothing of higher order.

        Returns {'order2': (found, needed), 'order3': (found, needed), 'c3': c_3,
        'dim_F1_I2': dim F_1 I_<=2, 'complete': bool}, where

          order2 found = dim_C(z) span{g : ord g <= 2}            (needed: C(h,2))
          dim_F1_I2    = dim_C(z) span{theta^d g : ord g <= 2, |d| <= 1}
          order3 found = dim S_3 - dim_F1_I2                      (the new order-3
                         directions the generators supply)
          order3 needed = c_3 = dim I_<=3 - dim_F1_I2             (Theorem 'cz' for the
                         first term, the computed span for the second)

        'needed' for order 3 is only meaningful once the order-2 count is complete,
        since F_1 I_<=2 is then genuinely the first term of the filtration; the key is
        reported either way.  A set with (6, 6) and (3, 3) for h = 4 is a C(z)-generating
        set of I_PF by Corollary 'cz'.

        IMPORTANT: 'filtration_complete' is SUFFICIENT for generating I_PF over C(z) but
        NOT NECESSARY, so it is not the verdict on completeness -- holonomic_rank_bound is.
        It asks whether the theta-multiples of the generators of order <= k already fill
        I_<=k for k = 2, 3; a generating set can fail that and still generate I_PF,
        because an element of I_<=3 may only be reachable as a combination of multiples of
        HIGHER-order generators whose top symbols cancel (the five-ray example with the
        Mori-and-Markov ansatz: dim S_3 = 24 < 25, yet the rank bound at K = 5 is 2h + 2,
        so the ideal is I_PF).  Read the two together: the rank bound decides, and these
        counts say how much of the job the low-order generators are doing by themselves."""
        ops = list(self._gens if ops is None else ops)
        h = self.h
        low = [g for g in ops if g.order <= 2]
        out = {}
        best2 = best3 = bestA = 0
        for point in self._random_points(h, trials, seed):
            v2 = [v for g, d, v in self._cz_vectors(low, 2, point, _P61)]
            best2 = max(best2, self._rank_of(v2, _P61))
            vA = [v for _, _, v in self._cz_vectors(low, 3, point, _P61)]
            bestA = max(bestA, self._rank_of(vA, _P61))
            v3 = [v for _, _, v in self._cz_vectors(ops, 3, point, _P61)]
            best3 = max(best3, self._rank_of(v3, _P61))
        need2 = comb(h, 2)
        c3 = self.cz_predicted(h, 3) - bestA
        out["order2"] = (best2, need2)
        out["dim_F1_I2"] = bestA
        out["c3"] = c3
        out["order3"] = (best3 - bestA, c3)
        out["dim_S3"] = (best3, self.cz_predicted(h, 3))
        out["filtration_complete"] = best2 == need2 and best3 == self.cz_predicted(h, 3)
        return out

    def compare_cz(self, ops_a, ops_b, kmax: int = 3, seed: int = 1) -> dict:
        """Do two generator sets (e.g. an older run and a newer one, in the same
        coordinates) span the same C(z)-spaces S_k = span{theta^d g : order <= k} for
        k <= kmax?  Returns {k: (dim S_k(a), dim S_k(b), dim(S_k(a) + S_k(b)))}; equal
        triples mean the same ideal over C(z) through order kmax."""
        point = self._random_points(self.h, 1, seed)[0]
        out = {}
        for k in range(2, kmax + 1):
            va = [v for _, _, v in self._cz_vectors(list(ops_a), k, point, _P61)]
            vb = [v for _, _, v in self._cz_vectors(list(ops_b), k, point, _P61)]
            ra = self._rank_of(va, _P61)
            rb = self._rank_of(vb, _P61)
            rab = self._rank_of(va + vb, _P61)
            out[k] = (ra, rb, rab)
        return out

    # ---------------------------------------------------------------- holonomic rank
    #
    # Let J be the left ideal of D = C(z)<theta> generated by the operators, F_K the
    # operators of order <= K and S_K = C(z)-span{theta^d g : order(g) + |d| <= K} (so
    # S_K <= J ∩ F_K).  If the order-(K+1) principal symbols of the elements of S_{K+1}
    # span every theta-monomial of degree K+1 -- i.e. F_{K+1} = F_K + S_{K+1} -- then by
    # induction on the order every operator is congruent modulo J to one in F_K, so
    #       rank(J) = dim_{C(z)} D/J  <=  dim F_K - dim S_K = C(K+h, h) - dim S_K.
    # If this bound equals 2h+2 and every generator annihilates w0 (certify_all), then
    # J ⊆ Ann(w0), rank(Ann(w0)) = 2h+2 (the theta-derivatives of the period span H^3
    # near MUM) and the surjection D/J -> D/Ann(w0) of C(z)-spaces of the same finite
    # dimension forces J = Ann(w0) = I_PF: the solution space of the operators is
    # exactly the span of the periods.  Both conditions need only LOWER bounds on
    # C(z)-ranks, and a rank at a point mod p is <= the generic rank, so the check is a
    # proof whenever it succeeds; an unlucky point can only make it fail.

    def holonomic_rank_bound(self, K_max: int = 6, ops=None, seed: int = 1,
                             verbose: bool = False) -> tuple:
        """(bound, log): a proven upper bound on the holonomic rank of the ideal
        generated by `ops` (default: the generators), or None if the symbol condition
        failed through max(K_max, 1 + highest order present).  log = [(K, C(K+h,h) - dim S_K,
        rank of the order-(K+1)
        symbols, number needed)].

        The bound is valid at every K where the symbol condition holds, and a larger K
        can be sharper: an incomplete-looking set may be complete after all because the
        missing low-order directions arise by cancellation among higher-order multiples.
        So the search continues past the first K that works and returns the smallest
        bound, stopping once it reaches 2h + 2 (which it cannot beat)."""
        ops = list(self._gens if ops is None else ops)
        h = self.h
        point = self._random_points(h, 1, seed)[0]
        log, best = [], None
        # The bound C(K+h,h) - dim S_K is valid at EVERY K where the symbol condition
        # holds.  S_K simply omits the generators of order > K, which can only make
        # dim S_K smaller and the bound weaker -- never invalid.  So start at the lowest
        # order present (the condition is usually met already at K = 3, once (Ann kappa)_4
        # is everything) rather than at the highest: starting high is both slower and,
        # when a high-order GKZ box is among the seeds, can put the whole range above
        # K_max so that the loop runs zero times and the bound comes back None.
        for K in range(max(2, min(g.order for g in ops)), K_max + 1):
            need = comb(K + h, h - 1)
            # A free necessary condition, checked before building anything: the symbols
            # of the pairs (g, e) with order(g) + |e| = K+1 cannot span the C(K+h,h-1)
            # monomials of degree K+1 if there are fewer pairs than monomials.  This is
            # what skips the cheap-to-fail low K on an incomplete generating set.
            pairs = sum(comb(K + 1 - g.order + h - 1, h - 1) for g in ops if g.order <= K + 1)
            if pairs < need:
                log.append((K, None, None, need))
                if verbose:
                    print(f"K={K}: {pairs} symbol multiples for {need} monomials of "
                          f"degree {K + 1} -- cannot span, skipped")
                continue
            vK = [v for _, _, v in self._cz_vectors(ops, K, point, _P61)]
            dimS = self._rank_of(vK, _P61)
            top = [{b: c for b, c in v.items() if sum(b) == K + 1}
                   for g, d, v in self._cz_vectors(ops, K + 1, point, _P61)
                   if g.order + sum(d) == K + 1]
            rsym = self._rank_of(top, _P61)
            bound = comb(K + h, h) - dimS
            ok = rsym == need
            log.append((K, bound, rsym, need))
            if verbose:
                print(f"K={K}: dim F_K - dim S_K = {bound};  order-{K + 1} symbols: "
                      f"rank {rsym} / {need}{'' if ok else '  (condition not met)'}")
            if ok:
                # the symbol condition, once true at K, holds for every larger K, and the
                # bound at a larger K can be sharper -- keep the best one, and stop as soon
                # as it reaches the expected rank (it cannot go below it).
                best = bound if best is None else min(best, bound)
                if best <= 2 * h + 2:
                    break
        return best, log

    def rank_certificate(self, K_max: int = 6, certify: bool = True, verbose: bool = False) -> dict:
        """Everything needed for 'the solution space of these operators is exactly the
        span of the 2h+2 periods': the rank bound, the expected rank, and (certify=True)
        the all-orders proof that every generator annihilates w0."""
        bound, log = self.holonomic_rank_bound(K_max=K_max, verbose=verbose)
        bad = self.certify_all() if certify else None
        out = {"rank_bound": bound, "expected": 2 * self.h + 2, "log": log,
               "all_certified": (not bad) if certify else None}
        out["complete"] = bound is not None and bound == 2 * self.h + 2 and (not certify or not bad)
        return out

    # ---------------------------------------------------------------- the Macaulay step
    #
    # The rank certificate can prove J = I_PF while the generators found span less than
    # I_PF ∩ F_k for small k (the h11 = 4 model of the development note: 3 of the 6
    # order-2 generators, the other three of z-degree > 5 in every chart tried).  They
    # are in J all the same -- as combinations sum f_i theta^d g_i with f_i in C(z) whose
    # order-(>k) parts cancel -- and S_K ∩ F_k, K large, is where they sit (Macaulay
    # matrix / "XL": pf_note, Proposition 'filtered bases' and the paragraph after it).
    # filtered_dimensions measures this at a point; low_order_members solves for them with
    # polynomial multipliers, exactly, and needs no period rows and no certificate, since
    # a combination of certified annihilators is one.

    def filtered_dimensions(self, ops=None, K: int = 4, seed: int = 1) -> dict:
        """{k: dim_C(z)(S_K ∩ F_k) for k = 1..K, 'S_K': dim S_K} at one random point mod p,
        for S_K = span{theta^d g : g in ops, ord g + |d| <= K}.  dim(S_K ∩ F_k) is
        dim S_K minus the rank of the projection of S_K onto the theta-monomials of degree
        > k.  At a specialization both ranks can only drop, so the numbers are what the
        generic ones are with overwhelming probability, and an operator of order <= k in
        J ∩ F_k that is not in S_K ∩ F_k needs multiples of order > K.

        One dense echelon form (FLINT, nmod_mat) with the theta-monomials ordered by
        decreasing degree gives all of them: the rank of the projection onto the monomials
        of degree > k is the number of pivots in that leading block of columns, since an
        echelon row is zero to the left of its pivot."""
        from flint import nmod_mat
        ops = [g for g in (self._gens if ops is None else list(ops)) if g]
        h = self.h
        point = self._random_points(h, 1, seed)[0]
        vecs = [v for _, _, v in self._cz_vectors(ops, K, point, _P61)]
        monos = sorted(exponents_upto(h, K), key=lambda b: (-sum(b), b))     # high degree first
        idx = {b: i for i, b in enumerate(monos)}
        if not vecs:
            return {"S_K": 0, **{k: 0 for k in range(1, K + 1)}}
        flat = [0] * (len(vecs) * len(monos))
        for i, v in enumerate(vecs):
            base = i * len(monos)
            for b, c in v.items():
                flat[base + idx[b]] = c
        res = nmod_mat(len(vecs), len(monos), flat, _P61).rref()
        R, rank = res[0], res[-1]
        piv, j = [], 0
        for i in range(rank):
            while int(R[i, j]) == 0:
                j += 1
            piv.append(j)
            j += 1
        out = {"S_K": rank}
        for k in range(1, K + 1):
            n_high = sum(1 for b in monos if sum(b) > k)        # the leading block
            out[k] = rank - sum(1 for q in piv if q < n_high)
        return out

    def low_order_members(self, ops, k: int, K: int, zdeg, *, max_unknowns: int = 20000,
                          verbose: bool = False) -> list:
        """Polynomial operators of order <= k in the left ideal generated by `ops`, found as
        combinations  L = sum_{g, d, c} u_{g,d,c} z^c theta^d g  with ord g + |d| <= K and
        z^c in the box |c| <= zdeg (or an explicit exponent set), whose theta-parts of degree
        > k cancel: the kernel of the Macaulay matrix (rows: the monomials z^a theta^b with
        |b| > k; columns: the unknowns u), computed exactly (independent rows mod p, then
        FLINT's integer null space, checked against every row).

        Returned: the nonzero results, normalized, stripped of monomial content, in reduced
        echelon form by leading monomial, biggest first.  Each one annihilates w0 if the
        `ops` do (it is a combination of them), so none needs a certificate; offer them to a
        CzBasis to see which add a C(z)-direction.  Costs nothing when the targets are met.
        The multipliers are polynomial, so an element of J ∩ F_k whose C(z)-multipliers have
        denominators beyond z^c cannot be found at this (K, zdeg); raise them.  Raises
        ValueError if the system would have more than max_unknowns columns."""
        h = self.h
        ops = [g for g in ops if g and g.order <= K]
        zs = _exponents(h, zdeg)
        pairs = [(gi, d) for gi, g in enumerate(ops) for d in exponents_upto(h, K - g.order)]
        unknowns = [(gi, d, c) for gi, d in pairs for c in zs]
        if len(unknowns) > max_unknowns:
            raise ValueError(f"{len(unknowns)} unknowns > max_unknowns = {max_unknowns}")
        if not unknowns:
            return []
        mult = {}
        for gi, d in pairs:
            g = ops[gi]
            mult[(gi, d)] = g.theta_power_mul(d) if any(d) else g
        # rows: coefficient of z^a theta^b (|b| > k) in L, as a sparse row over the unknowns
        rows = {}
        for ui, (gi, d, c) in enumerate(unknowns):
            for (a, b), v in mult[(gi, d)]._t.items():
                if sum(b) > k:
                    rows.setdefault((_add(a, c), b), {})[ui] = v
        n = len(unknowns)
        dense = [[r.get(j, 0) for j in range(n)] for r in rows.values()]
        if verbose:
            print(f"    Macaulay step: order <= {k} from multiples of order <= {K}, "
                  f"|c| <= {zdeg}: {len(dense)} equations, {n} unknowns")
        mb = _modular_backend()
        if dense and mb is not None:
            keep = mb.independent_rows(dense, n)
            Kmat = _kernel_of_rows([dense[i] for i in keep], n)
            A = fmpz_mat(len(dense), n, [x for r in dense for x in r])
            if not _is_zero_mat(A * Kmat):
                Kmat = _kernel_of_rows(dense, n)
        else:
            Kmat = _kernel_of_rows(dense, n)
        found = []
        for j in range(Kmat.ncols()):
            t = {}
            for ui, (gi, d, c) in enumerate(unknowns):
                u = Kmat[ui, j]
                if u == 0:
                    continue
                for (a, b), v in mult[(gi, d)]._t.items():
                    key = (_add(a, c), b)
                    t[key] = t.get(key, 0) + u * v
            t = {m: v for m, v in t.items() if v != 0}
            if t:
                found.append(t)
        out, seen = [], set()
        for _, row in _rref_rows(found, self.term_order.key):
            g = PFOperator(row, h=h, term_order=self.term_order).strip_content().normalized()
            sig = frozenset(g._t.items())
            if g and g.order <= k and sig not in seen:        # z^c g and g coincide here
                seen.add(sig)
                out.append(g)
        return sorted(out, key=lambda g: (g.order, g.z_degree, len(g)))

    def low_order_members_cz(self, ops, k: int, K: int, *, known=(), max_degree: int = 40,
                             primes=(_P61, (1 << 61) - 31, (1 << 61) - 45), seed: int = 1,
                             max_unknowns: int = 60000, verbose: bool = False) -> list:
        """A C(z)-basis of S_K ∩ F_k -- the elements of order <= k of the ideal generated by
        `ops` that are C(z)-combinations of theta-multiples of order <= K -- as polynomial
        operators, by evaluation and interpolation.  This is the Macaulay step with RATIONAL
        multipliers: it finds what low_order_members cannot when the multipliers have
        denominators (the h11 = 4 model of the development note: all six order-2 generators
        of I_PF lie in S_4 ∩ F_2 for the basis solve() proves, none with polynomial multipliers
        of degree <= 2).

        At a point z* mod p the row space of the multiples theta^d g (ord g + |d| <= K),
        reduced with the theta-monomials of degree > k first, has a canonical basis of
        S_K ∩ F_k: the echelon rows whose pivots lie in degree <= k.  Their entries are
        rational functions of z with a common denominator (Cramer).  The degrees are read off
        along one random line (univariate rational reconstruction, then the lcm of the
        denominators), the numerators N_i and the common denominator D are interpolated from
        random points as the one-dimensional kernel of the linear system N_i(z) - r_i(z) D(z) = 0,
        modulo two primes, and the integer coefficients are recovered by CRT and rational
        reconstruction and confirmed modulo a third prime.  The result is a list of polynomial
        operators D theta^{pivot} + sum_i N_i theta^{b_i}, content stripped.

        `known`: operators of order <= k already in hand and lying in the span of `ops` (the
        basis elements; they need not be among `ops` themselves).  The low theta-monomials
        are then ordered with the pivot columns of the echelon form of S_k(known) =
        span{theta^d g : g in known, ord g + |d| <= k} first, so that the echelon rows
        pivoting elsewhere are a canonical basis of a complement of S_k(known) in S_K ∩ F_k
        -- only those are interpolated and returned, and [] means S_K ∩ F_k = S_k(known)
        (nothing to add).  If `known` turns out not to lie in the span (its pivot columns
        are not all pivots of the full system) the complement is not well defined, and the
        whole canonical basis is returned instead.

        Each result annihilates w0 if the `ops` do, but the pivot pattern, the degrees and
        the rational reconstruction are probabilistic (confirmed modulo one more prime), so a
        caller that puts the result into a proof should certify it (solve does).  Points where
        the pivot pattern differs from the generic one (zeros of D or of a minor) are
        discarded.  Raises ValueError if a degree exceeds max_degree or the interpolation
        system would exceed max_unknowns columns; returns None if the reconstruction fails to
        confirm (then more primes or a larger max_degree are needed)."""
        from flint import nmod_mat
        import random
        h = self.h
        ops = [g for g in ops if g and g.order <= K]
        if not ops:
            return []
        rng = random.Random(seed)
        p0 = primes[0]

        def rand_pt(p):
            return [rng.randrange(2, p - 1) for _ in range(h)]

        monos = exponents_upto(h, K)
        high = sorted([b for b in monos if sum(b) > k], key=lambda b: (-sum(b), b))
        low = sorted([b for b in monos if sum(b) <= k], key=lambda b: (-sum(b), b))

        def evaluate(T, pt, p, index):
            """The coefficient vector of T at z = pt mod p over the columns of `index`."""
            row = [0] * len(index)
            for (a, b), c in T._t.items():
                w = int(c) % p
                for zi, ai in zip(pt, a):
                    if ai:
                        w = w * pow(zi, ai, p) % p
                row[index[b]] = (row[index[b]] + w) % p
            return row

        # the known low-order operators: the pivot columns of S_k(known) = span{theta^d g :
        # ord g + |d| <= k} (at a random point) go first among the low columns, and the
        # echelon rows pivoting there are skipped below
        skip = set()
        kn = []
        for g in known:
            if g and g.order <= k:
                for d in exponents_upto(h, k - g.order):
                    kn.append(g.theta_power_mul(d) if any(d) else g)
        if kn:
            lidx = {b: i for i, b in enumerate(low)}
            pt = rand_pt(p0)
            rows = [evaluate(g, pt, p0, lidx) for g in kn]
            res = nmod_mat(len(rows), len(low), [x for r in rows for x in r], p0).rref()
            R, rank = res[0], res[-1]
            pk, j = [], 0
            for i in range(rank):
                while int(R[i, j]) == 0:
                    j += 1
                pk.append(j)
                j += 1
            low = [low[j] for j in pk] + [b for i, b in enumerate(low) if i not in set(pk)]
            skip = set(range(len(high), len(high) + len(pk)))
        cols = high + low
        cidx = {b: i for i, b in enumerate(cols)}
        mult = []
        for g in ops:
            for d in exponents_upto(h, K - g.order):
                mult.append(g.theta_power_mul(d) if any(d) else g)
        # the rows at a point: polynomial coefficients evaluated mod p
        byrow = []
        for T in mult:
            r = {}
            for (a, b), c in T._t.items():
                r.setdefault(cidx[b], []).append((a, int(c)))
            byrow.append(r)

        def rows_at(pt, p):
            out = []
            for r in byrow:
                row = [0] * len(cols)
                for j, terms in r.items():
                    v = 0
                    for a, c in terms:
                        w = c % p
                        for zi, ai in zip(pt, a):
                            if ai:
                                w = w * pow(zi, ai, p) % p
                        v = (v + w) % p
                    row[j] = v
                out.append(row)
            return out

        def basis_at(pt, p):
            """(pivot pattern, {low pivot: {low column: value}}) of the canonical basis,
            without the rows pivoting in the columns of `skip` (the known operators)."""
            rows = rows_at(pt, p)
            M = nmod_mat(len(rows), len(cols), [x for r in rows for x in r], p)
            res = M.rref()
            R, rank = res[0], res[-1]
            piv, j, out = [], 0, {}
            nh = len(high)
            for i in range(rank):
                while int(R[i, j]) == 0:
                    j += 1
                piv.append(j)
                if j >= nh and j not in skip:
                    out[j] = {jj: int(R[i, jj]) for jj in range(nh, len(cols)) if jj != j and int(R[i, jj])}
                j += 1
            return tuple(piv), out

        # the generic pivot pattern: the most common of a few random points
        samples = [basis_at(rand_pt(p0), p0) for _ in range(5)]
        pattern = max({s[0] for s in samples}, key=lambda q: sum(s[0] == q for s in samples))
        if skip and not skip.issubset(pattern):
            # `known` is not in the span of `ops`: no canonical complement; return everything
            skip = set()
            samples = [basis_at(rand_pt(p0), p0) for _ in range(5)]
            pattern = max({s[0] for s in samples}, key=lambda q: sum(s[0] == q for s in samples))
        model = next(s[1] for s in samples if s[0] == pattern)
        pivots = sorted(model)                     # low pivots: one basis element each
        if not pivots:
            return []
        # entries to interpolate: (pivot, column) for every nonzero entry seen
        entries = {pv: sorted({jj for s in samples if s[0] == pattern for jj in s[1][pv]}) for pv in pivots}
        if verbose:
            print(f"    Macaulay/C(z): S_{K} ∩ F_{k} has dimension {len(pivots)}; "
                  f"{sum(len(v) for v in entries.values())} rational entries to interpolate")

        # ---- univariate degrees along a random line z = z0 + t v
        z0, v = rand_pt(p0), rand_pt(p0)
        line_vals = {}            # t -> basis dict
        def along(t):
            if t not in line_vals:
                pt = [(a + t * b) % p0 for a, b in zip(z0, v)]
                pat, bas = basis_at(pt, p0)
                line_vals[t] = bas if pat == pattern else None
            return line_vals[t]

        def univariate(vals):
            """(num coeffs, den coeffs) mod p0 of the rational function through
            {t: value}, minimal total degree, or None.  den normalized to leading 1."""
            ts = sorted(vals)
            for m in range(0, 2 * max_degree + 1):
                if m + 4 > len(ts):
                    return None
                for dn in range(m + 1):
                    dd = m - dn
                    use = ts[:m + 3]
                    rows = []
                    for t in use:
                        rows.append([pow(t, i, p0) for i in range(dn + 1)]
                                    + [(-vals[t] * pow(t, i, p0)) % p0 for i in range(dd + 1)])
                    ker = _nmod_kernel(rows, dn + dd + 2, p0)
                    if len(ker) != 1:
                        continue
                    vec = ker[0]
                    num, den = vec[:dn + 1], vec[dn + 1:]
                    if not any(den):
                        continue
                    ok = True
                    for t in ts[m + 3:]:
                        nv = _poly_eval_mod(num, t, p0)
                        dv = _poly_eval_mod(den, t, p0)
                        if (nv - vals[t] * dv) % p0:
                            ok = False
                            break
                    if ok:
                        lead = next(c for c in reversed(den) if c)
                        inv = pow(lead, p0 - 2, p0)
                        return [c * inv % p0 for c in num], [c * inv % p0 for c in den]
            return None

        T = 2 * 8 + 8
        degs = {}
        while True:
            ts = [t for t in range(1, T + 1) if along(t) is not None]
            done = True
            for pv in pivots:
                for jj in entries[pv]:
                    if (pv, jj) in degs:
                        continue
                    vals = {t: along(t)[pv].get(jj, 0) for t in ts}
                    uv = univariate(vals)
                    if uv is None:
                        done = False
                        continue
                    degs[(pv, jj)] = uv
            if done:
                break
            if T > 4 * max_degree + 16:
                raise ValueError(f"an entry of S_{K} ∩ F_{k} has degree > {max_degree} along a line")
            T *= 2
        # common denominator per basis element: the lcm of the univariate denominators
        plan = {}
        for pv in pivots:
            D = [1]
            for jj in entries[pv]:
                D = _poly_lcm_mod(D, degs[(pv, jj)][1], p0)
            dD = len(D) - 1
            dN = {jj: len(degs[(pv, jj)][0]) - 1 + dD - (len(degs[(pv, jj)][1]) - 1) for jj in entries[pv]}
            if dD > max_degree or any(d > max_degree for d in dN.values()):
                raise ValueError(f"degree > {max_degree} in S_{K} ∩ F_{k}")
            plan[pv] = (dD, dN)
            if verbose:
                print(f"    pivot {low[pv - len(high)]}: denominator degree {dD}, "
                      f"numerator degrees {sorted(set(dN.values()))}")

        # ---- multivariate interpolation of (D, N_i) per basis element, modulo each prime
        def interpolate(p, pts_cache):
            found = {}
            for pv in pivots:
                dD, dN = plan[pv]
                Dm = exponents_upto(h, dD)
                Nm = {jj: exponents_upto(h, dN[jj]) for jj in entries[pv]}
                nunk = len(Dm) + sum(len(m) for m in Nm.values())
                if nunk > max_unknowns:
                    raise ValueError(f"{nunk} interpolation unknowns > max_unknowns")
                off, o = {}, len(Dm)
                for jj in entries[pv]:
                    off[jj] = o
                    o += len(Nm[jj])
                need = -(-nunk // max(1, len(entries[pv]))) + 6
                rows = []
                while True:
                    while len(pts_cache) < need:
                        pt = rand_pt(p)
                        pat, bas = basis_at(pt, p)
                        if pat == pattern:
                            pts_cache.append((pt, bas))
                    rows = []
                    for pt, bas in pts_cache[:need]:
                        zpow = [[pow(zi, e, p) for e in range(max_degree + 1)] for zi in pt]
                        def mono(a):
                            w = 1
                            for i, ai in enumerate(a):
                                if ai:
                                    w = w * zpow[i][ai] % p
                            return w
                        Dvals = [mono(a) for a in Dm]
                        for jj in entries[pv]:
                            r = bas[pv].get(jj, 0)
                            row = [0] * nunk
                            for t, a in enumerate(Nm[jj]):
                                row[off[jj] + t] = mono(a)
                            for t, w in enumerate(Dvals):
                                row[t] = (-r * w) % p
                            rows.append(row)
                    ker = _nmod_kernel(rows, nunk, p)
                    if len(ker) == 1:
                        break
                    if len(ker) == 0:
                        return None                   # degrees too small: a bad line?
                    need += need // 2 + 4            # underdetermined: more points
                vec = ker[0]
                Dco = vec[:len(Dm)]
                # normalize: the smallest monomial of D with a nonzero coefficient becomes 1
                t0 = next(t for t, c in enumerate(Dco) if c)
                inv = pow(Dco[t0], p - 2, p)
                vec = [c * inv % p for c in vec]
                found[pv] = (vec, Dm, Nm, off, t0)
            return found

        results = []
        for p in primes[:-1]:                 # all but the last prime are combined by CRT
            r = interpolate(p, [])
            if r is None:
                return None
            results.append((p, r))
        # the normalizing monomial must agree between primes
        for pv in pivots:
            if any(r[pv][4] != results[0][1][pv][4] for _, r in results):
                return None
        out = []
        for pv in pivots:
            vecs = [(p, r[pv][0]) for p, r in results]
            Dm, Nm, off, _ = results[0][1][pv][1:5]
            X, Mmod = _crt_vec(vecs)
            B = math.isqrt(Mmod // 2)
            den = 1
            fr = []
            for u in X:
                if not u:
                    fr.append(Fraction(0))
                    continue
                w = u * den % Mmod
                q = _ratrec_local(w, Mmod, B)
                if q is None:
                    return None
                fr.append(Fraction(q[0], q[1] * den))
                den *= q[1]
            # confirm modulo the third prime
            p3 = primes[-1]
            r3 = interpolate(p3, [])
            if r3 is None or r3[pv][4] != results[0][1][pv][4]:
                return None
            for x, u in zip(fr, r3[pv][0]):
                if (x.numerator * pow(x.denominator, p3 - 2, p3) - u) % p3:
                    return None
            L = 1
            for x in fr:
                L = lcm(L, x.denominator)
            ints = [int(x * L) for x in fr]
            terms = {}
            pb = cols[pv]
            for t, a in enumerate(Dm):
                if ints[t]:
                    terms[(tuple(a), pb)] = ints[t]
            for jj in entries[pv]:
                for t, a in enumerate(Nm[jj]):
                    c = ints[off[jj] + t]
                    if c:
                        terms[(tuple(a), cols[jj])] = c
            g = PFOperator(terms, h=h, term_order=self.term_order).strip_content().normalized()
            if g and g.order <= k:
                out.append(g)
        return sorted(out, key=lambda g: (g.order, g.z_degree, len(g)))

    # ---------------------------------------------------------------- certificates
    def certify(self, op: PFOperator, stop_on_failure: bool = False) -> "Certificate":
        """Exact, all-orders proof that op annihilates the GLSM period: the recurrence
        satisfied by the closed form c(n), region by region (see certify_annihilation)."""
        Q = self.charges
        if Q is None:
            raise ValueError("no charge matrix available: the symbolic certificate needs the "
                             "closed form c(n) = prod(-l0.n)! / prod(li.n)!")
        return certify_annihilation(op, Q, negative=self.negative,
                                    stop_on_failure=stop_on_failure)

    def certify_all(self, verbose: bool = False) -> list:
        """[(index, Certificate)] for the generators that are NOT proven annihilators."""
        bad = []
        for i, g in enumerate(self._gens):
            cert = self.certify(g)
            if verbose:
                print(f"[{i}] {'proven' if cert.ok else 'FAILS'}: {len(cert.regions)} regions")
            if not cert.ok:
                bad.append((i, cert))
        return bad

    def to_mathematica(self, **kw) -> str:
        """All generators as one Mathematica list."""
        return "{" + ",\n ".join(g.to_mathematica(**kw) for g in self._gens) + "}"

    def summary(self) -> str:
        lines = [repr(self), "steps:"]
        lines += [f"  {s}" for s in self.steps]
        lines.append("generators:")
        for i, g in enumerate(self._gens):
            lines.append(f"  [{i}] order {g.order}, zdeg {g.z_degree}, "
                         f"LM {g.leading_monomial}: {g}")
        return "\n".join(lines)

    def report(self, kappa=None, K_max: int = 6, certify: bool = True, print_ops: bool = False) -> dict:
        """Print and return the standard set of checks:
        counts by order; dim_C(z) of the filtered pieces vs. Theorem (C(h,2) at order 2,
        C(h+3,3) - (2h+2) at order 3); the C(z)-minimal generating set; the holonomic
        rank bound (== 2h+2 proves the ideal is I_PF over C(z)); the Hilbert function of
        the initial ideal ((1,h,h,1,0) in a MUM chart once the initial forms are
        complete); the annihilation certificates; and, with kappa, the comparison with
        the intersection ring of X."""
        h = self.h
        out = {}
        orders = sorted(g.order for g in self._gens)
        print(f"{len(self._gens)} generators, orders {orders}")
        out["cz_dimensions"] = self.cz_dimensions(3)
        print("dim_C(z) span{theta^d g : order <= k}, found/predicted at MUM:  "
              + ",  ".join(f"k={k}: {f}/{p}" for k, f, p in out["cz_dimensions"]))
        rc = self.rank_certificate(K_max=K_max, certify=certify)
        out["rank"] = rc
        print(f"holonomic rank bound: {rc['rank_bound']} (expected {rc['expected']}); "
              f"all generators certified: {rc['all_certified']}; "
              f"{'PROVEN: the ideal generated IS the Picard-Fuchs ideal over C(z)' if rc['complete'] else 'NOT proven complete over C(z)'}")
        cnt = self.cz_generator_counts()
        out["counts"] = cnt
        if cnt["filtration_complete"]:
            tail = "  -- the low-order generators fill the filtration by themselves"
        elif rc["complete"]:
            tail = ("  -- short of filling the filtration by theta-multiples alone, but the "
                    "rank bound above already proves the ideal is I_PF (the rest comes from "
                    "cancellation among higher-order multiples)")
        else:
            tail = "  -- and the rank bound does not close: operators are missing"
        print(f"filtration counts (Corollary 'cz'): order 2 "
              f"{cnt['order2'][0]}/{cnt['order2'][1]}, order 3 {cnt['order3'][0]}/{cnt['order3'][1]}"
              f"  (c_3 = {cnt['c3']}, dim F_1 I_2 = {cnt['dim_F1_I2']}, "
              f"dim S_3 = {cnt['dim_S3'][0]}/{cnt['dim_S3'][1]}){tail}")
        mins = self.cz_minimal()
        out["cz_minimal"] = mins
        print(f"C(z)-minimal generating set: {len(mins)} operators, orders "
              f"{sorted(g.order for g in mins)}")
        H = self.hilbert_function()
        out["hilbert"] = H
        if H == [1, h, h, 1, 0]:
            msg = "= (1,h,h,1,0)"
        elif rc["complete"]:
            msg = ("!= (1,h,h,1,0) while the ideal over C(z) is complete: the polynomial "
                   "ideal is not saturated, so initial forms are hidden behind monomial "
                   "factors -- saturate(), with a larger multiplier box if the default "
                   "finds nothing; if saturation never closes it, z = 0 is not a MUM point "
                   "in this chart (change_chart)")
        else:
            msg = "!= (1,h,h,1,0) and the ideal is not proven complete: widen the ansatz first"
        print(f"Hilbert function of the initial ideal at z = 0: {H}  {msg}")
        if kappa is not None:
            ci = self.check_indicial(kappa)
            out["indicial"] = ci
            print(f"against the intersection ring: predicted {ci['predicted_hilbert']}, "
                  f"z^0 parts in I0: {all(ci['z0_parts_in_I0'])}, missing {ci['missing']}")
        if print_ops:
            for i, g in enumerate(self._gens):
                print(f"[{i}] order {g.order}, zdeg {g.z_degree}: {g}")
        return out

    def __repr__(self):
        orders = sorted(g.order for g in self._gens)
        return (f"PFIdeal(h11={self.h}, {len(self._gens)} generators of orders {orders}, "
                f"{len(self.steps)} search steps)")


def _igcd(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


# --------------------------------------------------------------------------------------
# symbolic certificate of annihilation (the recurrence satisfied by the closed form)
# --------------------------------------------------------------------------------------
#
# For a GLSM period  c(n) = prod_e (-l_e.n)! / prod_j (l_j.n)!  (0 outside the support)
# and  L = sum_a z^a P_a(theta),  the coefficient of z^N in L w0 is
#
#       sum_{a <= N} P_a(N - a) c(N - a).
#
# Fix the set A' of terms present (a <= N) and write every c(N - a) relative to a common
# Gamma factor C(N):  c(N - a) = C(N) * num_a(N) * den_a(N)  with
#
#   num_a = prod_e prod_{i=1}^{tmax_e - t_{a,e}} (y_e - tmax_e + i),   y_e = -l_e.N, t_{a,e} = -l_e.a,
#   den_a = prod_j prod_{i=0}^{s_{a,j} - smin_j - 1} (x_j - smin_j - i), x_j =  l_j.N, s_{a,j} =  l_j.a,
#
# (rising / falling factorials; tmax, smin over A').  These identities hold at every
# lattice point with all N - a >= 0, zeros of 1/Gamma included.  Hence on the region
# where exactly the terms A' are present the coefficient is C(N) * Phi(N) with the
# POLYNOMIAL  Phi = sum_a P_a(N - a) num_a den_a,  and C(N) != 0 exactly on the
# polyhedron  Q = {N : l_j.N >= smin_j for all j}.  L w0 = 0 is therefore equivalent to
# Phi vanishing on the lattice points of Q, region by region.  A region is a slab
# {N_i = c_i (i in B), N_i >= amax_i (i not in B)} with A' = {a : a_B <= c}; its lattice
# points are Zariski dense in the affine span of each coset of V = span(recession cone
# of Q) they meet, so "Phi = 0 on Q" is a finite list of polynomial identities (one per
# coset, in dim V variables) plus point checks when V = 0.  Everything is exact.


_GRID_MAX = 4096          # _Poly.vanishes_on evaluates on grids up to this many points


class _Poly:
    """Sparse integer polynomial {exponent tuple: int} in k variables."""

    __slots__ = ("k", "t")

    def __init__(self, k, t=None):
        self.k = k
        self.t = {} if t is None else {e: c for e, c in t.items() if c}

    @classmethod
    def const(cls, k, c):
        return cls(k, {(0,) * k: int(c)} if c else {})

    @classmethod
    def linear(cls, k, coeffs, c0=0):
        t = {(0,) * k: int(c0)}
        for i, a in enumerate(coeffs):
            if a:
                t[tuple(int(i == j) for j in range(k))] = int(a)
        return cls(k, t)

    def is_zero(self):
        return not self.t

    def __add__(self, other):
        if not isinstance(other, _Poly):
            other = _Poly.const(self.k, other)
        t = dict(self.t)
        for e, c in other.t.items():
            t[e] = t.get(e, 0) + c
        return _Poly(self.k, t)

    __radd__ = __add__

    def __neg__(self):
        return _Poly(self.k, {e: -c for e, c in self.t.items()})

    def __sub__(self, other):
        return self + (-other if isinstance(other, _Poly) else -other)

    def __mul__(self, other):
        if not isinstance(other, _Poly):
            c = int(other)
            return _Poly(self.k, {e: v * c for e, v in self.t.items()})
        t = {}
        for e, v in self.t.items():
            for f, w in other.t.items():
                g = tuple(x + y for x, y in zip(e, f))
                t[g] = t.get(g, 0) + v * w
        return _Poly(self.k, t)

    __rmul__ = __mul__

    def degree(self):
        return max((sum(e) for e in self.t), default=-1)

    def __call__(self, point):
        s = 0
        for e, c in self.t.items():
            w = c
            for x, d in zip(point, e):
                if d:
                    w *= x ** d
            s += w
        return s

    def substitute(self, idx, value):
        """Set variable idx to the integer `value`; result in k - 1 variables."""
        t = {}
        for e, c in self.t.items():
            w = c * (int(value) ** e[idx]) if e[idx] else c
            f = e[:idx] + e[idx + 1:]
            t[f] = t.get(f, 0) + w
        return _Poly(self.k - 1, t)

    def compose(self, forms):
        """Substitute variable i -> forms[i] (polynomials in a common set of variables)."""
        k2 = forms[0].k if forms else 0
        cache = [{0: _Poly.const(k2, 1)} for _ in forms]

        def power(i, d):
            p = cache[i].get(d)
            if p is None:
                p = cache[i][d] = power(i, d - 1) * forms[i]
            return p
        acc = {}                        # summed in place: out + term copied out every time
        for e, c in self.t.items():
            term = _Poly.const(k2, c)
            for i, d in enumerate(e):
                if d:
                    term = term * power(i, d)
            for f, v in term.t.items():
                acc[f] = acc.get(f, 0) + v
        return _Poly(k2, acc)

    def vanishes_on(self, base, W) -> bool:
        """Whether t -> self(base + sum_s t_s W[s]) is the zero polynomial in d = len(W)
        variables -- what self.compose(forms).is_zero() decides, for the same affine forms.

        Exact, by evaluation: that polynomial has total degree at most D = deg self, so
        degree at most D in each t_s, and such a polynomial is zero as soon as it vanishes
        on the grid {0, ..., D}^d (induction on d: for each grid value of t_1..t_{d-1}, a
        polynomial in t_d of degree <= D with D + 1 roots).  (D + 1)^d evaluations replace
        the composition, which multiplies out every term (r3.9: 77% of a certificate of an
        h11 = 5 operator went to compositions on one-dimensional cosets).  Larger grids
        (d >= 2 with a high degree) are composed as before."""
        if not self.t:
            return True
        d, k = len(W), self.k
        if d == 0:
            return self(base) == 0
        D = self.degree()
        if (D + 1) ** d > _GRID_MAX:
            forms = [_Poly.linear(d, [W[s][i] for s in range(d)], base[i]) for i in range(k)]
            return self.compose(forms).is_zero()
        terms = list(self.t.items())
        top = [max(e[i] for e, _ in terms) for i in range(k)]
        for t in itertools.product(range(D + 1), repeat=d):
            pw = []
            for i in range(k):
                x = base[i] + sum(ts * w[i] for ts, w in zip(t, W))
                row = [1] * (top[i] + 1)
                for j in range(1, top[i] + 1):
                    row[j] = row[j - 1] * x
                pw.append(row)
            s = 0
            for e, c in terms:
                for i, ei in enumerate(e):
                    if ei:
                        c *= pw[i][ei]
                s += c
            if s:
                return False
        return True


def _poly_from_theta(P: dict, shift, h) -> _Poly:
    """P_a(N - a) as a polynomial in N: P = {theta exponent: coeff}, shift = a."""
    forms = [_Poly.linear(h, [int(i == j) for j in range(h)], -int(shift[i])) for i in range(h)]
    out = _Poly(h)
    for b, c in P.items():
        term = _Poly.const(h, int(c))
        for i, d in enumerate(b):
            for _ in range(d):
                term = term * forms[i]
        out = out + term
    return out


# ---- exact rational linear algebra and polyhedra (tiny dimensions) ----------------------

def _null_vectors(rows, k) -> list:
    """Integer vectors spanning {v : row . v = 0 for all rows} over Q (rows may have
    Fraction entries)."""
    if not rows:
        return [[int(i == j) for j in range(k)] for i in range(k)]
    return [_clear_denominators(v) for v in _nullspace_frac(rows, k)]


def _integer_kernel(M, k):
    """(kernel, complement): a Z-basis of {x in Z^k : M x = 0} (saturated) and vectors
    completing it to a unimodular k x k matrix, from the row Hermite normal form of
    M^T:  H = T M^T with T unimodular (fmpz_mat.hnf(transform=True)), so the rows of T
    beyond the rank are the kernel and the first rows are a complement."""
    rows = [[int(x) for x in r] for r in M]
    A = fmpz_mat(len(rows), k, [x for r in rows for x in r])
    H, T = A.transpose().hnf(transform=True)
    rank = A.rank()
    vecs = [[int(T[i, j]) for j in range(k)] for i in range(k)]
    return vecs[rank:], vecs[:rank]


def _fm_eliminate(ineqs, idx, limit=None):
    """Fourier-Motzkin: drop variable idx from a list of (coeffs, const) meaning
    coeffs . x + const >= 0.  With limit, None as soon as more than `limit` distinct
    inequalities are produced (the rest of the step is not computed)."""
    pos, neg, rest = [], [], []
    for a, c in ineqs:
        (pos if a[idx] > 0 else neg if a[idx] < 0 else rest).append((a, c))

    def produced():
        for a, c in rest:
            yield a[:idx] + a[idx + 1:], c
        for ap, cp in pos:
            for an, cn in neg:
                w1, w2 = -an[idx], ap[idx]
                a = [w1 * x + w2 * y for x, y in zip(ap, an)]
                yield a[:idx] + a[idx + 1:], w1 * cp + w2 * cn

    seen, uniq = set(), []
    for a, c in produced():
        g = 0
        for x in a + [c]:
            g = _igcd(g, int(x))
        g = g or 1
        key = (tuple(Fraction(x, g) for x in a), Fraction(c, g))
        if key not in seen:
            seen.add(key)
            uniq.append(([Fraction(x, g) for x in a], Fraction(c, g)))
            if limit is not None and len(uniq) > limit:
                return None
    return uniq


def _fm_feasible(ineqs, k):
    for i in range(k):
        ineqs = _fm_eliminate(ineqs, 0)
    return all(c >= 0 for _, c in ineqs)


def _fm_box(ineqs, k):
    """Integer bounding box [(lo, hi)] of the polyhedron (None when unbounded)."""
    box = []
    for i in range(k):
        cur = ineqs
        for j in range(k - 1, -1, -1):
            if j != i:
                cur = _fm_eliminate(cur, j)
        lo, hi = None, None
        for a, c in cur:           # a[0] * x + c >= 0
            if a[0] > 0:
                b = -c / a[0]
                lo = b if lo is None else max(lo, b)
            elif a[0] < 0:
                b = -c / a[0]
                hi = b if hi is None else min(hi, b)
            elif c < 0:
                return None
        if lo is None or hi is None:
            return None
        box.append((-((-lo) // 1), hi // 1))
    return [(int(lo), int(hi)) for lo, hi in box]


def _iprune_h(pairs):
    """[(row, history)] with integer rows (a_0, ..., a_{n-1}, c) meaning a.x + c >= 0 and
    histories as bit sets of input rows: the same polyhedron without constant rows, and
    without a row implied by a parallel one at least as tight whose history is a subset of
    its own (so Chernikov's rule in _fm_chain stays valid: whatever the dropped row would
    have produced, the kept one produces with a smaller history -- dropping parallel rows
    regardless of history made a random 4 x 9 support cone come out feasible).  With all
    histories 0 this is plain pruning of duplicates and dominated parallel rows.  None if a
    constant row fails (no real points)."""
    best = {}
    for r, hist in pairs:
        g = 0
        for x in r[:-1]:
            g = math.gcd(g, x)
        if g == 0:
            if r[-1] < 0:
                return None
            continue
        key = tuple(x // g for x in r[:-1])
        c = Fraction(r[-1], g)
        lst = best.setdefault(key, [])
        if any(c2 <= c and not h2 & ~hist for c2, h2 in lst):
            continue
        lst[:] = [(c2, h2) for c2, h2 in lst if not (c <= c2 and not hist & ~h2)]
        lst.append((c, hist))
    return [(tuple(x * c.denominator for x in key) + (c.numerator,), hist)
            for key, lst in best.items() for c, hist in lst]


def _iprune(rows):
    """_iprune_h without histories: the rows, or None."""
    res = _iprune_h([(tuple(r), 0) for r in rows])
    return None if res is None else [r for r, _ in res]


def _fm_chain(rows, order):
    """Fourier-Motzkin on integer rows: the variables at the indices `order` eliminated one
    after another (an index refers to the current system); the systems after each step, or
    None as soon as one has no real points.  Chernikov's rule (Kohler): after t eliminations a
    row combined from more than t + 1 input rows is implied by the others and is dropped --
    this, not the pruning of parallel rows, keeps the systems from growing doubly
    exponentially on dense data (a random 17 x 6 system went out of memory without it)."""
    cur = _iprune_h([(tuple(r), 1 << i) for i, r in enumerate(rows)])
    if cur is None:
        return None
    out = []
    for t, j in enumerate(order, 1):
        pos = [(r, hs) for r, hs in cur if r[j] > 0]
        neg = [(r, hs) for r, hs in cur if r[j] < 0]
        nxt = [(r[:j] + r[j + 1:], hs) for r, hs in cur if r[j] == 0]
        for p_, hp in pos:
            pp = p_[:j] + p_[j + 1:]
            for q, hq in neg:
                hs = hp | hq
                if hs.bit_count() > t + 1:
                    continue
                w1, w2 = -q[j], p_[j]
                nxt.append((tuple(w1 * x + w2 * y for x, y in zip(pp, q[:j] + q[j + 1:])), hs))
        cur = _iprune_h(nxt)
        if cur is None:
            return None
        out.append([r for r, _ in cur])
    return out


def _projections(rows, n):
    """[P_0, ..., P_{n-1}]: P_j the projection of {x : rows} onto (x_0, ..., x_j), by
    eliminating the last variable each time (_fm_chain); None if there are no real points."""
    chain = _fm_chain(rows, list(range(n - 1, 0, -1)) + [0])
    if chain is None:
        return None
    return ([_iprune(rows)] + chain[:-1])[::-1]


def _bounds(P, j, x):
    """(lo, hi) for x_j over the rows P in x_0..x_j, given x_0..x_{j-1} (rational); None
    when a row without x_j fails."""
    lo = hi = None
    for r in P:
        rest = r[-1] + sum(r[i] * x[i] for i in range(j))
        a = r[j]
        if a > 0:
            v = Fraction(-rest) / a
            lo = v if lo is None or v > lo else lo
        elif a < 0:
            v = Fraction(rest) / -a
            hi = v if hi is None or v < hi else hi
        elif rest < 0:
            return None
    return lo, hi


def _ipoint(rows, n):
    """A rational point of {x in Q^n : rows}, by Fourier-Motzkin back-substitution; None if
    there is none."""
    proj = _projections(rows, n)
    if proj is None:
        return None
    x = []
    for j in range(n):
        lo, hi = _bounds(proj[j], j, x)
        v = Fraction(0)
        if lo is not None and v < lo:
            v = lo
        if hi is not None and v > hi:
            v = hi
        x.append(v)
    return x


def _recession_span(rows, k):
    """A rational basis of the span of the recession cone {v : a.v >= 0} of the region: the
    null space of its implicit equalities (the cone is full-dimensional in it).  A point v of
    the cone with sum_{i in S} a_i.v >= 1 shows that every row positive at v is not one; when
    there is no such point, the rows left in S are.  At most one feasibility test per row,
    in practice a few -- against one exact null space per (k-1)-subset of the rows before."""
    H = sorted({r[:-1] for r in rows if any(r[:-1])})
    S = set(range(len(H)))
    hom = [a + (0,) for a in H]
    while S:
        s = tuple(sum(H[i][q] for i in S) for q in range(k))
        v = _ipoint(hom + [s + (-1,)], k)
        if v is None:
            break
        S -= {i for i in S if sum(H[i][q] * v[q] for q in range(k)) > 0}
    return _null_vectors([list(H[i]) for i in sorted(S)], k)


def _lattice_points(rows, n):
    """The integer points of the bounded polyhedron {u : rows}, in lexicographic order (u_0
    slowest, as itertools.product over a box), by project-and-lift: the range of u_j comes
    from the projection onto (u_0, ..., u_j) at the chosen u_0, ..., u_{j-1}, so no bounding
    box is scanned."""
    proj = _projections(rows, n)
    if proj is None:
        return []
    out, u = [], []

    def lift(j):
        b = _bounds(proj[j], j, u)
        if b is None:
            return
        lo, hi = b
        if lo is None or hi is None:
            raise RuntimeError("unbounded coset polytope; the recession span was mis-computed")
        for v in range(-((-lo.numerator) // lo.denominator), hi.numerator // hi.denominator + 1):
            u.append(v)
            if j == n - 1:
                out.append(list(u))
            else:
                lift(j + 1)
            u.pop()
    lift(0)
    return out


def _cone_span(ineqs, k):
    """Linear span (rational basis) of the cone {v : a . v >= 0 for all a}: the null space of
    its implicit equalities (_recession_span).  Before 2026.10.21.6 every (k-1)-subset of the
    rows was tried as an extreme ray -- C(m, k-1) exact null spaces, which for
    support_dimension (m ~ 2 h11 + 5 rows) passes 10^5 at h11 = 8 and 10^6 at h11 = 10."""
    rows = []
    for a, _ in ineqs:
        den = lcm(*[Fraction(x).denominator for x in a]) if len(a) else 1
        rows.append(tuple(int(Fraction(x) * den) for x in a) + (0,))
    return _recession_span(rows, k)


def forced_factors(charges, support, negative=(0,)) -> dict:
    """The linear factors that every annihilator with z-support in `support` must carry.

    For L = sum_{a in Z} z^a P_a(theta) with L w0 = 0, the coefficient of z^N is
    sum_a P_a(N - a) c(N - a); where every c(N - a) and c(N) is nonzero, c(N - a) = c(N) G_a(N)
    with G_a a ratio of products of the linear forms D_j(N) - t (D_j(N) = sum_b Q[b][j] N_b,
    the column j of the charge matrix).  The coefficient support of c being full-dimensional,
    those N are Zariski-dense, so sum_a P_a(N - a) G_a(N) = 0 as rational functions of N.
    Clearing the common denominator gives polynomials H_a, each a product of the forms
    D_j(N) - t for t in [m_j, D_j(a) - 1] (j an ordinary column) or [m_j + 1, D_j(a)] (j an
    equation column), m_j = min over Z of D_j(a).  If a form lam divides every H_a except
    H_a0 at least mu times more often than H_a0, then lam^mu divides P_a0(N - a0): a
    unique minimizer a0 of the multiplicity of lam forces the gap (Lemma 'forced' of
    pf_algorithm.tex, r3.8c).

    Returns {a: {(c, t): mu}}: lam(N) = c . N - t ((c, t) with greatest common divisor 1 and
    the first nonzero entry of c positive) divides P_a(N - a) mu times, i.e. P_a(theta) is
    divisible by lam(theta + a)^mu.  Repeated points of `support` count once.
    Checked on all 9467 basis operators of the h11 = 1..5 ledgers (31 Oct 2026): each is
    its own core, and all 30883 forced factors divide."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    Z = list(dict.fromkeys(tuple(int(x) for x in a) for a in support))
    if support_dimension(Q, negative) != h:
        raise ValueError("the coefficient support of the period is not full-dimensional")
    neg = set(negative)
    cols = [tuple(Q[b][j] for b in range(h)) for j in range(ncol)]
    D = {a: [sum(cols[j][b] * a[b] for b in range(h)) for j in range(ncol)] for a in Z}
    out = {a: {} for a in Z}
    if len(Z) < 2:
        return out
    m = [min(D[a][j] for a in Z) for j in range(ncol)]

    def norm(c, t):
        g = 0
        for x in c + (t,):
            g = math.gcd(g, abs(x))
        c, t = tuple(x // g for x in c), t // g
        if next(x for x in c if x) < 0:
            c, t = tuple(-x for x in c), -t
        return c, t
    mult = {}
    for a in Z:
        cnt = {}
        for j in range(ncol):
            if not any(cols[j]):
                continue
            ts = range(m[j] + 1, D[a][j] + 1) if j in neg else range(m[j], D[a][j])
            for t in ts:
                lam = norm(cols[j], t)
                cnt[lam] = cnt.get(lam, 0) + 1
        mult[a] = cnt
    lams = set().union(*(set(c) for c in mult.values()))
    for lam in lams:
        mus = sorted((mult[a].get(lam, 0), a) for a in Z)
        if mus[0][0] < mus[1][0]:
            out[mus[0][1]][lam] = mus[1][0] - mus[0][0]
    return out


def support_core(charges, support, order: int, negative=(0,)) -> tuple:
    """(core, forced): the largest subset of `support` on which every element's forced degree
    (forced_factors) is at most `order`, and the forced factors on it.  Every annihilator of
    theta-order <= order whose z-support lies in `support` has its z-support in the core: an
    element whose forced degree exceeds the order has P_a = 0, and removing it can only
    change the factors forced on the rest, so the removal is repeated until nothing changes.
    On whole rungs nothing is removed (their minima are attained more than once); on small
    supports it prunes, and it gives the theta-ansatz of each z-monomial: P_a(theta) is the
    product of the forced forms lam(theta + a) and a polynomial of degree order - (their
    number)."""
    Z = {tuple(int(x) for x in a) for a in support}
    while True:
        f = forced_factors(charges, Z, negative)
        bad = {a for a in Z if sum(f[a].values()) > order}
        if not bad:
            return frozenset(Z), f
        Z -= bad


def support_dimension(charges, negative=(0,)) -> int:
    """Dimension of the cone {n >= 0 : l_j . n >= 0 for every divisor column j}, the part of
    the period's support cone S in the orthant.  It is h11 when the dual basis is effective
    (identity block, MUM charts); when it is smaller nothing of positive degree is ever ruled
    out by rows.  It is not condition (a), S inside the orthant: a chart can have S meet the
    orthant in dimension h11 and still leave it (P^1 x P^3[2,4] in the rows l_1 + l_2, l_2,
    Reviewer C) -- support_in_orthant() tests (a)."""
    rows = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(rows), len(rows[0])
    neg = set(negative)
    ineqs = [([Fraction(int(i == p)) for p in range(h)], Fraction(0)) for i in range(h)]
    ineqs += [([Fraction(rows[a][j]) for a in range(h)], Fraction(0))
              for j in range(ncol) if j not in neg]
    return len(_cone_span(ineqs, h))


def _orthant_escape(charges, negative=(0,), spare: bool = False):
    """A point of the support cone S = {n : x_j(n) = l_j . n >= 0 for every divisor column j}
    outside the orthant, as (i, j, n) with n_i <= -1 (j None); with spare=True also a point
    with n_i <= -1 and x_k(n) >= 0 for every divisor column k but one, j.  None when there is
    none.  Each question is the feasibility of h + 1 rational inequalities in h unknowns
    (Fourier-Motzkin, exact); a rational point scales to an integer one, so the answers hold
    over Z^h.  h (m + 1) questions in all with spare=True, m the number of divisor columns."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    neg = set(negative)
    div = [j for j in range(ncol) if j not in neg]
    col = {j: tuple(Q[a][j] for a in range(h)) for j in div}
    for skip in [None] + (div if spare else []):
        for i in range(h):
            rows = [col[k] + (0,) for k in div if k != skip]
            rows.append(tuple(-int(a == i) for a in range(h)) + (-1,))      # -n_i - 1 >= 0
            v = _ipoint(rows, h)
            if v is not None:
                den = 1
                for x in v:
                    den = den * Fraction(x).denominator // math.gcd(den, Fraction(x).denominator)
                return i, skip, tuple(int(Fraction(x) * den) for x in v)
    return None


def support_in_orthant(charges, negative=(0,)) -> bool:
    """Condition (a) of the module docstring: the period's support cone S = {n : l_j . n >= 0
    for every divisor column j} lies in the orthant of the chart `charges`, so that the sum
    over n >= 0 is the fundamental period (the series a certificate is about).  Equivalently
    every unit vector is a nonnegative combination of the divisor columns.  True in every MUM
    chart (S lies in the Mori cone) and in a chart with an identity block; support_dimension()
    == h11 is weaker (1.0.0rc1, Reviewer C)."""
    return _orthant_escape(charges, negative) is None


def star_condition(charges, negative=(0,)) -> bool:
    """Condition (*) of Theorem 'the interior identity in a nef chart' (pf_note): every
    n in Z^h outside the orthant has x_j(n) < 0 for at least two divisor columns j.  It
    implies condition (a), and holds in every chart nef with respect to the Mori cone of a
    toric phase or the cap (the theorem); tested here from the charges alone, by h (m + 1)
    feasibility questions, so a record that stores it does not depend on the Mori cone
    CYTools returned (recorded with each class since 1.0.0rc1, Reviewer C).  Nothing that
    "proven" means rests on it: it is what lets a certified operator be checked against
    every period without Lemma 'the monodromy is irreducible'."""
    return _orthant_escape(charges, negative, spare=True) is None


def _extreme_rays(ineqs, k) -> list:
    """Primitive integer extreme rays of the pointed cone {v : a . v >= 0 for a in ineqs}."""
    out = []
    for sub in itertools.combinations(range(len(ineqs)), k - 1):
        ns = _null_vectors([ineqs[i] for i in sub], k)
        if len(ns) != 1:
            continue
        for sgn in (1, -1):
            v = [sgn * x for x in ns[0]]
            if any(v) and all(sum(a * x for a, x in zip(r, v)) >= 0 for r in ineqs):
                g = 0
                for x in v:
                    g = _igcd(g, x)
                v = tuple(x // g for x in v)
                if v not in out:
                    out.append(v)
                break
    return out


def _lattice_coordinates(Q, rel):
    """y with y^T Q = rel (Q a lattice basis of the relation lattice); None if rel is
    not an integer combination of the rows."""
    h, ncol = len(Q), len(Q[0])
    M = [[Fraction(Q[a][j]) for a in range(h)] + [Fraction(rel[j])] for j in range(ncol)]
    r = 0
    for c in range(h):
        p = next((i for i in range(r, ncol) if M[i][c] != 0), None)
        if p is None:
            return None
        M[r], M[p] = M[p], M[r]
        M[r] = [x / M[r][c] for x in M[r]]
        for i in range(ncol):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    y = [M[i][h] for i in range(h)]
    if any(M[i][h] != 0 for i in range(h, ncol)) or any(v.denominator != 1 for v in y):
        return None
    return [int(v) for v in y]


def support_chart(charges, negative=(0,)):
    """The densest chart for the period: if the support cone {n : c(n) can be nonzero} of
    the chart `charges` is simplicial and unimodular, return (Q', R) with Q' = R Q, the
    rows of R its primitive extreme rays (in the coordinates of `charges`).  In Q' the
    support is the whole orthant -- every exponent carries a nonzero coefficient -- so
    the unisolvence depth u_k equals k and an operator cannot pass shallow rows and fail
    deep ones.  Returns None when the cone is not simplicial and unimodular.

    Q' satisfies condition (a) but usually not (b): z = 0 is then not a MUM point, so
    the chart is for the answer over C(z) (chart-independent; transport the result with
    PFOperator.change_chart(chart_change_matrix(Q', Q_mum))), not for initial forms.
    Example: for the h11 = 5 model of the note's Example 'thin' the support in the MUM
    chart first reaches n_0 = k at |n| = 26k; in Q' its first layers have 1, 5, 15, 35
    points -- all of them -- and u_2 drops from about 52 to 2."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    neg = set(negative)
    cols = [[Q[a][j] for a in range(h)] for j in range(ncol)]
    ineqs = [([-x for x in cols[j]] if j in neg else list(cols[j])) for j in range(ncol)]
    ineqs += [[int(i == a) for i in range(h)] for a in range(h)]
    R = _extreme_rays(ineqs, h)
    if len(R) != h or abs(_det_frac([list(r) for r in R])) != 1:
        return None
    R = sorted(R, key=lambda r: (sum(r), r))
    Qd = [[sum(r[a] * Q[a][j] for a in range(h)) for j in range(ncol)] for r in R]
    return Qd, [tuple(r) for r in R]


def support_density(charges, degree: int, negative=(0,)) -> int:
    """Number of support points of the period with |n| <= degree in the chart `charges`:
    how many rows a series search finds per layer, and the measure dense_chart maximizes."""
    return len(support_points(charges, degree, negative))


def dense_chart(charges, negative=(0,), degree: int | None = None, extra_rays=()):
    """The densest chart for the period among the unimodular simplicial cones that contain
    its support cone S = {n : c(n) can be nonzero}, with generators drawn from the extreme
    rays of S and the unit vectors of the chart `charges` (plus `extra_rays`): (Q', R) with
    Q' = R Q, the rows of R the generators (coordinates of `charges`), or None when no such
    cone exists among the candidates.  When S itself is simplicial and unimodular this is
    support_chart (the support becomes the whole orthant).  Otherwise the cone chosen is the
    one with the most support points up to |n'| <= degree (default 2h + 2) in the new
    coordinates n' = R^{-T} n, i.e. the fewest exponents with c = 0; ties go to the chart
    with the smaller row sums, then lexicographically, so the choice is deterministic.

    Every chart returned satisfies condition (a) (the orthant contains the support) and has
    l_e <= 0 in each equation column e, so GLSMPeriod, the search and the certificate work in
    it.  It usually fails (b): z = 0 is not a MUM point there, so it is for the answer over
    C(z), which is chart-independent (transport with change_chart), not for initial forms.
    It cuts the unisolvence depth of series rows -- what makes thin MUM charts slow -- but
    it does not, in general, lower the z-degrees of the generators (the h11 = 4 model of
    the development note has three order-2 generators of degree > 5 in its MUM chart and
    > 5 in its densest chart alike)."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    if degree is None:
        degree = 2 * h + 2
    neg = set(negative)
    cols = [[Q[a][j] for a in range(h)] for j in range(ncol)]
    ineqs = [([-x for x in cols[j]] if j in neg else list(cols[j])) for j in range(ncol)]
    ineqs += [[int(i == a) for i in range(h)] for a in range(h)]
    rays_S = _extreme_rays(ineqs, h)
    if not rays_S:
        return None
    cands = list(rays_S)
    for v in [tuple(int(i == a) for i in range(h)) for a in range(h)] + [tuple(r) for r in extra_rays]:
        if v not in cands:
            cands.append(v)
    best = None
    for sub in itertools.combinations(cands, h):
        R = [list(r) for r in sub]
        if abs(_det_frac(R)) != 1:
            continue
        Rinv = _inv_frac(R)
        # cone(rows of R) must contain S: every ray of S has nonnegative coordinates
        if any(sum(Rinv[a][r] * ray[a] for a in range(h)) < 0 for ray in rays_S for r in range(h)):
            continue
        Qd = [[sum(R[r][a] * Q[a][j] for a in range(h)) for j in range(ncol)] for r in range(h)]
        if any(row[e] > 0 for row in Qd for e in neg):
            continue
        key = (-support_density(Qd, degree, negative), sum(sum(r) for r in R), tuple(sorted(sub)))
        if best is None or key < best[0]:
            best = (key, Qd, [tuple(r) for r in sorted(sub, key=lambda r: (sum(r), r))])
    if best is None:
        return None
    _, Qd, R = best
    Qd = [[sum(r[a] * Q[a][j] for a in range(h)) for j in range(ncol)] for r in R]
    return Qd, R


def chart_change_matrix(Q_old, Q_new) -> list:
    """N with Q_old = N Q_new, for two charge matrices of the same relation lattice;
    raises if the rows of Q_new do not span the lattice of the rows of Q_old."""
    Q_new = [tuple(int(x) for x in r) for r in Q_new]
    N = []
    for row in Q_old:
        y = _lattice_coordinates(Q_new, tuple(int(x) for x in row))
        if y is None:
            raise ValueError(f"row {tuple(row)} is not an integer combination of the new rows")
        N.append(y)
    if abs(int(_det_frac(N))) != 1:
        raise ValueError("the two charge matrices span different lattices")
    return N


def graver_monomials(charges, bound: int = 3) -> frozenset:
    """z-monomials of the box operators of the Graver basis of the relation lattice
    (conformally minimal lattice elements), over coefficient vectors with |m_a| <= bound
    in the given (MUM) basis.  Returns the set {0} + {m+, m-}, usable as the `zdeg` of
    search().

    The minimal elements of the box are found by scanning it in order of increasing
    l1-norm of the relation vector and comparing each element only with the minimal
    ones already found.  This is exact: if some box element u is conformally below l,
    then so is a minimal box element w (the order is well founded on a finite set), and
    w has smaller norm, so it is already in the list.  The result is the same as
    comparing every pair, at |box| x |Graver| instead of |box|^2 cost -- about 40 s ->
    under a second for h11 = 5.

    "Minimal" is among the box's vectors: a vector with a lattice vector below it whose
    coefficients leave the box is kept although it is not a Graver element (6 of the 4897
    h11 = 5 classes, 1-2 Nov; harmless -- the set only grows).  graver_elements_scan(...,
    exact=True) drops those (r3.10k)."""
    return _lattice_monomials(charges, graver_elements_scan(charges, bound))


def graver_elements_scan(charges, bound: int = 3, exact: bool = False) -> list:
    """The elements graver_monomials keeps -- the vectors of the box |m_a| <= bound minimal
    among the box's vectors -- as coefficient vectors m (m . Q = l), one of each +- pair, in
    the scan's order (increasing l1-norm of l).

    exact=True (r3.10k, graver_source="scan-exact") drops the vectors that are not Graver
    elements, so that the result is exactly the Graver elements with max |m_a| <= bound:
    v is one iff no lattice vector u other than 0 and v lies conformally below it (u_j v_j >= 0,
    |u_j| <= |v_j|).  Such u are found by fixing h columns J with Q_J invertible where v is
    smallest, running u_J over prod [0, |v_j|] (signed like v) and keeping the integral
    m = u_J Q_J^-1 (_conformal_below).  On an export of 4ti2's Graver bases (2 Nov) it equals
    4ti2's elements in the box in 106 of 106 h11 = 5 classes, the 6 with non-Graver vectors
    among them, at 0.68 s against the scan's 0.26 s a class."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    elems = {}
    for m in itertools.product(range(-bound, bound + 1), repeat=h):
        if any(m):
            elems[tuple(sum(m[a] * Q[a][j] for a in range(h)) for j in range(ncol))] = m

    def conformal_leq(u, v):
        return all(x == 0 or (x * y > 0 and abs(x) <= abs(y)) for x, y in zip(u, v))
    graver = []
    for l in sorted(elems, key=lambda v: sum(abs(x) for x in v)):
        if any(w != l and conformal_leq(w, l) for w in graver):
            continue
        graver.append(l)
    out, seen = [], set()
    below = _conformal_below(Q) if exact else None
    for l in graver:
        m = elems[l]
        m = max(m, tuple(-x for x in m))                    # one of the pair
        if m in seen:
            continue
        seen.add(m)
        if below is not None and below(l):
            continue
        out.append(m)
    return out


def _conformal_below(Q):
    """A test v -> True iff some lattice vector u (an integer combination of the rows of Q)
    other than 0 and v lies conformally below the relation vector v: then v is not a Graver
    element.  For every h-subset J of the columns with Q_J invertible the adjugate and the
    determinant are computed once (numpy, checked exactly); for v the J with the fewest
    candidates prod (|v_j| + 1) is used, and u_J runs over that box, signed like v."""
    import numpy as np

    A = np.array(Q, dtype=np.int64)
    h, n = A.shape
    inverses = []
    for J in itertools.combinations(range(n), h):
        M = A[:, J]
        d = int(round(np.linalg.det(M.astype(float))))
        if not d:
            continue
        adj = np.rint(np.linalg.inv(M.astype(float)) * d).astype(np.int64)
        if not np.array_equal(M @ adj, d * np.eye(h, dtype=np.int64)):
            adj = np.array([[int(x) for x in row] for row in _adjugate_exact(M.tolist())],
                           dtype=np.int64)
        inverses.append((J, adj, d))
    if not inverses:
        raise ValueError("the charge rows do not have full rank")

    def below(v):
        v = np.array(v, dtype=np.int64)
        J, adj, d = min(inverses, key=lambda t: math.prod(abs(int(v[j])) + 1 for j in t[0]))
        ranges = [range(0, int(v[j]) + 1) if v[j] >= 0 else range(int(v[j]), 1) for j in J]
        U = np.array(list(itertools.product(*ranges)), dtype=np.int64)
        num = U @ adj                                       # m * det, one row per candidate
        ok = np.all(num % d == 0, axis=1)
        if not ok.any():
            return False
        W = (num[ok] // d) @ A                              # the whole u
        conf = np.all((W * v >= 0) & (np.abs(W) <= np.abs(v)), axis=1)
        other = np.any(W != 0, axis=1) & np.any(W != v, axis=1)
        return bool(np.any(conf & other))
    return below


def _adjugate_exact(M):
    """adj(M) of a square integer matrix, exactly (cofactors by Fraction elimination)."""
    k = len(M)
    out = [[0] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            minor = [[M[r][c] for c in range(k) if c != i] for r in range(k) if r != j]
            out[i][j] = (-1) ** (i + j) * int(_det_frac(minor)) if minor else 1
    return out


def _lattice_monomials(charges, vectors) -> frozenset:
    """{0} + {m+, m-} for lattice vectors given as relation vectors or coefficient
    vectors w.r.t. the rows of `charges`."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h = len(Q)
    mons = {(0,) * h}
    for v in vectors:
        v = tuple(int(x) for x in v)
        m = v if len(v) == h else _lattice_coordinates(Q, v)
        if m is None:
            raise ValueError(f"{v} is not in the lattice spanned by the charge rows")
        mons.add(tuple(max(x, 0) for x in m))
        mons.add(tuple(max(-x, 0) for x in m))
    return frozenset(mons)


def _4ti2_executable(kind: str, exe: str | None = None):
    """Path to 4ti2's `markov` / `graver` program: `exe` if given (a path, or a name on the
    PATH), else the copy installed in the running environment, e.g. by conda-forge's 4ti2
    package.  Copies elsewhere on the PATH (a Homebrew 4ti2, say) are deliberately not
    used: the programs toricpf runs come from the environment it is installed in."""
    import os
    import shutil
    import sys

    if exe:
        return shutil.which(exe)
    d = os.path.join(sys.prefix, "bin")
    for n in (kind, f"4ti2-{kind}", f"4ti2_{kind}"):
        p = os.path.join(d, n)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


_4TI2_FAILED = {}       # 4ti2 program path -> how it first failed (each is reported once)


def _exit_status(rc: int) -> str:
    """'exit status 134 (SIGABRT: it aborted or crashed)' and the like."""
    import signal

    sig = -rc if rc < 0 else rc - 128 if rc > 128 else None
    try:
        name = signal.Signals(sig).name if sig else None
    except ValueError:
        name = None
    if rc < 0:
        return f"killed by {name or f'signal {-rc}'}"
    return f"exit status {rc}" + (f" ({name}: it aborted or crashed)" if name else "")


def _4ti2_failed(prog: str, kind: str, what: str, stderr: str = "", tmp: str | None = None):
    """Report a failed 4ti2 run (once per program) and return None, so that the caller
    falls back to the Graver set computed here."""
    if prog not in _4TI2_FAILED:
        _4TI2_FAILED[prog] = what
        lines = [s.strip() for s in (stderr or "").splitlines() if s.strip()]
        said = " / ".join(lines[-4:])
        if tmp:
            said = said.replace(tmp, "<tmp>")
        said = f"; it printed: {said}" if said else "; it printed nothing"
        warnings.warn(f"4ti2's {kind} program {prog} failed: {what}{said}.  toricpf uses "
                      "its own Graver set instead, which contains a Markov basis: the "
                      "answers are still proven, but a search past the Mori rung is "
                      "larger and slower.  (Reported once per program.)",
                      RuntimeWarning, stacklevel=3)
    return None


def markov_basis_4ti2(charges, kind: str = "markov", exe: str | None = None) -> list | None:
    """Markov ('markov') or Graver ('graver') basis of the relation lattice spanned by
    the rows of `charges` (www.4ti2.de).  Uses 4ti2's command-line program installed
    in the running environment (see _4ti2_executable), or `exe`; nothing in toricpf
    installs it.  Returns the basis as relation vectors, or None without 4ti2 or when
    the program fails (then markov_monomials() falls back to graver_monomials(),
    computed here in Python; a failure is reported once per program, in a warning
    that quotes what the program printed).

    NOTE: a Markov basis is enough for the GKZ part of the ideal (Proposition
    'markov box operators') but is NOT always enough for HKTY's supplement -- see the
    counterexample in the note.  markov_monomials() is therefore the smallest sensible
    ansatz, not a safe one; escalate to graver_monomials() when the rank certificate
    does not close."""
    import os
    import subprocess
    import tempfile

    Q = [tuple(int(x) for x in r) for r in charges]
    prog = _4ti2_executable(kind, exe)
    if prog is None:
        return None
    ext = {"markov": "mar", "graver": "gra"}[kind]
    with tempfile.TemporaryDirectory() as d:
        base = os.path.join(d, "L")
        with open(base + ".lat", "w") as f:               # a lattice basis as rows
            f.write(f"{len(Q)} {len(Q[0])}\n")
            f.writelines(" ".join(map(str, r)) + "\n" for r in Q)
        try:
            run = subprocess.run([prog, "-q", base], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, text=True, errors="replace")
        except OSError as e:                              # not executable, bad interpreter
            return _4ti2_failed(prog, kind, str(e))
        if run.returncode != 0:
            return _4ti2_failed(prog, kind, _exit_status(run.returncode), run.stderr, d)
        try:
            with open(f"{base}.{ext}") as f:
                m, n = map(int, f.readline().split())
                return [tuple(int(x) for x in f.readline().split()) for _ in range(m)]
        except (OSError, ValueError) as e:                # no output, or not 4ti2's format
            return _4ti2_failed(prog, kind, f"no readable .{ext} file ({e})", run.stderr, d)


def four_ti_2_available() -> dict:
    """Which 4ti2 programs this environment provides: {'markov_exe': path or None,
    'graver_exe': path or None} (copies elsewhere on the PATH are not used).  Without
    them markov_monomials() is the (larger) Graver set that graver_monomials() computes
    here.  Found is not the same as working: a program that fails is reported in a
    warning when it is first used.  four_ti_2_info() says the same without the paths."""
    return {"markov_exe": _4ti2_executable("markov"), "graver_exe": _4ti2_executable("graver")}


def four_ti_2_info() -> dict:
    """What a record and solve()'s banner say about 4ti2, without paths (1.0.0rc1: records are
    published): {'markov': bool, 'graver': bool, 'version': the version of this environment's
    conda package of 4ti2, or None}.  Which 4ti2 is installed decides the Markov rung, and
    so the presentation of a basis (not its fingerprint)."""
    have = four_ti_2_available()
    return {"markov": have["markov_exe"] is not None, "graver": have["graver_exe"] is not None,
            "version": _4ti2_version()}


def _4ti2_version():
    """The version of the 4ti2 that conda installed in this environment (conda-meta), or None."""
    import glob
    import json
    import os
    import sys
    for f in sorted(glob.glob(os.path.join(sys.prefix, "conda-meta", "4ti2-*.json"))):
        try:
            with open(f, encoding="utf-8") as fh:
                return json.load(fh).get("version")
        except (OSError, ValueError):
            continue
    return None


def markov_monomials(charges, bound: int = 3) -> frozenset:
    """z-monomials for the 'degree 1 in a Markov basis' ansatz: from 4ti2's Markov
    basis when available, else from the brute-force Graver basis (graver_monomials),
    which contains a Markov basis and gives a larger but still valid monomial set."""
    basis = markov_basis_4ti2(charges, "markov")
    if basis is None:
        return graver_monomials(charges, bound)
    return _lattice_monomials(charges, basis)


def graver_monomials_4ti2(charges, bound: int = 3) -> frozenset:
    """z-monomials {0} + {m+, m-} of the whole Graver basis of the relation lattice, from
    4ti2's `graver` program: solve(graver_source="4ti2"), r3.9f, experimental.

    graver_monomials(charges, bound) finds exactly the Graver elements inside the box
    |m_a| <= bound of the chart -- no more, no fewer (graver_compare.py, 26 classes of
    h11 = 4 and 5, 1 Nov) -- but the box can miss most of them: it held all of them in 3
    of those classes and a sixth of them (21 of 132) in f7be6f970af0, whose ladder then
    needed markov^2 to degree 90.  4ti2 took about a tenth of the scan's time there, and
    the scan's 7^h box grows out of reach from about h11 = 7-8.  Without a working 4ti2
    `graver` program the scan is returned, with a warning."""
    basis = markov_basis_4ti2(charges, "graver")
    if basis is None:
        warnings.warn("graver_source='4ti2': no working 4ti2 graver program in this environment; "
                      f"the Graver set is the scan of the box |m_a| <= {bound}", stacklevel=2)
        return graver_monomials(charges, bound)
    return _lattice_monomials(charges, basis)


# r3.10k: the Graver sources of solve(graver_source=...) -- the box scan (the default), 4ti2's
# whole basis (r3.9f), 4ti2's elements inside the box, the scan without its non-Graver vectors
GRAVER_SOURCES = ("scan", "4ti2", "4ti2-box", "scan-exact")


def graver_elements_4ti2(charges) -> list | None:
    """4ti2's whole Graver basis of the relation lattice as coefficient vectors m (m . Q = l),
    one of each +- pair, by max |m_a| and then |m|; None without a working `graver` program
    (r3.10k)."""
    basis = markov_basis_4ti2(charges, "graver")
    if basis is None:
        return None
    Q = [tuple(int(x) for x in r) for r in charges]
    out = set()
    for v in basis:
        v = tuple(int(x) for x in v)
        m = v if len(v) == len(Q) else _lattice_coordinates(Q, v)
        if m is None:
            raise ValueError(f"{v} is not in the lattice spanned by the charge rows")
        m = tuple(int(x) for x in m)
        if any(m):
            out.add(max(m, tuple(-x for x in m)))
    return sorted(out, key=lambda m: (max(abs(x) for x in m), sum(abs(x) for x in m), m))


def graver_monomials_radius(charges, radius: int | None = 3, elements=None) -> frozenset | None:
    """{0} + {m+, m-} of the Graver elements with max |m_a| <= radius in this chart (radius None:
    all of them), from 4ti2's basis (graver_elements_4ti2) or the given coefficient vectors;
    None without 4ti2.  radius = 3 is graver_source="4ti2-box" (r3.10k (a)): the scan's set in
    4891 of the 4897 h11 = 5 classes, the other 6 being the scan's non-Graver vectors;
    radius None is the whole rung's set, (b)."""
    E = graver_elements_4ti2(charges) if elements is None else elements
    if E is None:
        return None
    if radius is not None:
        E = [m for m in E if max(abs(x) for x in m) <= radius]
    return _lattice_monomials(charges, E)


def mixed_square_submatrix(charges):
    """Fischer-Shapiro test for a lattice basis (the rows of `charges`): a square
    submatrix of the (points x basis) matrix every row of which has entries of both
    signs, as (point indices, row indices), or None.  The lattice-basis ideal equals
    the toric ideal (B is a Markov basis) iff there is none."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    cols = [[Q[a][j] for a in range(h)] for j in range(ncol)]
    for s in range(2, h + 1):
        for pts in itertools.combinations(range(ncol), s):
            for cs in itertools.combinations(range(h), s):
                if all(any(cols[j][c] > 0 for c in cs) and any(cols[j][c] < 0 for c in cs)
                       for j in pts):
                    return pts, cs
    return None


def lattice_basis_is_markov(charges) -> bool:
    """True iff the rows of `charges` (a lattice basis) generate the toric ideal, i.e.
    iff the GKZ system is generated by their box operators (Fischer-Shapiro)."""
    return mixed_square_submatrix(charges) is None


def check_mum_basis(charges, mori_rays) -> list:
    """Raise unless the rows of `charges` are a lattice basis whose cone contains the
    Mori cone; returns the coefficient vectors of the rays in that basis.  This is the
    condition for z = 0 to be a MUM point (dual basis nef); support_in_orthant() checks
    the weaker condition (a), that the series is the fundamental period.  With mori_rays
    the caller's (solve(charges=)), the conclusion is only as good as the rays."""
    Q = [tuple(int(x) for x in r) for r in charges]
    ncol = len(Q[0])
    coords = []
    for r in mori_rays:
        r = tuple(int(x) for x in r)
        if len(r) == ncol - 1:
            r = (-sum(r),) + r
        m = _lattice_coordinates(Q, r)
        if m is None:
            raise ValueError(f"Mori ray {r} is not an integer combination of the rows: "
                             f"the rows are not a lattice basis of the relation lattice")
        if min(m) < 0:
            raise ValueError(f"Mori ray {r} has coefficients {m} in this basis: the cone of "
                             f"the rows does not contain the Mori cone, so z = 0 is not a MUM "
                             f"point.  Use mum_setup(charges, mori_rays).")
        coords.append(tuple(m))
    return coords


# ---- unimodular subcones of the Kahler cone --------------------------------------------

def parallelepiped_points(gens) -> list:
    """The nonzero lattice points of the half-open fundamental parallelepiped
    {sum mu_i v_i : 0 <= mu_i < 1} of the simplicial cone spanned by h linearly
    independent integer vectors v_i (there are |det| - 1 of them; they are the
    elements of Z^h / (sum Z v_i)).  Each one is a candidate generator of a unimodular
    subcone (stellar subdivision, Cox-Little-Schenck 11.1.9).

    The order is that of a Python set of the group elements as tuples of Fractions, which
    the MUM chart census inherits (chart 0 is the first chart in it).  Since r3.10l the group
    is walked in integers (d mu mod d, d = |det|) and the set holds tuples of the Fractions'
    hashes in the same insertion order -- the same hash table, so the same order (3284 of 3284
    cones the same list: 1284 of four h11 = 6 classes and 2000 random ones), 8.5x faster on the
    real cones.  The adjugate comes from numpy and is checked exactly (adj . G = det I), else
    from Fractions."""
    h = len(gens)
    gens = [tuple(int(x) for x in g) for g in gens]
    adj = d_signed = None
    try:
        import numpy as np
    except ImportError:                                            # pragma: no cover
        np = None
    if np is not None:
        try:
            A = np.array(gens, dtype=float).T                      # columns = gens
            det = float(np.linalg.det(A))
            d_signed = int(round(det))
            if d_signed != 0 and abs(det - d_signed) < 1e-6:
                adj = np.rint(d_signed * np.linalg.inv(A)).astype(np.int64)
                Ai = np.array(gens, dtype=np.int64).T
                if not (adj @ Ai == d_signed * np.eye(h, dtype=np.int64)).all():
                    adj = None                                     # rounding failed: exact path
        except (np.linalg.LinAlgError, OverflowError, ValueError):  # pragma: no cover
            adj = None
    if adj is None:
        G = [[Fraction(gens[i][j]) for i in range(h)] for j in range(h)]     # columns = gens
        d_signed = int(_det_frac(G))
        if abs(d_signed) <= 1:
            return []
        Ginv = _inv_frac(G)
        cols = [[int(Ginv[r][i] * d_signed) for r in range(h)] for i in range(h)]
    else:
        cols = [[int(adj[r][i]) for r in range(h)] for i in range(h)]
    d = abs(d_signed)
    if d <= 1:
        return []
    sgn = 1 if d_signed > 0 else -1
    gens_mod = []
    for i in range(h):                                 # d * (column i of G^-1) mod d
        k = tuple((sgn * cols[i][r]) % d for r in range(h))
        if any(k):
            gens_mod.append(k)
    zero = (0,) * h
    order, seen, frontier = [zero], {zero}, [zero]
    while frontier:
        new = []
        for x in frontier:
            for g in gens_mod:
                y = tuple((a + b) % d for a, b in zip(x, g))
                if y not in seen:
                    seen.add(y)
                    order.append(y)
                    new.append(y)
        frontier = new
    assert len(order) == d
    H = [hash(Fraction(x, d)) for x in range(d)]      # hash(int H) == H: the same table
    back, group = {}, set()
    for k in order:
        t = tuple(H[x] for x in k)
        group.add(t)
        back[t] = k
    pts = []
    for t in group:
        k = back[t]
        if any(k):
            v = [sum(k[i] * gens[i][j] for i in range(h)) for j in range(h)]
            assert all(x % d == 0 for x in v)
            pts.append(tuple(x // d for x in v))
    return pts


def unimodular_subcone(gens, limit: int = 50) -> list:
    """Unimodular simplicial subcones (lists of h lattice vectors with det +-1) inside
    the cone spanned by `gens`, by stellar subdivision: start from a simplicial subcone
    of the rays; while its multiplicity d > 1, replace one ray by a parallelepiped point
    (the multiplicity drops to mu_i d < d).  All descent paths are explored (bounded
    by `limit` results), so the caller can pick the ones meeting the l_0 <= 0
    convention.  Always finds at least one (Lemma: every full-dimensional rational cone
    has a unimodular triangulation)."""
    gens = [tuple(int(x) for x in g) for g in gens]
    h = len(gens[0])
    start = []
    for g in gens:
        if _rank_frac(start + [list(g)]) > len(start):
            start.append(list(g))
        if len(start) == h:
            break
    if len(start) < h:
        raise ValueError("the generators do not span a full-dimensional cone")
    out, seen = [], set()
    stack = [tuple(tuple(v) for v in start)]
    while stack and len(out) < limit:
        cone = stack.pop()
        if cone in seen:
            continue
        seen.add(cone)
        d = abs(int(_det_frac(cone)))
        if d == 1:
            out.append(list(cone))
            continue
        Ginv = _inv_frac([[cone[i][j] for i in range(h)] for j in range(h)])
        for v in parallelepiped_points(cone):
            mu = [sum(Ginv[r][j] * v[j] for j in range(h)) for r in range(h)]
            for i in range(h):
                if mu[i] > 0:
                    new = tuple(cone[:i]) + (v,) + tuple(cone[i + 1:])
                    stack.append(new)
    return out


def _screened_combinations(cands, h: int, Q, negative=(0,), screen_origin: bool = True,
                           chunk: int = 1 << 16):
    """The h-subsets of `cands` in the order of itertools.combinations(cands, h), minus
    those that are certainly not MUM bases: |det X| != 1, or (screen_origin) a positive
    entry in X^-T q_e for an equation column e (q_e the column of Q) -- the l_e <= 0 test of
    mum_bases.  Decided in floating point by numpy, a batch at a time, and only where the
    verdict is unambiguous (within 0.25 of an integer: the entries are exact integers when
    det = +-1), so the survivors include every MUM basis and come in the same order;
    mum_bases' exact test decides on them.  Without numpy (not a dependency of toricpf;
    CYTools brings it), or for h < 3, every combination.  On the h11 = 5 class 175f4c36835c
    (49 candidates, the first basis at combination 412724 of 1906884) this takes the search
    for the first chart from 50 s to under a second."""
    try:
        import numpy as np
    except ImportError:                                # pragma: no cover - numpy is everywhere
        yield from itertools.combinations(cands, h)
        return
    n, s = len(cands), 3                               # s: the suffix enumerated by numpy
    if h < s or n < h:
        yield from itertools.combinations(cands, h)
        return
    C = np.array([[float(x) for x in v] for v in cands])                     # n x h
    qs = [np.array([float(Q[b][e]) for b in range(h)]) for e in negative] if screen_origin else []

    def suffixes(first):
        """The triples (i, j, k), first <= i < j < k < n, in lexicographic order, a block of
        equal i at a time (r3.10l: before, the whole C(n, 3) table was built up front -- about
        36 GB as Python tuples at n = 1310)."""
        for i in range(first, n - 2):
            jj, kk = np.triu_indices(n - i - 1, k=1)
            if len(jj):
                yield np.column_stack([np.full(len(jj), i, dtype=np.intp),
                                       jj.astype(np.intp) + i + 1, kk.astype(np.intp) + i + 1])

    def batches(first):
        buf, size = [], 0
        for blk in suffixes(first):
            buf.append(blk)
            size += len(blk)
            while size >= chunk:
                allb = np.concatenate(buf) if len(buf) > 1 else buf[0]
                yield allb[:chunk]
                rest = allb[chunk:]
                buf, size = ([rest] if len(rest) else []), len(rest)
        if size:
            yield np.concatenate(buf) if len(buf) > 1 else buf[0]

    # chunk: rows per numpy batch (65536: <= 13 MB of matrices at h = 5)
    for prefix in itertools.combinations(range(n - s), h - s):
        for rows in batches(prefix[-1] + 1 if prefix else 0):
            idx = np.concatenate([np.broadcast_to(np.array(prefix, dtype=np.intp), (len(rows), h - s)),
                                  rows], axis=1) if prefix else rows
            X = C[idx]                                 # batch x h x h, row a = candidate a
            det = np.linalg.det(X)
            rd = np.rint(det)
            sure = np.abs(det - rd) < 0.25
            keep = ~(sure & (np.abs(rd) != 1))
            unit = np.nonzero(keep & sure)[0]          # |det| = 1: X^T y = q_e is solvable
            if len(unit) and qs:
                XT = np.transpose(X[unit], (0, 2, 1))
                bad = np.zeros(len(unit), dtype=bool)
                for q in qs:
                    y = np.linalg.solve(XT, np.broadcast_to(q, (len(unit), h))[..., None])[..., 0]
                    ry = np.rint(y)
                    bad |= ((np.abs(y - ry) < 0.25) & (ry > 0)).any(axis=1)
                keep[unit[bad]] = False
            for i in np.nonzero(keep)[0]:
                yield tuple(cands[j] for j in idx[i])


class ChartSearchTooLarge(ValueError):
    """The census would pass a bound given to mum_bases (max_points, max_nodes): raised before
    the work, or when the search reaches the bound, so the caller can take another chart
    (mum_setup(chart_fallback="cones"), r3.10l)."""

    def __init__(self, what: str, size: int, bound: int):
        super().__init__(f"MUM chart census: {what} {size} > {bound}")
        self.what, self.size, self.bound = what, size, bound


def census_size(K, h: int) -> dict:
    """The census's size before it is built, from the Kahler rays K (dual coordinates): the
    full-rank h-subsets of the rays, their parallelepiped points counted with repetition
    (sum of |det| - 1, the work of the candidate list) and the largest |det|.  numpy
    determinants, a batch at a time (C(26, 6) = 230230 of them in 0.3 s); exact for the small
    integer entries of Kahler rays.  Invariant under a change of basis, so the same in every
    chart of the class."""
    import numpy as np
    A = np.array([[float(x) for x in v] for v in K])
    full = points = largest = 0
    it = itertools.combinations(range(len(K)), h)
    while True:
        block = list(itertools.islice(it, 200_000))
        if not block:
            break
        d = np.abs(np.rint(np.linalg.det(A[np.array(block, dtype=np.intp)]))).astype(np.int64)
        d = d[d > 0]
        full += len(d)
        points += int((d - 1).sum())
        largest = max(largest, int(d.max()) if len(d) else 0)
    return {"rays": len(K), "full_rank_subsets": full, "points": points, "largest_det": largest}


def _census_candidates(K, h: int, start=None) -> list:
    """mum_bases' candidate list: the Kahler rays, then the parallelepiped points of every
    full-rank h-subset of them in itertools.combinations order, first occurrences only -- the
    same list, in the same order, as the list-and-`in` loop it replaces (r3.10l), deduplicated
    with a dict; the rank test by a numpy determinant where it is unambiguous."""
    try:
        import numpy as np
        A = np.array([[float(x) for x in v] for v in K])
    except ImportError:                                # pragma: no cover
        np = None
    cands = dict.fromkeys(tuple(int(x) for x in v) for v in (K if start is None else start))
    for sub in itertools.combinations(range(len(K)), h):
        gens = [K[i] for i in sub]
        if np is not None:
            d = np.linalg.det(A[list(sub)])
            if abs(d) < 0.25:                          # integer determinant 0
                continue
            if abs(d) < 0.75 and _rank_frac(gens) < h:     # ambiguous: decide exactly
                continue
        elif _rank_frac(gens) < h:
            continue
        for v in parallelepiped_points(gens):
            if v not in cands:
                cands[v] = None
    return list(cands)


def _ext_gcd(a: int, b: int) -> tuple:
    """(g, s, t) with s a + t b = g = gcd(a, b) >= 0."""
    s0, s1, t0, t1 = 1, 0, 0, 1
    while b:
        q, r = divmod(a, b)
        a, b = b, r
        s0, s1 = s1, s0 - q * s1
        t0, t1 = t1, t0 - q * t1
    if a < 0:
        a, s0, t0 = -a, -s0, -t0
    return a, s0, t0


_DFS_BIG = 1 << 40                                     # keeps candidates . B inside int64


def _dfs_reduce(B, uB, row, j):
    """Unimodular column operations on the columns >= j of B (h x h, lists) bringing row . B
    to (..., g, 0, ..., 0), g = the gcd of its entries j.. at column j; the same operations on
    uB = u . B.  Returns (B', uB', row . B')."""
    h = len(B)
    B = [list(r) for r in B]
    uB = list(uB)
    v = [sum(row[k] * B[k][c] for k in range(h)) for c in range(h)]
    for c in range(j + 1, h):
        x, y = v[j], v[c]
        if y == 0:
            continue
        g, s_, t_ = _ext_gcd(x, y)
        a_, b_ = -(y // g), x // g                    # det [[s, a], [t, b]] = (s x + t y) / g = 1
        for k in range(h):
            cj, cc = B[k][j], B[k][c]
            B[k][j], B[k][c] = s_ * cj + t_ * cc, a_ * cj + b_ * cc
        uj, uc = uB[j], uB[c]
        uB[j], uB[c] = s_ * uj + t_ * uc, a_ * uj + b_ * uc
        v[j], v[c] = g, 0
    if max(abs(x) for r in B for x in r) > _DFS_BIG:
        raise OverflowError("_dfs_reduce: the unimodular transform outgrew int64")
    return B, uB, v


def _anticanonical_face(cands, u, mori_y):
    """(inG, dim G): which candidates lie in the face G of the Kahler cone whose relative
    interior contains u = -K_V (cut out by the Mori rays orthogonal to u), and its dimension.
    In a MUM chart X, u = sum lambda_r X_r with lambda >= 0 and f = (the sum of those Mori rays)
    >= 0 on the Kahler cone, f(u) = 0, so every X_r with lambda_r > 0 lies in G: u is in
    cone(X cap G)."""
    import numpy as np
    h = len(u)
    Y = [y for y in mori_y if sum(a * b for a, b in zip(u, y)) == 0]
    C = np.array(cands, dtype=np.int64)
    inG = np.ones(len(cands), dtype=bool)
    for y in Y:
        inG &= (C @ np.array(y, dtype=np.int64)) == 0
    dim = h - (_rank_frac([list(y) for y in Y]) if Y else 0)
    return inG, dim


def _small_supports(cands, u, inG, s_max: int = 3, max_subsets: int = 2_000_000):
    """The supports of size <= s_max: sets S of G-candidates (indices), linearly independent,
    with u in cone(S) (in its relative interior for the true supports).  The coefficients of u
    in a MUM chart X have such a support inside X cap G whenever it is that small.  None when
    there would be more than max_subsets subsets to test.  Floating point, on the permissive
    side: a set too many only weakens the cut it serves, a set too few would cut a chart."""
    import numpy as np
    G = [int(i) for i in np.nonzero(inG)[0]]
    if sum(comb(len(G), k) for k in range(1, s_max + 1)) > max_subsets:
        return None
    uf = np.array(u, dtype=float)
    Cf = np.array(cands, dtype=float)
    out = []
    for k in range(1, s_max + 1):
        if len(G) < k:
            break
        subs = np.array(list(itertools.combinations(G, k)), dtype=np.intp).reshape(-1, k)
        for lo in range(0, len(subs), 100_000):
            idx = subs[lo:lo + 100_000]
            A = Cf[idx]                                         # m x k x h
            M = A @ np.transpose(A, (0, 2, 1))                   # Gram matrices, m x k x k
            rhs = A @ uf
            ok = np.abs(np.linalg.det(M)) > 1e-9
            lam = np.zeros((len(idx), k))
            if ok.any():
                lam[ok] = np.linalg.solve(M[ok], rhs[ok][..., None])[..., 0]
            res = np.abs(np.einsum("mkh,mk->mh", A, lam) - uf).max(axis=1)
            for row in idx[ok & (res < 1e-6) & (lam > -1e-9).all(axis=1)]:
                out.append(tuple(int(i) for i in row))
    return out


def _support_thresholds(supports) -> dict:
    """M[(P, t)]: the largest min(S - P) over the supports S containing P (|P| <= 2) with
    |S - P| = t (the empty minimum is infinite).  A search node whose chosen G-candidates are
    P_G, last index i and r free slots (|P_G| + r <= s_max) can complete to a chart only if
    some P subset of P_G and t <= r have M[(P, t)] > i: the support's members up to i must
    already be chosen, and the rest come later."""
    INF = 1 << 62
    M = {}
    for S in supports:
        for k in range(0, min(2, len(S)) + 1):
            for P in itertools.combinations(S, k):
                R = [x for x in S if x not in P]
                key = (P, len(R))
                v = min(R) if R else INF
                if M.get(key, -1) < v:
                    M[key] = v
    return M


def _lex_mum_bases(cands, Q, mori_y, e: int = 0, limit: int | None = 1,
                   max_nodes: int | None = None, stats: dict | None = None,
                   supports_after: int = 1000) -> list:
    """The MUM bases among the h-subsets of `cands`, in itertools.combinations order -- the
    order of mum_bases' census -- by a depth-first search that never enters a subset of the
    order that cannot hold one (r3.10l).  [(X, L)], the first `limit` (None: all).

    A prefix (c_1 .. c_j) of a chart extends to a basis of Z^h, so it spans a saturated
    sublattice: c_{j+1}'s image in Z^h / span(prefix) = Z^(h-j) must be primitive.  A unimodular
    B per node makes prefix . B lower triangular with +-1 on the diagonal, so the image is
    (c . B)[j:] (one integer product for all candidates), and at the last slot |det X| = 1 reads
    |(c . B)[h-1]| = 1 and u = lambda . X is a triangular solve.  Two cuts use u = -K_V:
    lambda lives on the face G of the Kahler cone containing u (_anticanonical_face), so a node
    with too few G-slots left, or (after `supports_after` nodes) none of the small supports of
    u completing it, is not entered; when u has positive height over span(prefix) only
    G-candidates can fill the last slot.  Every cut drops only subsets with no chart, so the
    list is the census's, in its order: chart 0 is mum_bases' chart 0 (test_chart_search.py
    against the walk).  The walk reached 6c274a42cfd6's chart 0 after about 4e9 subsets (> 900 s)
    -- (0, 1, .) and (0, 2, .) span no saturated plane -- the search after 8 nodes.

    max_nodes: raise ChartSearchTooLarge("search nodes", ...) past that many nodes."""
    import numpy as np
    Q = [tuple(int(x) for x in r) for r in Q]
    h, ncol = len(Q), len(Q[0])
    u = [-Q[b][e] for b in range(h)]
    n = len(cands)
    C = np.array(cands, dtype=np.int64)
    st = {"nodes": 0, "leaves": 0, "unimodular": 0, "cone": 0}
    if stats is not None:
        stats.update(st)
        st = stats
    out, seen = [], set()
    if n < h:
        return out
    inG, dimG = _anticanonical_face(cands, u, mori_y)
    G_after = np.concatenate([np.cumsum(inG[::-1])[::-1], [0]]).astype(np.int64)
    s_lb = 1                                           # u != 0 needs a G-candidate in the chart
    sup = {"M": None, "s_max": 3, "tried": False}
    st["face_dim"], st["face_candidates"] = int(dimG), int(inG.sum())

    def best(PG, r):
        b = -1
        M = sup["M"]
        for k in range(0, len(PG) + 1):
            for P in itertools.combinations(PG, k):
                for t in range(0, r + 1):
                    v = M.get((P, t), -1)
                    if v > b:
                        b = v
        return b

    def charges(X):
        inv = _inv_frac([list(x) for x in X])
        L = []
        for a in range(h):
            y = [inv[b][a] for b in range(h)]
            row = [sum(y[b] * Q[b][j] for b in range(h)) for j in range(ncol)]
            if any(x.denominator != 1 for x in row):
                return None
            L.append(tuple(int(x) for x in row))
        if any(l[e] > 0 for l in L):
            return None
        if support_dimension(L, (e,)) != h:
            return None
        return L

    def done():
        return limit is not None and len(out) >= limit

    def leaf(prefix, B, uB, T):
        lo = prefix[-1] + 1 if prefix else 0
        if lo >= n:
            return
        st["leaves"] += 1
        beta = uB[h - 1]                               # u's height over span(prefix)
        if beta == 0:                                  # lambda_last = 0: u in cone(prefix)?
            lam = [0] * (h - 1)
            for r in range(h - 2, -1, -1):
                lam[r] = (uB[r] - sum(lam[q] * T[q][r] for q in range(r + 1, h - 1))) * T[r][r]
            if min(lam) < 0:
                return
            pool = np.arange(lo, n)
        else:                                          # lambda_last != 0: the last ray is in G
            pool = lo + np.nonzero(inG[lo:])[0]
        if not len(pool):
            return
        CB = C[pool] @ np.array(B, dtype=np.int64)
        idx = np.nonzero(np.abs(CB[:, h - 1]) == 1)[0]
        if not len(idx):
            return
        st["unimodular"] += len(idx)
        Tn = np.array(T, dtype=np.int64)
        uBn = np.array(uB, dtype=np.int64)
        rows = CB[idx]
        lam = np.zeros((len(idx), h), dtype=np.int64)
        lam[:, h - 1] = uBn[h - 1] * rows[:, h - 1]
        for r in range(h - 2, -1, -1):
            acc = uBn[r] - lam[:, h - 1] * rows[:, r]
            for q in range(r + 1, h - 1):
                acc = acc - lam[:, q] * Tn[q, r]
            lam[:, r] = acc * Tn[r, r]
        for m in np.nonzero((lam >= 0).all(axis=1))[0]:
            st["cone"] += 1
            X = tuple(cands[i] for i in prefix) + (cands[int(pool[idx[m]])],)
            L = charges(X)
            if L is not None and tuple(L) not in seen:
                seen.add(tuple(L))
                out.append((X, L))
                if done():
                    return

    def dfs(prefix, B, uB, T, jG):
        if done():
            return
        st["nodes"] += 1
        if max_nodes is not None and st["nodes"] > max_nodes:
            raise ChartSearchTooLarge("search nodes", st["nodes"], max_nodes)
        if not sup["tried"] and st["nodes"] > supports_after:
            sup["tried"] = True                        # deep searches only: the supports cost
            S = _small_supports(cands, u, inG, sup["s_max"])
            if S is not None:
                sup["M"] = _support_thresholds(S)
                st["supports"] = len(S)
        j = len(prefix)
        if j == h - 1:
            if jG + int(G_after[prefix[-1] + 1 if prefix else 0]) >= s_lb:
                leaf(prefix, B, uB, T)
            return
        lo = prefix[-1] + 1 if prefix else 0
        hi = n - (h - j - 1)                           # room for the slots after this one
        if hi <= lo:
            return
        CB = C[lo:hi] @ np.array(B, dtype=np.int64)
        ok = np.gcd.reduce(CB[:, j:], axis=1) == 1     # saturated with the prefix
        r = h - j - 1                                  # free slots after the child
        ok &= (jG + inG[lo:hi]) + np.minimum(r, G_after[np.arange(lo, hi) + 1]) >= s_lb
        if sup["M"] is not None:
            PG = tuple(x for x in prefix if inG[x])
            if len(PG) + r <= sup["s_max"]:            # children off G: same P_G, i = c
                ok &= inG[lo:hi] | (np.arange(lo, hi) < best(PG, r))
            if len(PG) + 1 + r <= sup["s_max"]:        # children on G: P_G + (c,), i = c
                for i in np.nonzero(ok & inG[lo:hi])[0]:
                    if best(PG + (lo + int(i),), r) <= lo + int(i):
                        ok[i] = False
        for i in np.nonzero(ok)[0]:
            c = lo + int(i)
            B2, uB2, row = _dfs_reduce(B, uB, cands[c], j)
            dfs(prefix + [c], B2, uB2, T + [row], jG + int(inG[c]))
            if done():
                return

    dfs([], [[int(i == j) for j in range(h)] for i in range(h)], list(u), [], 0)
    return out


def mum_bases(charges, mori_rays, negative=(0,), with_sums: bool = False,
              parallelepiped: bool = True, descent: bool = True,
              require_nonpositive_origin: bool = True, limit: int | None = None,
              search: str = "dfs", max_points: int | None = None,
              max_nodes: int | None = None, stats: dict | None = None) -> list:
    """Charge matrices in whose coordinates z = 0 is a MUM point.

    charges    any lattice basis of the relation lattice (origin column first, or
               without it -- then it is prepended as minus the row sums)
    mori_rays  the Mori-cone generators as relation vectors in the same column order,
               e.g. cy.mori_cone_cap(in_basis=False).extremal_rays()

    A valid basis l^(1..h) must have cone(l) containing the Mori cone, i.e. its dual
    basis must consist of nef classes forming a Z-basis of Pic; z = 0 is then a point
    of maximal unipotent monodromy of the corresponding unimodular simplicial subcone
    of the Kahler cone.  Returned: [(X, L)] where X are h nef classes (rows, in the
    coordinates dual to the rows of `charges`) forming a lattice basis and
    L = (X^-1)^T charges is the charge matrix to pass to GLSMPeriod.
    Candidates for the X_a: the Kahler-cone rays, their pairwise sums (with_sums), the
    lattice points of the fundamental parallelepipeds of the simplicial subcones
    spanned by rays (parallelepiped; needed when the Mori cone is simplicial but not
    unimodular, e.g. index 2 for X_30 in P(1,2,2,10,15)), and, if all that fails, the
    cones produced by stellar-subdivision descent (descent), which always succeeds.
    With require_nonpositive_origin only bases with l_e^(a) <= 0 for every row and every
    equation column e in `negative` are kept (the convention of GLSMPeriod and of the
    certificate; before 2026.10.21.6 only column 0 was checked).

    limit: stop as soon as this many charts are found (None: all of them).  The charts
    come in the same order either way, so mum_bases(..., limit=k) is the first k entries of
    the full list.  The full list is combinatorial in the number of Kahler-cone rays and
    candidates (C(#candidates, h) determinants, a support-cone computation per unimodular
    one): at h11 = 5 it reached 196066 charts and ~50 minutes for one class, of a solve
    whose ladder took 96 s -- which is why mum_setup asks only for the chart it uses.

    search="dfs" (default since r3.10l) finds the charts in that order by _lex_mum_bases, a
    depth-first search that skips every run of h-subsets holding no chart (a prefix spanning a
    non-saturated sublattice; too few rays left on the face of the Kahler cone that contains
    -K_V) -- the same charts in the same order as search="walk", the numpy-screened walk through
    all h-subsets of r3.7-r3.10j (kept as the reference, and for complete intersections and
    require_nonpositive_origin=False, where the search does not apply).  On a sample of 200
    h11 = 6 classes the walk stopped 7 (3 GB, or 900 s); the search finds chart 0 of 4 of them in
    0.01-0.03 s.  max_points: raise ChartSearchTooLarge before building the candidates when
    their parallelepiped points, counted with repetition (census_size), pass it; max_nodes: the
    same when the search passes that many nodes.  `stats` (a dict) receives the census's size
    and the search's counts."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h = len(Q)
    if any(sum(r) for r in Q):
        Q = [(-sum(r),) + r for r in Q]
    ncol = len(Q[0])
    rays = []
    for r in mori_rays:
        r = tuple(int(x) for x in r)
        if len(r) == ncol - 1:
            r = (-sum(r),) + r
        y = _lattice_coordinates(Q, r)
        if y is None:
            raise ValueError(f"Mori ray {r} is not an integer combination of the charge rows")
        rays.append(y)
    K = _extreme_rays(rays, h)                       # Kahler cone rays, dual coordinates
    if search not in ("dfs", "walk"):
        raise ValueError("search must be 'dfs' (the depth-first search, r3.10l) or 'walk'")
    t0 = time.time()
    if parallelepiped and (max_points is not None or stats is not None):
        size = census_size(K, h)
        if stats is not None:
            stats["census"] = size
        if max_points is not None and size["points"] > max_points:
            raise ChartSearchTooLarge("parallelepiped points", size["points"], max_points)

    def basis_from(X):
        inv = _inv_frac(X)
        L = []
        for a in range(h):
            y = [inv[b][a] for b in range(h)]        # column a of X^-1
            row = [sum(y[b] * Q[b][j] for b in range(h)) for j in range(ncol)]
            if any(x.denominator != 1 for x in row):
                return None
            L.append(tuple(int(x) for x in row))
        if require_nonpositive_origin and any(l[e] > 0 for l in L for e in negative):
            return None
        if support_dimension(L, negative) != h:
            return None
        return L

    cands = list(K)
    if with_sums:
        for a, b in itertools.combinations(K, 2):
            v = tuple(x + y for x, y in zip(a, b))
            if v not in cands:
                cands.append(v)
    if parallelepiped:
        cands = _census_candidates(K, h, start=cands)
    out, seen = [], set()
    use_dfs = search == "dfs" and require_nonpositive_origin and len(tuple(negative)) == 1
    if stats is not None:
        stats.update({"candidates": len(cands), "search": "dfs" if use_dfs else "walk",
                      "candidates_seconds": round(time.time() - t0, 3)})
    if use_dfs:
        try:
            out = _lex_mum_bases(cands, Q, rays, e=tuple(negative)[0], limit=limit,
                                 max_nodes=max_nodes, stats=stats)
        except OverflowError:                          # pragma: no cover - never seen
            use_dfs = False
            if stats is not None:
                stats["search"] = "walk (the search's integers outgrew int64)"
        else:
            seen = {tuple(L) for _, L in out}
            if limit is not None and len(out) >= limit:
                return out
    if not use_dfs:
        # the same combinations in the same order, minus those numpy can rule out cheaply
        for X in _screened_combinations(cands, h, Q, negative, require_nonpositive_origin):
            if abs(int(_det_frac(X))) != 1:
                continue
            L = basis_from(X)
            if L is not None and tuple(L) not in seen:
                seen.add(tuple(L))
                out.append((tuple(X), L))
                if limit is not None and len(out) >= limit:
                    return out
    if not out and descent:
        for X in unimodular_subcone(K):
            L = basis_from(X)
            if L is not None and tuple(L) not in seen:
                seen.add(tuple(L))
                out.append((tuple(X), L))
                if limit is not None and len(out) >= limit:
                    return out
    return out


def cone_mum_chart(charges, mori_rays, negative=(0,), tries: int = 50,
                   max_subsets: int = 3_000_000, stats: dict | None = None) -> tuple:
    """One MUM chart without the census (r3.10l, EXPERIMENTAL): (X, L) as mum_bases returns them.

    1. starting cones: the full-rank h-subsets of the Kahler rays whose cone contains
       u = -K_V (numpy, a batch at a time; past max_subsets subsets, the subsets that contain
       rays of the face G of u spanning a cone around u, completed by the other rays);
    2. the unimodular ones are charts as they stand; otherwise the `tries` of least |det| are
       subdivided stellarly keeping u inside (a parallelepiped point replaces a ray whose
       coefficient is positive, the step of least new |det| first) -- every cone stays inside
       the last, so its rays stay nef;
    3. of these, the chart of least support degree, w . (X_1 + ... + X_h) with w the sum of the
       rays of the period's support cone (the degree min_degree minimizes),
       ties to the first; one whose period support is not full-dimensional is skipped.
    No candidate list, no C(#candidates, h).  On a sample of 200 h11 = 6 classes: a valid chart
    for all 200, the 7 the census stopped included (0.1-2.2 s); the support degree below chart 0's
    in 123 of the 193 others, equal in 64, above in 6.  Hypersurfaces only.  `stats` receives
    the counts."""
    import numpy as np
    Q = [tuple(int(x) for x in r) for r in charges]
    h = len(Q)
    if any(sum(r) for r in Q):
        Q = [(-sum(r),) + r for r in Q]
    ncol = len(Q[0])
    neg = tuple(negative)
    if len(neg) != 1:
        raise ValueError("cone_mum_chart: hypersurfaces only (one equation column)")
    e = neg[0]
    ys = []
    for r in mori_rays:
        r = tuple(int(x) for x in r)
        if len(r) == ncol - 1:
            r = (-sum(r),) + r
        y = _lattice_coordinates(Q, r)
        if y is None:
            raise ValueError(f"Mori ray {r} is not an integer combination of the charge rows")
        ys.append(tuple(int(v) for v in y))
    K = _extreme_rays(ys, h)
    u = tuple(-Q[b][e] for b in range(h))
    t0 = time.time()

    def coeffs(X, v):                                  # v in the basis of X's rows, exactly
        inv = _inv_frac([[Fraction(X[a][j]) for a in range(h)] for j in range(h)])
        return [sum(inv[a][j] * v[j] for j in range(h)) for a in range(h)]

    def charges_of(X):
        inv = _inv_frac([list(x) for x in X])
        L = []
        for a in range(h):
            y = [inv[b][a] for b in range(h)]
            row = [sum(y[b] * Q[b][j] for b in range(h)) for j in range(ncol)]
            if any(x.denominator != 1 for x in row):
                return None
            L.append(tuple(int(x) for x in row))
        if any(l[e] > 0 for l in L) or support_dimension(L, neg) != h:
            return None
        return L

    # 1. starting cones containing u
    A = np.array([[float(x) for x in v] for v in K])
    uu = np.array(u, dtype=float)
    starts = []
    if comb(len(K), h) <= max_subsets:
        subsets = itertools.combinations(range(len(K)), h)
    else:                                              # through the face of u
        inG, _ = _anticanonical_face(K, u, ys)
        G = [i for i in range(len(K)) if inG[i]]
        rest = [i for i in range(len(K)) if not inG[i]]

        def through_face():
            for k in range(1, min(h, len(G)) + 1):
                for a in itertools.combinations(G, k):
                    for b in itertools.combinations(rest, h - k):
                        yield tuple(sorted(a + b))
        subsets = itertools.islice(through_face(), max_subsets)
    while True:
        block = list(itertools.islice(subsets, 200_000))
        if not block:
            break
        idx = np.array(block, dtype=np.intp)
        X = A[idx]
        det = np.linalg.det(X)
        ok = np.abs(det) > 0.5
        if not ok.any():
            continue
        idx, X, det = idx[ok], X[ok], det[ok]
        y = np.linalg.solve(np.transpose(X, (0, 2, 1)), np.broadcast_to(uu, (len(X), h))[..., None])[..., 0]
        for i in np.nonzero((y > -1e-9).all(axis=1))[0]:
            starts.append((int(round(abs(det[i]))), tuple(K[j] for j in idx[i])))
    starts.sort()
    # the support cone's weight
    S = _extreme_rays([[Q[b][j] for b in range(h)] for j in range(ncol) if j != e], h)
    w = [sum(r[b] for r in S) for b in range(h)]

    def degree(X):
        return sum(sum(x[b] * w[b] for b in range(h)) for x in X)

    def descend(X):
        X = [tuple(int(x) for x in r) for r in X]
        d = abs(int(_det_frac(X)))
        steps = 0
        while d > 1:
            best = None
            for p in parallelepiped_points(X):
                mu = coeffs(X, p)
                wt = sum(sum(a * b for a, b in zip(p, y)) for y in ys)
                for i in range(h):
                    if mu[i] <= 0:
                        continue
                    Y = X[:i] + [tuple(p)] + X[i + 1:]
                    if min(coeffs(Y, u)) < 0:
                        continue
                    key = (mu[i] * d, wt, i)
                    if best is None or key < best[0]:
                        best = (key, Y)
            if best is None:                           # pragma: no cover - u lies in some piece
                raise RuntimeError("cone_mum_chart: no stellar step keeps -K_V inside")
            X = best[1]
            d = abs(int(_det_frac(X)))
            steps += 1
        return X, steps

    pool = sorted((degree(X), i, list(X), 0) for i, (d, X) in enumerate(starts) if d == 1)
    if not pool:
        for i, (d, X0) in enumerate(starts[:tries]):
            X, steps = descend(list(X0))
            pool.append((degree(X), i, X, steps))
        pool.sort(key=lambda t: (t[0], t[1]))
    for rank, (dg, i, X, steps) in enumerate(pool):
        L = charges_of(X)
        if L is not None:
            if stats is not None:
                stats.update({"kahler_rays": len(K), "starting_cones": len(starts),
                              "unimodular_starts": sum(1 for d, _ in starts if d == 1),
                              "support_degree": dg, "subdivisions": steps, "pick": rank,
                              "seconds": round(time.time() - t0, 3)})
            return tuple(tuple(x) for x in X), L
    raise ValueError("cone_mum_chart: no MUM chart among the starting cones tried "
                     f"({len(starts)} starts, {len(pool)} tried)")


# ---- the discriminant near z = 0 -----------------------------------------------------

def discriminant_meets_origin(charges, negative=(0,)) -> tuple:
    """Does the closure of the principal component of the A-discriminant contain z = 0
    in the chart of `charges`?

    Horn-Kapranov: the discriminant is the image of lambda -> z_a = prod_j (l_j . lambda)
    ^{l_j^(a)}, and (Dickenstein-Feichtner-Sturmfels) its tropicalization is the image
    under L of the Bergman fan of the vector configuration {l_j} (all columns, origin
    included).  The origin lies in the closure iff some point of the Bergman fan maps
    into the open positive orthant, i.e. iff for some flag of flats F_1 < ... < F_{h-1}
    there are weights c in [0,1]^{h-1} with  sum_i c_i L e_{F_i} > 0  componentwise,
    which is a linear program solved exactly by Fourier-Motzkin.  In a MUM chart
    (condition (b)) the answer is False, since the principal A-determinant is then a
    unit times a monomial near 0; in a chart satisfying (a) but not (b) it is typically
    True (the five-ray h11=4 example: the flag {p_3} < {p_3,p_8} < {p_2,p_3,p_8}).
    Note: this tests the principal component only; condition (b) (check_mum_basis) is
    the complete criterion.  Returns (meets, witness) with witness = (flag of flats,
    max_s) or None."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    cols = [[Q[a][j] for a in range(h)] for j in range(ncol)]
    flats = {}
    for k in range(1, h):
        for S in itertools.combinations(range(ncol), k):
            if _rank_frac([cols[j] for j in S]) < k:
                continue
            M = [cols[j] for j in S]
            closure = frozenset(j for j in range(ncol) if _rank_frac(M + [cols[j]]) == k)
            flats[closure] = k
    by_rank = {r: [f for f, rr in flats.items() if rr == r] for r in range(1, h)}

    def chains(prefix, r):
        if r == h:
            yield prefix
            return
        for f in by_rank[r]:
            if not prefix or prefix[-1] < f:
                yield from chains(prefix + [f], r + 1)

    best = None
    for chain in chains([], 1):
        G = [[Fraction(sum(Q[a][j] for j in f)) for f in chain] for a in range(h)]
        m = h - 1
        ineqs = [(G[a] + [Fraction(-1)], Fraction(0)) for a in range(h)]            # G_a . c - s >= 0
        for i in range(m):
            ineqs.append(([Fraction(int(p == i)) for p in range(m)] + [Fraction(0)], Fraction(0)))
            ineqs.append(([Fraction(-int(p == i)) for p in range(m)] + [Fraction(0)], Fraction(1)))
        for _ in range(m):
            ineqs = _fm_eliminate(ineqs, 0)
        smax = None
        for a, c in ineqs:                       # a[0] * s + c >= 0
            if a[0] < 0:
                b = c / (-a[0])
                smax = b if smax is None else min(smax, b)
        if smax is not None and smax > 0:
            if best is None or smax > best[1]:
                best = ([sorted(f) for f in chain], smax)
    return (best is not None), best


# ---- certificate -----------------------------------------------------------------------

@dataclass
class RegionCheck:
    fixed: dict          # {coordinate: value} of the slab
    present: int         # number of z-terms of L present there
    dim_V: int           # dimension of the recession span
    cosets: int          # cosets / points checked
    ok: bool
    witness: tuple | None = None

    def __str__(self):
        where = ", ".join(f"N{i}={v}" for i, v in sorted(self.fixed.items())) or "interior"
        s = f"{where}: {self.present} terms, dim V = {self.dim_V}, {self.cosets} checks -> {'ok' if self.ok else 'FAILS'}"
        return s + (f" at N = {self.witness}" if self.witness else "")


@dataclass
class Certificate:
    ok: bool
    regions: list

    def __str__(self):
        head = "ANNIHILATES (all regions)" if self.ok else "does NOT annihilate"
        return head + "\n" + "\n".join("  " + str(r) for r in self.regions)


def certify_annihilation(op: PFOperator, charges, negative=(0,),
                         stop_on_failure: bool = False) -> Certificate:
    """Exact proof that `op` annihilates the GLSM period of `charges` (origin column
    first), via the recurrence satisfied by the closed form; see the notes above.
    stop_on_failure=True returns at the first region that fails (the verdict is the
    same; the report lists only the regions checked) -- what a search wants, since a
    false candidate otherwise costs a full pass over every region."""
    h = op.h
    Q = [tuple(int(x) for x in r) for r in charges]
    ncol = len(Q[0])
    neg = set(negative)
    cols = [[Q[a][j] for a in range(h)] for j in range(ncol)]        # l_j as vectors
    by_z = op.by_z()
    A = list(by_z)
    amax = tuple(max(a[i] for a in A) for i in range(h))
    regions = []
    all_ok = True
    for r in range(h + 1):
        for B in itertools.combinations(range(h), r):
            ranges = [range(amax[i]) for i in B]
            for c in itertools.product(*ranges):
                fixed = dict(zip(B, c))
                Ap = [a for a in A if all(a[i] <= fixed[i] for i in B)]
                if not Ap:
                    continue
                chk = _check_region(h, cols, neg, by_z, Ap, fixed, amax)
                regions.append(chk)
                all_ok &= chk.ok
                if stop_on_failure and not all_ok:
                    return Certificate(False, regions)
    return Certificate(all_ok, regions)


def _check_region(h, cols, neg, by_z, Ap, fixed, amax):
    tmax = {e: max(-sum(cols[e][i] * a[i] for i in range(h)) for a in Ap) for e in neg}
    smin = {j: min(sum(cols[j][i] * a[i] for i in range(h)) for a in Ap)
            for j in range(len(cols)) if j not in neg}
    Phi = _Poly(h)
    for a in Ap:
        term = _poly_from_theta(by_z[a], a, h)
        for e in neg:
            y = _Poly.linear(h, [-x for x in cols[e]])
            t_a = -sum(cols[e][i] * a[i] for i in range(h))
            for i in range(1, tmax[e] - t_a + 1):
                term = term * (y + (i - tmax[e]))
        for j, sm in smin.items():
            x = _Poly.linear(h, cols[j])
            s_a = sum(cols[j][i] * a[i] for i in range(h))
            for i in range(s_a - sm):
                term = term * (x + (-sm - i))
        Phi = Phi + term
    free = [i for i in range(h) if i not in fixed]
    k = len(free)
    for i in sorted(fixed, reverse=True):
        Phi = Phi.substitute(i, fixed[i])
    ineqs = []
    for pos, i in enumerate(free):
        ineqs.append(([Fraction(int(p == pos)) for p in range(k)], Fraction(-amax[i])))
    for j, sm in smin.items():
        const = sum(cols[j][i] * fixed[i] for i in fixed) - sm
        ineqs.append(([Fraction(cols[j][i]) for i in free], Fraction(const)))
    if k == 0:
        val = Phi([])
        live = all(c >= 0 for _, c in ineqs)
        return RegionCheck(fixed, len(Ap), 0, 1, (not live) or val == 0,
                           None if (not live or val == 0) else tuple(fixed[i] for i in range(h)))
    if not _fm_feasible(ineqs, k):
        return RegionCheck(fixed, len(Ap), 0, 0, True)
    hom = [(a, Fraction(0)) for a, _ in ineqs]
    V = _cone_span(hom, k)
    d = len(V)
    if d == k:
        ok = Phi.is_zero()
        return RegionCheck(fixed, len(Ap), d, 1, ok, None if ok else _witness(Phi, ineqs, k, fixed, free, h))
    if d:
        den = 1
        for v in V:
            for x in v:
                den = lcm(den, Fraction(x).denominator)
        rays = [[int(Fraction(x) * den) for x in v] for v in V]
        perp, _ = _integer_kernel(rays, k)             # basis of V-perp in Z^k
        W, Wc = _integer_kernel(perp, k)               # W: V cap Z^k ; Wc: complement
    else:
        W, Wc = [], [[int(i == j) for i in range(k)] for j in range(k)]
    kd = len(Wc)
    tu = []
    for a, c in ineqs:
        at = [sum(a[i] * W[s][i] for i in range(k)) for s in range(d)]
        au = [sum(a[i] * Wc[s][i] for i in range(k)) for s in range(kd)]
        tu.append((at + au, c))
    uin = tu
    for _ in range(d):
        uin = _fm_eliminate(uin, 0)
    box = _fm_box(uin, kd)
    if box is None:
        raise RuntimeError("unbounded coset polytope; the recession span was mis-computed")
    checks, ok, witness = 0, True, None
    for u in itertools.product(*(range(lo, hi + 1) for lo, hi in box)):
        if not all(sum(a[s] * u[s] for s in range(kd)) + c >= 0 for a, c in uin):
            continue
        checks += 1
        base = [sum(Wc[s][i] * u[s] for s in range(kd)) for i in range(k)]
        if d == 0:
            if Phi(base) != 0:
                ok = False
                witness = _lift(base, fixed, free, h)
                break
        else:
            if not Phi.vanishes_on(base, W):
                ok = False
                witness = _witness(Phi, ineqs, k, fixed, free, h)
                break
    return RegionCheck(fixed, len(Ap), d, checks, ok, witness)


def _lift(m, fixed, free, h):
    N = [0] * h
    for i, v in fixed.items():
        N[i] = v
    for pos, i in enumerate(free):
        N[i] = int(m[pos])
    return tuple(N)


def _witness(Phi, ineqs, k, fixed, free, h, radius=12):
    """A lattice point of Q where Phi != 0 (searched in a box), or None."""
    box = _fm_box(ineqs, k)
    lo = [b[0] if box else 0 for b in (box or [None] * k)]
    for m in itertools.product(*(range(l, l + radius) for l in lo)):
        if all(sum(a[i] * m[i] for i in range(k)) + c >= 0 for a, c in ineqs) and Phi(m) != 0:
            return _lift(m, fixed, free, h)
    return None


# --------------------------------------------------------------------------------------
# GKZ box operators (free elements of the annihilator, HKTY section 3.2)
# --------------------------------------------------------------------------------------

def box_operator(charges, relation, term_order=None, negative=(0,)) -> PFOperator:
    """The GKZ box operator of a lattice relation, in the coordinates z_a = (-1)^{l0^(a)}
    prod_j a_j^{l_j^(a)} of the rows l^(a) of `charges` (origin column first), acting on
    f(z) where the period is a_0^{-1} f(z):

        D_l = prod_{j: l_j > 0} prod_{k=0}^{l_j - 1} (L_j - [j = 0] - k)
              - (-1)^{l_0} z^m prod_{j: l_j < 0} prod_{k=0}^{-l_j - 1} (L_j - [j = 0] - k),

    L_j = sum_a l_j^(a) theta_a, where `relation` is either the coefficient vector m of
    l = sum_a m_a l^(a) (length h11) or the relation vector l itself (length ncol).  For
    m with negative entries the Laurent monomial z^m is cleared by multiplying on the
    left with z^(m^-).  Every box operator annihilates the fundamental period.

    For a complete intersection (`negative` = the equation columns, e.g. (0, 1)) the period
    is prod_e a_e^{-1} f(z): the shift [j = 0] becomes [j in negative] and the sign
    (-1)^{l_0} becomes (-1)^{sum_e l_e} (before 2026.10.21.6 only column 0 was shifted, so
    the box operators of codimension >= 2 were wrong -- and seed_gkz rejected them)."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    rel = [int(x) for x in relation]
    if len(rel) == h:
        m = rel
        l = [sum(m[a] * Q[a][j] for a in range(h)) for j in range(ncol)]
    elif len(rel) == ncol:
        l = rel
        m = _lattice_coordinates(Q, l)
        if m is None:
            raise ValueError("relation is not an integer combination of the charge rows")
    else:
        raise ValueError("relation must have length h11 or the number of columns")
    one = PFOperator.monomial((0,) * h, (0,) * h, term_order=term_order)
    thetas = [PFOperator.theta(a, h, term_order=term_order) for a in range(h)]

    def L(j):
        out = PFOperator.zero(h, term_order=term_order)
        for a in range(h):
            if Q[a][j]:
                out = out + Q[a][j] * thetas[a]
        return out

    eq = set(negative)
    pos, neg = one, one
    for j in range(ncol):
        if l[j] > 0:
            for k in range(l[j]):
                pos = pos * (L(j) - (int(j in eq) + k) * one)
        elif l[j] < 0:
            for k in range(-l[j]):
                neg = neg * (L(j) - (int(j in eq) + k) * one)
    zplus = tuple(max(x, 0) for x in m)
    zminus = tuple(max(-x, 0) for x in m)
    sign = -1 if sum(l[e] for e in eq) % 2 else 1
    return (pos.z_mul(zminus) - sign * neg.z_mul(zplus)).normalized()


def gkz_operators(charges, relations=None, term_order=None, negative=(0,)) -> list:
    """Box operators for the rows of `charges` (default) or for the given relations
    (coefficient vectors or relation vectors, e.g. the Mori-cone rays)."""
    h = len(charges)
    rels = [tuple(int(i == a) for i in range(h)) for a in range(h)] if relations is None else relations
    return [box_operator(charges, r, term_order=term_order, negative=negative) for r in rels]


# --------------------------------------------------------------------------------------
# the indicial ideal from the intersection ring of X
# --------------------------------------------------------------------------------------

def kappa_in_chart(kappa_basis, basis_columns, charges) -> dict:
    """Triple intersection numbers in the basis J_a dual to the rows of `charges`
    (origin column first) from the numbers kappa_basis[(i,j,k)] = D_{b_i}.D_{b_j}.D_{b_k}
    in a divisor basis D_{b_0..b_{h-1}} given by its column indices `basis_columns`
    (CYTools: cy.intersection_numbers(in_basis=True) and cy.divisor_basis()).  With
    X_{ab} = Q[a][b_b] = D_{b_b}.C^{(a)}, J_a = sum_b (X^{-T})_{ab} D_{b_b}."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h = len(Q)
    cols = [int(c) for c in basis_columns]
    X = [[Fraction(Q[a][c]) for c in cols] for a in range(h)]
    XinvT = [list(r) for r in zip(*_inv_frac(X))]
    kap = {}
    items = [(tuple(int(x) for x in key), v) for key, v in dict(kappa_basis).items()]
    by_position = all(max(key) < h for key, _ in items)       # positions 0..h-1, or divisor indices
    for key, v in items:
        if not by_position:
            key = tuple(cols.index(x) for x in key)
        kap[tuple(sorted(key))] = Fraction(v)

    def kd(i, j, k):
        return kap.get(tuple(sorted((i, j, k))), Fraction(0))

    out = {}
    for a, b, c in itertools.combinations_with_replacement(range(h), 3):
        s = Fraction(0)
        for i in range(h):
            if not XinvT[a][i]:
                continue
            for j in range(h):
                if not XinvT[b][j]:
                    continue
                for k in range(h):
                    if XinvT[c][k]:
                        s += XinvT[a][i] * XinvT[b][j] * XinvT[c][k] * kd(i, j, k)
        out[(a, b, c)] = s
    return out


def kappa_change_chart(kappa, N) -> dict:
    """Triple intersection numbers in the basis dual to Q_new from those in the basis
    dual to Q_old = N Q_new: the curve classes transform as C_old^(a) = sum_b N_ab
    C_new^(b), so the dual bases satisfy J_new,b = sum_a N_ab J_old,a and
    kappa_new(b1,b2,b3) = sum_a N_{a1 b1} N_{a2 b2} N_{a3 b3} kappa_old(a1,a2,a3)."""
    h = len(N)
    kap = {}
    for key, v in dict(kappa).items():
        kap[tuple(sorted(int(x) for x in key))] = Fraction(v)

    def k3(a, b, c):
        return kap.get(tuple(sorted((a, b, c))), Fraction(0))

    out = {}
    for b1, b2, b3 in itertools.combinations_with_replacement(range(h), 3):
        s = Fraction(0)
        for a1 in range(h):
            if not N[a1][b1]:
                continue
            for a2 in range(h):
                if not N[a2][b2]:
                    continue
                for a3 in range(h):
                    if N[a3][b3]:
                        s += N[a1][b1] * N[a2][b2] * N[a3][b3] * k3(a1, a2, a3)
        out[(b1, b2, b3)] = s
    return out


def indicial_from_kappa(kappa, h: int, max_deg: int = 4) -> dict:
    """{d: reduced basis (rows {theta-exponent: fmpz}) of I0_d} for the ideal
    I0 = ker(C[theta] -> H^{2*}(X)) determined by the triple intersection numbers
    kappa[(a,b,c)] = J_a.J_b.J_c (any index order): the quadrics q with
    sum_{bc} q_{bc} kappa_{abc} = 0 for all a, the cubics c with sum c_{abc} kappa_{abc}
    = 0, and everything of degree >= 4.  Hilbert function (1, h, h, 1, 0) when kappa is
    nondegenerate (the cup product H^2 x H^2 -> H^4 is onto)."""
    kap = {}
    for key, v in dict(kappa).items():
        kap[tuple(sorted(int(x) for x in key))] = Fraction(v)

    def k3(a, b, c):
        return kap.get(tuple(sorted((a, b, c))), Fraction(0))

    def mono(idx):
        e = [0] * h
        for i in idx:
            e[i] += 1
        return tuple(e)

    tkey = TermOrder(h).theta_key
    out = {0: [], 1: []}
    quads = list(itertools.combinations_with_replacement(range(h), 2))
    rows = [[k3(a, b, c) for (b, c) in quads] for a in range(h)]
    I2 = []
    for v in _nullspace_frac(rows, len(quads)):
        w = _clear_denominators(v)
        I2.append({mono(bc): fmpz(x) for bc, x in zip(quads, w) if x})
    out[2] = [row for _, row in _rref_rows(I2, tkey)]
    cubs = list(itertools.combinations_with_replacement(range(h), 3))
    rows = [[k3(*abc) for abc in cubs]]
    I3 = []
    for v in _nullspace_frac(rows, len(cubs)):
        w = _clear_denominators(v)
        I3.append({mono(abc): fmpz(x) for abc, x in zip(cubs, w) if x})
    out[3] = [row for _, row in _rref_rows(I3, tkey)]
    for d in range(4, max_deg + 1):
        out[d] = [{e: _ONE} for e in exponents_of_degree(h, d)]
    return out


def c3_from_kappa(kappa, h: int) -> dict:
    """c_3(kappa) = dim Ann(kappa)_3 - dim(xi . Ann(kappa)_2): the number of order-3
    generators the Picard-Fuchs ideal would have if its symbol ideal were Ann(kappa)
    exactly, kappa[(a,b,c)] = J_a.J_b.J_c the classical triple intersection numbers in
    the basis dual to the MUM chart (any index order).  Theorem 'cz' and the proposition
    gr I_PF = Ann(K(z)) for the Yukawa cubic K with K(0) = kappa give c_3 <= c_3(kappa);
    equality for the stored models, strict (0 < 3) for KS polytope 75 of h11 = 4, whose
    instanton corrections remove the classical syzygies.  Returns {"dim Ann2", "dim Ann3",
    "rank S1*Ann2", "s1", "c3(kappa)"}; s1 = h dim Ann2 - rank(S1 Ann2) is the number of
    linear syzygies among the quadrics, and c3(kappa) = C(h+2,3) - 1 - h C(h,2) + s1."""
    I0 = indicial_from_kappa(kappa, h, 3)
    cubics = exponents_of_degree(h, 3)
    idx = {e: i for i, e in enumerate(cubics)}
    rows = []
    for q in I0[2]:
        for a in range(h):
            row = [0] * len(cubics)
            for e, c in q.items():
                e2 = list(e)
                e2[a] += 1
                row[idx[tuple(e2)]] += int(c)
            rows.append(row)
    r = _rank_frac(rows)
    return {"dim Ann2": len(I0[2]), "dim Ann3": len(I0[3]), "rank S1*Ann2": r,
            "s1": h * len(I0[2]) - r, "c3(kappa)": len(I0[3]) - r}


def kappa_is_concise(kappa, h: int) -> bool:
    """Whether the cubic form kappa (kappa[(a,b,c)] = J_a.J_b.J_c, any index order) is concise:
    no nonzero v with sum_a v_a kappa_abc = 0 for all b, c, i.e. the h x C(h+1, 2) matrix of
    its slices has rank h.  By the symmetry of the Hilbert function of C[theta]/Ann(kappa)
    this is dim Ann(kappa)_2 = C(h, 2), the Hilbert function (1, h, h, 1) of Lemma 'the
    indicial ideal' (H^2 . H^2 = H^4 by Poincare duality); indicial_from_kappa() and
    c3_from_kappa() assume it.  Recorded with each class since 1.0.0rc1 (Reviewer C)."""
    kap = {}
    for key, v in dict(kappa).items():
        kap[tuple(sorted(int(x) for x in key))] = Fraction(v)
    quads = list(itertools.combinations_with_replacement(range(h), 2))
    rows = [[kap.get(tuple(sorted((a, b, c))), Fraction(0)) for (b, c) in quads]
            for a in range(h)]
    return _rank_frac(rows) == h


# --------------------------------------------------------------------------------------
# driver: from a CYTools CalabiYau (or a charge matrix + Mori rays) to the PF ideal
# --------------------------------------------------------------------------------------

MIN_DEGREE_LIMIT = 200   # charts of the census that mum_chart="min_degree" compares (r3.10i)


def support_rays(charges, negative=(0,)) -> list:
    """The primitive extreme rays of the period's support cone S = {n : l_j . n >= 0 for every
    divisor column j} (n >= 0 too: in a MUM chart S lies in the orthant), in the coordinates of
    the chart `charges`.  S does not depend on the chart -- it is the cone of curve classes
    meeting every toric divisor nonnegatively -- only its coordinates do."""
    Q = [tuple(int(x) for x in r) for r in charges]
    h, ncol = len(Q), len(Q[0])
    neg = set(negative)
    cols = [[Q[a][j] for a in range(h)] for j in range(ncol)]
    ineqs = [([-x for x in cols[j]] if j in neg else list(cols[j])) for j in range(ncol)]
    ineqs += [[int(i == a) for i in range(h)] for a in range(h)]
    return sorted(_extreme_rays(ineqs, h), key=lambda r: (sum(r), r))


def chart_ray_degree(rays, Q_old, Q_new) -> int:
    """The total degree sum_r |n_new(r)| in the chart Q_new of rays given in the coordinates of
    the chart Q_old (n_new = N^T n_old for Q_old = N Q_new).  In a chart whose nef basis is
    X_1..X_h the degree of a curve class b is (X_1 + ... + X_h) . b, so this measures how
    tightly the chart's orthant wraps the support: the smaller, the more terms of the period
    at each degree."""
    N = chart_change_matrix(Q_old, Q_new)
    h = len(N)
    return sum(sum(N[a][b] * r[a] for a in range(h)) for r in rays for b in range(h))


def min_degree_mum_chart(bases, negative=(0,)) -> tuple:
    """(index, degrees) for a list of MUM charts [(X, L)] of one class (mum_bases): the chart
    in which the support cone's rays have the smallest total degree (chart_ray_degree), ties to
    the lower index.  Every chart is a MUM chart; this picks the one of smallest degree, i.e.
    the smallest X_1 + ... + X_h on the support.  On the 44 slowest h11 = 5 classes with 2-36
    charts (the 31 Oct ledger), moving each recorded basis into every chart of its census
    lowered its largest z-degree in 22, and this choice reached the best of them in 33
    (docs/development/EXPERIMENTAL.md, r3.10i)."""
    L0 = [tuple(int(x) for x in r) for r in bases[0][1]]
    rays = support_rays(L0, negative)
    degrees = [chart_ray_degree(rays, L0, [tuple(int(x) for x in r) for r in L]) for _, L in bases]
    return min(range(len(bases)), key=lambda k: (degrees[k], k)), degrees


def moved_z_degree(op, N) -> int:
    """The z-degree of `op` (in the coordinates of Q_old) moved into the chart Q_new, where
    Q_old = N Q_new: op.change_chart(N).strip_content().z_degree, from the z-exponents alone.
    An exponent a becomes n(a) = N^T a; clearing the negative exponents and the monomial
    content leaves max_a sum_b n_b(a) - sum_b min_a n_b(a).  In terms of the new chart's nef
    basis X_b (n_b(a) = X_b . a) the first term is the stretch, (X_1 + ... + X_h) . a, which the
    support rays measure too (min_degree), and the second the shift: a term outside the new
    chart's orthant -- outside the Mori cone -- makes some X_b . a negative (r3.10j)."""
    h = len(N)
    imgs = [[sum(N[i][j] * a[i] for i in range(h)) for j in range(h)] for a in {a for a, _ in op._t}]
    return max(sum(v) for v in imgs) - sum(min(v[j] for v in imgs) for j in range(h))


def chart_hop_choice(ops, Q_cur, bases, negative=(0,)) -> tuple:
    """(index, here, scores): the MUM chart of `bases` ([(X, L)], mum_bases) in which the
    operators `ops` (in the coordinates of the chart Q_cur) are smallest -- by the largest,
    then the total of their moved z-degrees (moved_z_degree), then the support rays' total
    degree (chart_ray_degree), then the lower index -- or index None when that is no smaller
    than Q_cur itself.  `here` is the triple for Q_cur, scores[k] the one for chart k.

    The chart hop of solve(chart_hop=...) (r3.10j, experimental): the operators found on the
    cheap rungs say in which chart the missing ones are small.  Leaving the hardest operator
    of each recorded basis out, the chart where the others are smallest lowered its moved
    degree in 21 of the 44 slowest multi-chart h11 = 5 classes and raised it in 1 (support
    degree alone, min_degree: 18 and 5); chosen from the operators found through + Markov,
    19 and 2 (docs/development/EXPERIMENTAL.md)."""
    Q_cur = [tuple(int(x) for x in r) for r in charges_with_origin(Q_cur)]
    h = len(Q_cur)
    rays = support_rays(Q_cur, negative)

    def score(N, L):
        degs = [moved_z_degree(g, N) for g in ops]
        return (max(degs), sum(degs), chart_ray_degree(rays, Q_cur, L))

    here = score([[int(i == j) for j in range(h)] for i in range(h)], Q_cur)
    scores = []
    for _, L in bases:
        L = [tuple(int(x) for x in r) for r in charges_with_origin(L)]
        scores.append(score(chart_change_matrix(Q_cur, L), L))
    if not scores:
        return None, here, scores
    k = min(range(len(scores)), key=lambda i: (scores[i], i))
    return (k if scores[k] < here else None), here, scores


def charges_with_origin(charges) -> list:
    """The rows of a charge matrix with the origin column first (prepended as minus the row sums
    when the rows do not sum to zero), as mum_setup normalizes them."""
    Q = [tuple(int(x) for x in r) for r in charges]
    return [(-sum(r),) + r for r in Q] if any(sum(r) for r in Q) else Q


def mum_setup(charges, mori_rays, *, basis: int = 0, with_sums: bool = False,
              negative=(0,), lazy: bool = False, prefer_input: bool = False,
              count: bool = False, chart_method: str = "census",
              chart_limit: int = MIN_DEGREE_LIMIT, census_max_points: int | None = None,
              census_max_nodes: int | None = None, chart_fallback: str | None = None) -> dict:
    """Everything the search needs from the raw toric data, with no simplicial or
    unimodular assumption: a MUM charge matrix L (the `basis`-th unimodular subcone of
    the Kahler cone found by mum_bases), the Mori rays' coefficient vectors in it, and
    the monomial sets for the 'degree-1' ansaetze.  `charges` is any lattice basis of
    relations (origin column first); `mori_rays` the Mori-cone generators as relation
    vectors.

    prefer_input=True: if `charges` is itself a MUM chart (the Mori rays have
    nonnegative coordinates in its rows and every l_0 <= 0) and basis == 0, use it
    exactly as given -- same rows, same order -- instead of the first chart mum_bases
    returns, which can be the same chart with its rows permuted.  solve() sets this when
    it is handed a charge matrix rather than a polytope, so that coordinates supplied
    with it (e.g. its `rungs`) mean what the caller meant.

    count=True enumerates every MUM chart to report how many there are (n_bases) -- the
    behaviour before 2026-10-31, combinatorial in the Kahler rays (minutes to an hour for
    some h11 = 5 classes).  By default the enumeration stops at chart number `basis`, the
    same chart as before, and n_bases is None.

    chart_method="min_degree" (r3.10i, experimental) compares the first `chart_limit` charts of
    the census -- all of them MUM charts -- and takes the one of smallest degree on the period's
    support (min_degree_mum_chart: the smallest total degree of the support cone's rays; ties
    to the lower index, so chart 0 when no other is smaller); setup["chart_choice"] says which
    and by how much.  basis must be 0 and the input chart is not preferred.

    chart_method="cones" (r3.10l, experimental) builds one chart from the Kahler cone's simplicial
    cones around -K_V (cone_mum_chart: no candidate list, the least support degree among the
    unimodular ones or their stellar subdivisions); basis must be 0, the input chart is not
    preferred.  census_max_points / census_max_nodes (r3.10l, default None: no bound) bound the
    census (mum_bases' max_points, max_nodes); past them it raises ChartSearchTooLarge, or with
    chart_fallback="cones" takes cone_mum_chart's chart and records why in
    setup["chart_choice"] (method "cones", "fallback_from": "census").  setup["chart_search"]
    holds the census's size and the search's counts."""
    if chart_method not in ("census", "min_degree", "cones"):
        raise ValueError("chart_method must be 'census', 'min_degree' or 'cones'")
    if chart_fallback not in (None, "cones"):
        raise ValueError("chart_fallback must be None or 'cones'")
    if chart_method in ("min_degree", "cones"):
        if basis or (count and chart_method == "cones"):
            raise ValueError(f"chart_method={chart_method!r} chooses the chart itself: basis=0"
                             + (", count=False" if chart_method == "cones" else ""))
        prefer_input = False
    Qf = [tuple(int(x) for x in r) for r in charges]
    if any(sum(r) for r in Qf):
        Qf = [(-sum(r),) + r for r in Qf]
    search = {}
    choice = None
    if chart_method == "cones":
        bases = [cone_mum_chart(charges, mori_rays, negative=negative, stats=search)]
        choice = {"method": "cones", **{k: search[k] for k in ("support_degree", "pick")}}
    else:
        try:
            bases = mum_bases(charges, mori_rays, negative=negative, with_sums=with_sums,
                              limit=None if count else
                              (chart_limit if chart_method == "min_degree" else basis + 1),
                              max_points=census_max_points, max_nodes=census_max_nodes,
                              stats=search)
        except ChartSearchTooLarge as exc:
            if chart_fallback != "cones" or basis or count:
                raise
            fb = {}
            bases = [cone_mum_chart(charges, mori_rays, negative=negative, stats=fb)]
            choice = {"method": "cones", "fallback_from": chart_method, "reason": str(exc),
                      **{k: fb[k] for k in ("support_degree", "pick")}}
            search = {**search, "fallback": fb}
    if not bases:
        raise ValueError("no unimodular simplicial subcone of the Kahler cone with l_0 <= 0 "
                         "found; retry with with_sums=True or lift the l_0 convention "
                         "(mum_bases(..., require_nonpositive_origin=False))")
    if basis >= len(bases):
        raise ValueError(f"basis={basis}: the census has only {len(bases)} MUM chart"
                         f"{'s' if len(bases) != 1 else ''} (numbered from 0)")
    if chart_method == "min_degree" and choice is None:
        basis, degrees = min_degree_mum_chart(bases, negative)
        choice = {"method": "min_degree", "index": basis, "considered": len(bases),
                  "limit": None if count else chart_limit,
                  "ray_degree": degrees[basis], "ray_degree_chart0": degrees[0]}
    X, L = bases[basis]
    if prefer_input and basis == 0 and choice is None and all(r[0] <= 0 for r in Qf):
        try:
            check_mum_basis(Qf, mori_rays)
            h = len(Qf)
            X, L = tuple(tuple(int(i == j) for j in range(h)) for i in range(h)), [tuple(r) for r in Qf]
        except ValueError:
            pass                                # not a MUM chart: use mum_bases' choice
    coords = check_mum_basis(L, mori_rays)
    return {"charges": L, "nef_basis": X, "mori_coords": coords,
            "n_bases": len(bases) if count else None, "chart_method": chart_method,
            "chart_choice": choice, "chart_search": search, "bases": bases, "charges_input": Qf,
            "mori_monomials": frozenset({(0,) * len(L)} | set(coords)),
            # lazy=True leaves these to setup_monomials(): the Markov set is needed only
            # if the Mori rung does not close, the Graver set only if Markov does not
            "markov_monomials": None if lazy else markov_monomials(L),
            "graver_monomials": None if lazy else graver_monomials(L)}


def _setup_graver_elements(setup: dict):
    """4ti2's whole Graver basis for the setup's chart (graver_elements_4ti2), computed once and
    kept in setup['graver_elements']; None without a working 4ti2 `graver` program."""
    if "graver_elements" not in setup:
        setup["graver_elements"] = graver_elements_4ti2(setup["charges"])
    return setup["graver_elements"]


def setup_monomials(setup: dict, kind: str) -> frozenset | None:
    """setup['markov_monomials'], setup['graver_monomials'] or setup['graver_whole_monomials'],
    computed on first use.

    The Graver set ("graver": the set of the Graver levels, and of the graver powers unless
    solve(lattice_base=...) says otherwise) follows setup['graver_source'] (default "scan"),
    with R = setup['graver_radius'] (default 3):
      * "scan": the scan of the box |m_a| <= R (graver_monomials);
      * "4ti2": 4ti2's whole Graver basis (r3.9f; without 4ti2 the scan, with a warning);
      * "4ti2-box" (r3.10k (a)): 4ti2's elements with max |m_a| <= R (graver_monomials_radius);
        without 4ti2 "scan-exact", with a warning;
      * "scan-exact" (r3.10k (d)): the scan without its non-Graver vectors
        (graver_elements_scan(exact=True)) -- the same set as "4ti2-box", without 4ti2.
    "graver_whole" (r3.10k (b)): 4ti2's whole basis, or None without 4ti2.  4ti2 runs once per
    setup (setup['graver_elements'])."""
    key = f"{kind}_monomials"
    Q = setup["charges"]
    R = setup.get("graver_radius", 3)
    if kind == "graver_whole":
        if key not in setup:
            E = _setup_graver_elements(setup)
            setup[key] = None if E is None else _lattice_monomials(Q, E)
        return setup[key]
    if setup.get(key) is None:
        src = setup.get("graver_source", "scan")
        if kind == "markov":
            setup[key] = markov_monomials(Q)
        elif src == "4ti2":
            E = _setup_graver_elements(setup)
            if E is None:
                warnings.warn("graver_source='4ti2': no working 4ti2 graver program in this "
                              f"environment; the Graver set is the scan of the box |m_a| <= {R}",
                              stacklevel=2)
                setup[key] = graver_monomials(Q, R)
            else:
                setup[key] = _lattice_monomials(Q, E)
        elif src == "4ti2-box":
            E = _setup_graver_elements(setup)
            if E is None:
                warnings.warn("graver_source='4ti2-box': no working 4ti2 graver program in this "
                              "environment; the Graver set is the exact scan of the box "
                              f"|m_a| <= {R} (scan-exact: the same set)", stacklevel=2)
                setup[key] = _lattice_monomials(Q, graver_elements_scan(Q, R, exact=True))
            else:
                setup[key] = graver_monomials_radius(Q, R, E)
        elif src == "scan-exact":
            setup[key] = _lattice_monomials(Q, graver_elements_scan(Q, R, exact=True))
        elif src == "scan":
            setup[key] = graver_monomials(Q, R)
        else:
            raise ValueError(f"graver_source must be one of {GRAVER_SOURCES}, not {src!r}")
    return setup[key]


def _cytools_data(cy, cap: bool = True) -> tuple:
    """(charge matrix with origin column first, Mori rays as relation vectors) of a
    CYTools CalabiYau; cap=True uses mori_cone_cap when available."""
    Q = cy.glsm_charge_matrix(include_origin=True)
    Q = [tuple(int(x) for x in r) for r in (Q.tolist() if hasattr(Q, "tolist") else Q)]
    cone = None
    if cap and hasattr(cy, "mori_cone_cap"):
        cone = cy.mori_cone_cap(in_basis=False)          # relation vectors, origin first
        _cytools_data.source = "mori_cone_cap (M_cap: intersection over the 2-face-equivalent phases)"
    if cone is None:
        cone = cy.toric_mori_cone(in_basis=False, include_origin=True)
        _cytools_data.source = ("toric_mori_cone of this phase (cap=False)" if not cap else
                                "toric_mori_cone of this phase -- WARNING: this CYTools has no "
                                "mori_cone_cap, so M_V is used instead of M_cap")
    rays = cone.extremal_rays() if hasattr(cone, "extremal_rays") else cone.rays()
    rays = [tuple(int(x) for x in r) for r in (rays.tolist() if hasattr(rays, "tolist") else rays)]
    ncol = len(Q[0])
    rays = [(-sum(r),) + r if len(r) == ncol - 1 else r for r in rays]   # origin entry added
    if any(len(r) != ncol for r in rays):
        raise ValueError(f"Mori rays of length {len(rays[0])} against {ncol} charge columns "
                         f"(origin included): this CYTools returns the cone in another format")
    return Q, rays


def _cytools_kappa(cy, charges) -> dict | None:
    """Triple intersection numbers in the basis dual to `charges` from CYTools, or None
    if the API differs from what this expects (in_basis=True numbers keyed by basis
    positions; divisor_basis() the column indices with the origin at 0)."""
    try:
        kb = cy.intersection_numbers(in_basis=True)
        if not isinstance(kb, dict):
            kb = {tuple(k): v for k, v in dict(kb).items()}
        basis = [int(i) for i in cy.divisor_basis()]
        return kappa_in_chart(kb, basis, charges)
    except Exception:  # pragma: no cover - CYTools API drift
        return None


def require_favorable(cy):
    """Raise ValueError unless the polytope of the CYTools CalabiYau `cy` is favorable (N
    lattice), as solve(points=) does: the theorems are stated for favorable polytopes, where
    the toric divisors span H^2(X) and dim H^3 of the mirror is 2 h11 + 2.  Since 1.0.0rc1 also
    on the paths solve(cy=) and from_cytools (Reviewer C).  An object without a polytope is
    reported in a warning and let through."""
    poly = None
    for get in (lambda: cy.polytope(), lambda: cy.triangulation().polytope()):
        try:
            poly = get()
        except Exception:                            # noqa: BLE001 -- try the next way
            continue
        if poly is not None:
            break
    if poly is None or not hasattr(poly, "is_favorable"):
        warnings.warn("cannot read the polytope of this CalabiYau object: favorability not "
                      "checked", RuntimeWarning, stacklevel=3)
        return
    if not poly.is_favorable(lattice="N"):
        raise ValueError("non-favorable polytope: the toric divisors do not span H^2(X), so "
                         "the GLSM period only sees a sub-family; the theorems behind a proof "
                         "are stated for favorable polytopes")


def from_cytools(cy, *, cap: bool = True, basis: int = 0, gkz: bool = True,
                 max_order: int = 3, zdeg=None, chart: str = "mum", dense_zdeg: int = 4,
                 verbose: bool = False, mum_chart: str = "census", **kw) -> "PFIdeal":
    """PF ideal of the hypersurface of a CYTools CalabiYau object, end to end:

        p  = Polytope(points); cy = p.triangulate().cy()
        I  = from_cytools(cy)                      # computed in a MUM chart
        I.report(kappa=I.setup.get("kappa"))

    cap=True uses cy.mori_cone_cap(in_basis=False).extremal_rays() when the installed
    CYTools has it, else the toric Mori cone's extremal rays.  mum_setup builds the MUM
    charge matrix (unimodular subcone of the Kahler cone, basis index `basis`), the
    period is GLSMPeriod(L) (see PFIdeal.from_charges for why), the GKZ box operators of the Mori
    rays are seeded (gkz=True), and the search runs order by order with `zdeg` = a
    z-degree bound, or 'mori' / 'markov' / 'graver' for the explicit degree-1 monomial
    sets (default 'markov').

    chart='mum' (default) computes directly in the MUM chart.  chart='dense' computes
    in CYTools' own chart (identity block: condition (a) holds, the support is dense)
    with a plain z-degree bound `dense_zdeg`, then changes to the MUM chart and
    saturates -- the better route when the MUM chart's support is thin (non-unimodular
    Mori cone); the C(z) ideal and the rank certificate are the same in both.
    I.setup holds the charts, the Mori coordinates, the monomial sets and (when
    CYTools provides intersection numbers) 'kappa' for check_indicial / report."""
    require_favorable(cy)                            # 1.0.0rc1: as solve(points=) (Reviewer C)
    Q, rays = _cytools_data(cy, cap)
    setup = mum_setup(Q, rays, basis=basis, chart_method=mum_chart)
    setup["mori_cone"] = _cytools_data.source
    L = setup["charges"]
    kappa = _cytools_kappa(cy, L)
    if chart == "dense":
        if support_dimension(Q) != len(Q):
            raise ValueError("CYTools' chart does not satisfy condition (a); use chart='mum'")
        I0 = PFIdeal.from_charges(Q, cy=cy, **kw)
        I0.setup = dict(setup, computed_in=Q, kappa=_cytools_kappa(cy, Q))
        if gkz:
            I0.seed_gkz(relations=rays)
        I0.build(max_order, dense_zdeg, verbose=verbose)
        I = I0.change_chart(L)
        I.setup = dict(I0.setup, dense_ideal=I0)
        I.saturate(verbose=verbose)
    else:
        I = PFIdeal.from_charges(L, mori_rays=rays, cy=cy, **kw)
        I.setup = dict(setup, computed_in=L)
        if gkz:
            I.seed_gkz(relations=rays)
        zset = {"mori": setup["mori_monomials"], "graver": setup["graver_monomials"],
                "markov": setup["markov_monomials"], None: setup["markov_monomials"]}.get(zdeg, zdeg)
        for k in range(2, max_order + 1):
            I.search(k, zset, verbose=verbose)
    if kappa is not None:
        I.setup["kappa"] = kappa
    return I


# --------------------------------------------------------------------------------------
# GLSM period
# --------------------------------------------------------------------------------------

class GLSMPeriod:
    """Fundamental period about MUM from GLSM charges (HKTY):

        c(n) = prod_j (-l^(0)_j . n)! / prod_i (l_i . n)!

    `charges` is the h11 x (number of columns) charge matrix whose rows are a lattice
    basis in whose orthant the support cone lies (a MUM chart, or any chart with an
    effective dual basis); c(n) = 0 when some divisor column has l_i . n < 0.  The
    layout is checked: either the origin (hypersurface) column comes first, with
    entries <= 0 and every row summing to 0 (CYTools' include_origin=True), or there
    is no origin column (include_origin=False) and one is prepended as minus the row
    sums.  `negative` lists the equation columns (default [0]: one hypersurface; e.g.
    [0, 1] for a codimension-2 CICY).  Coefficients are computed on demand (fmpz)."""

    def __init__(self, charges, negative=(0,), cy=None):
        rows = [tuple(int(x) for x in row) for row in charges]
        self.cy = cy
        self.negative = set(negative)
        sums = [sum(r) for r in rows]
        if self.negative == {0} and any(sums):
            if all(r[0] <= 0 for r in rows) and any(r[0] < 0 for r in rows):
                raise ValueError("charge rows do not sum to zero; this is not a CY "
                                 "charge matrix with its origin column first")
            rows = [(-s,) + r for r, s in zip(rows, sums)]        # include_origin=False
        if any(r[j] > 0 for r in rows for j in self.negative):
            raise ValueError(f"equation column(s) {sorted(self.negative)} must be <= 0; "
                             f"got rows {rows}")
        self.charges = self.glsm = rows
        self.h11 = len(rows)
        self.support_dim = support_dimension(rows, self.negative)
        ncol = len(rows[0])
        self.positive = [j for j in range(ncol) if j not in self.negative]
        self._c = {}
        self._enum = None
        self._extended = -1

    def coeff(self, n) -> fmpz:
        n = tuple(n)
        v = self._c.get(n)
        if v is None:
            dots = [sum(row[j] * x for row, x in zip(self.charges, n)) for j in range(len(self.charges[0]))]
            if any(dots[j] < 0 for j in self.positive) or any(dots[j] > 0 for j in self.negative):
                v = _ZERO
            else:
                num = _ONE
                for j in self.negative:
                    num *= factorial(-dots[j])
                den = _ONE
                for j in self.positive:
                    den *= factorial(dots[j])
                if num % den != 0:
                    raise ValueError(f"non-integral coefficient at n = {n}; check the charges")
                v = num // den
            self._c[n] = v
        return v

    def support_layer(self, M: int) -> list:
        """Support points of total degree M (from the cone inequalities)."""
        if self._enum is None:
            self._enum = _SupportEnumerator(self.charges, self.negative)
        return self._enum.layer(M)

    def extend(self, degree: int):
        """Precompute c(n) on the support up to total degree `degree` (coefficients are
        computed on demand anyway; this only walks the support)."""
        for d in range(self._extended + 1, degree + 1):
            for n in self.support_layer(d):
                self.coeff(n)
        self._extended = max(self._extended, degree)

    def __repr__(self):
        return f"GLSMPeriod(h11={self.h11}, {len(self._c)} coefficients cached)"


# ---- public names for helpers the scripts and notebooks use ---------------------------
cytools_data = _cytools_data          # (charge matrix, Mori rays) of a CYTools CalabiYau
cytools_kappa = _cytools_kappa        # its triple intersection numbers in a chart
lattice_coordinates = _lattice_coordinates
__all__ += ["cytools_data", "cytools_kappa", "lattice_coordinates", "c3_from_kappa"]
