"""
toricpf.multimodular -- a multimodular null-space backend for toricpf.ideal.

It is installed into PFIdeal on first use -- PFIdeal(..., method="multimodular"),
toricpf.solve(..., method="multimodular") or enable() -- never on import.

    import toricpf
    I = toricpf.PFIdeal.from_charges(L, mori_rays=rays, method="multimodular")
    I.mm.rows = "identity"                   # series-free rows (default "series")
    I.mm.workers = 4                         # rows, and extra primes, in 4 processes ('auto')
    I.mm.threads = 4                         # FLINT threads inside each elimination ('auto')
    I.mm.prime_bits = 31                     # smaller primes: cheaper elimination, more primes
    I.mm.last, I.mm.total                    # rows, primes used, seconds per phase

    J = toricpf.solve(points=..., method="multimodular", rows="identity", workers="auto")

    from toricpf import multimodular as mm
    mm.enable(rows="identity", workers="auto", threads="auto")
    J = toricpf.solve(points=...)            # every PFIdeal built afterwards, solve() included
    J.mm.total                               # what its null spaces cost, phase by phase
    mm.disable()                             # (an explicit method= always wins)

Everything else is the existing code: gauging, _accept, search_certified, CzBasis, the
rank bound, the certificates.  The path replaces two things, the null space of a search
(PFIdeal._kernel) and the continuation of a kernel (PFIdeal.deepen_search).

How a null space is computed
----------------------------
1. Rows are made mod p1 = toricpf.ideal._P61 (2^61 - 1) only, as machine words.  With a
   GLSMPeriod, c(n) mod p comes from factorial / inverse-factorial tables, so no bigint
   coefficient is ever formed (other period objects are read exactly and reduced).
2. Rows stream into a tracker that keeps the labels of a maximal independent set of them
   (at most n, the number of unknowns) and the reduced echelon form of their span, in
   blocks: a new batch is reduced against the blocks by matrix products, rows already in
   the span are recognised from a 4-column random sketch and dropped, and only the new
   residues are eliminated.  A batch costs O(new rows x rank x n), not an elimination of
   everything kept so far; memory is the echelon form, O(n^2) words, whatever the depth.
3. The kernel of the kept rows is read off the echelon form and put in canonical form --
   reduced echelon form for the term order, pivot = leading monomial, pivot entry 1 -- and
   the same is done mod further primes, re-evaluating only the <= n kept rows (recon_batch
   primes at a time, in parallel with workers > 1).  The canonical forms are combined by
   CRT and rational reconstruction, and the result X is confirmed mod one more prime q: by
   a product, the kept rows mod q annihilate X (the default since r3.10c), or by comparing
   X with their canonical form mod q (confirm='canonical').  The
   number of primes is set by the size of the answer (the operators' coefficients), not
   by the size of c(n): usually one prime plus the confirming one.  Smaller primes
   (prime_bits) make each elimination cheaper and need more of them.
4. A prime is never trusted: one at which the kept rows lose rank, or whose pivot pattern
   comes later than the best one seen, is discarded (rank mod p <= rank over Q, and the
   rational pattern is the earliest one).

Rigour.  The kept rows are independent mod p1, hence over Q, so the reconstruction returns
exactly their kernel.  What an unlucky p1 could do is underestimate the rank of the
truncated system (and so could the sketch, if it called an independent row dependent --
probability p1^-4 per row): the kernel is then too big, never too small, the extra
operators fail certification, and search_certified deepens as it does today.  With search_certified --
which solve() uses -- the output carries the same proof as before.  A bare search() now
relies on 2^61 - 1 not dividing the minor that fixes the rank of the truncated system
(the 'modular' path assumes this for its stopping rule too, but then re-checks every row
exactly, which this path deliberately does not do).

Series-free rows (rows="identity")
----------------------------------
certify_annihilation writes  [z^N] L w0 = C(N) Phi(N),  Phi = sum_a P_a(N-a) num_a(N) den_a(N),
on the regions N_i = c_i < amax_i (i in B), N_i >= amax_i (i not in B), and L w0 = 0 iff
Phi vanishes on each region's lattice points -- a polynomial identity on every coset of
positive dimension, point checks on the 0-dimensional ones.  Phi is linear in the
coefficients of L, so with L unknown the same regions give rows: Phi at random integer
points of each coset (one point serves every prime) and at the points of the
0-dimensional regions.  Each coset gets batches of random rows until a batch is not fully
independent; then, with probability >= 1 - deg(Phi)/p, it can add nothing more.  This
finds the annihilators inside the box exactly -- not those of a truncated series -- with
about n + (number of cosets) rows, no factorials, no support enumeration and no
unisolvence depth, so search_certified has nothing to deepen.  If a certificate fails
anyway, the next search of that box uses series rows (search_certified passes
min_row_degree).  The regions depend only on the z-exponents of the box and are cached.

Sizes (mm3)
-----------
Nothing here may assume a small box.  Rows are made and tracked a chunk of about
_CHUNK_ENTRIES row entries at a time (a round over thousands of cosets, a deep layer), and
not at all once the tracker has full rank; the worker pools are used only above
_ROWS_PAR_ENTRIES row entries (rows, extra primes) and _CERT_PAR_WORK regions x terms
(certificates); the extra primes evaluated side by side are capped by the physical memory
(_mem_parallel).  None of this changes a kernel or a certificate: the tracker sees the same
rows in the same order, and certificates are read in region order.

Gauge table mod p (mm4)
-----------------------
For method="multimodular" the gauge table keeps its echelon form mod p (_ModGaugeTable),
reducing only the rows added since its last use: no exact rref of the products is ever
formed, on any rung.  The new operators are reduced against one another's products mod p
too, and one is dropped only if a second prime agrees.  A bad prime can only gauge fewer
or different (still valid) coordinates -- never lose an annihilator.  The cosets of the
identity rows and of the certificates come from one cached computation (_coset_geometry).

Coset geometry (mm5)
--------------------
_coset_geometry has two backends, chosen by set_geometry(mode): 'fm' (Fourier-Motzkin, the
original), 'normaliz' (PyNormaliz: module generators and recession rank -- 12x faster on
THIN5's Graver box, where it agreed on all 606 regions), 'both' (compute both, raise on a
difference, use Fourier-Motzkin's) and 'auto' (Normaliz if PyNormaliz imports; the default until
r3.11.76 -- since r3.11.77 'fm' is, as fast on the h11 = 5 benchmark of 10 Nov).
A certificate checks Phi on every coset with lattice points, and any point of a coset gives
the same verdict, so either backend gives a proof; with 'normaliz' its completeness rests on
Normaliz.  Its answers are checked (generators at level 1 and inside the region, rays in the
recession cone, rank of the rays = recession rank), and its 'no lattice points' is confirmed
by Fourier-Motzkin: a backend that wrongly found nothing would make a region vacuous.  Only
'fm' reproduces certify_annihilation region by region.  certify_fast passes the mode to its
worker processes.

mm6: the Fourier-Motzkin backend works on primitive integer rows (pruned after every
elimination), takes the recession span from the implicit equalities (a few feasibility tests,
not one null space per (k-1)-subset of the rows) and the base points by project-and-lift (not
a scan of a bounding box), with Chernikov's rule keeping every chain of eliminations small:
the same cosets on 2375 regions, the same certificates record by record, 6.5x faster on
THIN5's Graver box and 15x on an h = 6 product (50-170x on the region with k = h) -- so 'both'
costs about twice Normaliz alone.  The integer helpers live in toricpf.ideal (2026.10.21.6), whose
_cone_span (support_dimension) uses them too.

Novelty-first (r3.8b; solve()'s default since r3.8b.3)
------------------------------------------------------
The number of primes a null space needs is set by its largest coefficients, and those belong
to the operators that are new within the box but redundant over C(z): on the h11 = 4 class
14866d03a0de its closing null space needed 13 primes, the operators of its C(z)-basis 6.
search_certified(basis=...) certifies only the operators that add a C(z)-direction, and it
decides that modulo 2^61 - 1.  So with mm.novelty_first a null space that the first two
primes p1 = 2^61 - 1 and p2 do not settle (same pivots at both, but not every row comes back
from p1 and agrees with p2) is returned as an _NFKernel: the rows that do come back are
exact, the others are kept as CRT residues modulo p1 p2 -- nonzero multiples, modulo p1 and
modulo p2, of the exact operators, and the gauge table (mod p1), _accept (mod p1, then p2)
and the C(z)-counts (mod p1) read nothing else.  search_certified then reconstructs only the
rows it certifies (PFIdeal._make_exact: the reconstruction replayed on those rows alone, so
each gets exactly the value the full reconstruction gives, with as many primes as its own
coefficients need), and solve() drops the residue generators at the end (drop_residues).
Everything the proof uses is exact and certified as before; a residue operator can only gauge
-- as an uncertified operator could already (r3.6).  When the false-operator screen is on, or
a round is deepened, the whole kernel is reconstructed, as without the flag.
"""

from __future__ import annotations

import atexit
import heapq
import itertools
import os
import random
import time
from fractions import Fraction
from math import gcd, isqrt, lcm
from operator import itemgetter

from flint import fmpz_mat, nmod_mat

from . import ideal as _pf
from . import linalg as _la
from .ideal import (Ansatz, Certificate, RegionCheck, SearchStep, __version__, _fm_chain,
                    _integer_kernel, _iprune, _lattice_points, _lift, _Poly, _projections,
                    _recession_span, _witness)

__all__ = ["MMConfig", "enable", "disable", "install", "default_primes", "certify_fast",
           "set_geometry", "normaliz_available", "coset_geometry", "shutdown_pools",
           "drop_residues", "novelty_first_possible"]

# Sizes, so that nothing tuned on h <= 5 misbehaves at larger h (mm3):
#   _CHUNK_ENTRIES     rows are made and tracked a chunk at a time, about this many row
#                      entries (rows x unknowns) at once: memory no longer grows with the
#                      number of cosets of a round or the support points of a layer;
#   _ROWS_PAR_ENTRIES  a batch of rows goes to the worker pool only above this many entries
#                      (a fixed row count was too eager for small boxes, too shy for big ones);
#   _CERT_PAR_WORK     a certificate's regions go to the pool only above this many
#                      (regions x terms of the operator);
#   _mem_parallel(n)   at most this many n x n systems are evaluated side by side (extra
#                      primes of a reconstruction), from the physical memory.
_CHUNK_ENTRIES = 1 << 21
_ROWS_PAR_ENTRIES = 1 << 18
_CERT_PAR_WORK = 20000


def _mem_parallel(n: int) -> int:
    """How many n x n systems of Python ints fit side by side in half the physical memory
    (at least 1): the cap on the primes evaluated at once in a reconstruction."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 1 << 20
    per = 64 * n * n + (1 << 26)          # rows as Python ints, the nmod_mat, slack
    return max(1, int(total // 2 // per))


# --------------------------------------------------------------------------------------
# primes
# --------------------------------------------------------------------------------------

_SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_PRIMES = {}


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24."""
    if n < 2:
        return False
    for q in _SMALL:
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while not d & 1:
        d >>= 1
        s += 1
    for a in _SMALL:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def default_primes(k: int, first: int | None = None) -> list:
    """k primes: `first` (default toricpf.ideal._P61 = 2^61 - 1, the prime the 'modular' path
    tracks ranks with, so both paths stop at the same depth), then the primes below it."""
    first = int(_pf._P61 if first is None else first)
    lst = _PRIMES.setdefault(first, [first])
    q = lst[-1] - 1
    while len(lst) < k:
        if _is_prime(q):
            lst.append(q)
        q -= 1
    return lst[:k]


def _ncpu(k) -> int:
    """'auto' -> the number of CPUs; None / 0 / 1 -> 0 (no pool); else int(k)."""
    if k == "auto":
        return os.cpu_count() or 1
    k = int(k or 0)
    return k if k > 1 else 0


class MMConfig:
    """Settings of the multimodular path, kept as I.mm.

    rows         'series' (the rows of the existing search, mod p) or 'identity' (series-free)
    workers      processes for row generation and for the extra primes of a reconstruction
                 (0 or 1: none; 'auto': one per CPU); used with a GLSMPeriod
    threads      FLINT threads inside each elimination (flint.ctx.threads) while a null space
                 is computed; None leaves FLINT's setting alone, 'auto' = one per CPU
    prime_bits   size of the primes: 61 (default; the first is 2^61 - 1, the prime of the
                 'modular' path), 31 (first 2^31 - 1), or any 20..62 (largest primes below
                 2^bits).  The first prime does all the elimination; the others only re-evaluate
                 the <= n kept rows, so smaller primes trade a cheaper elimination for more of
                 them -- and a larger failure probability (deg / p) for the random rows
    recon_batch  further primes evaluated at once while there is no reconstruction yet
                 (default: workers, at least 1), in parallel with workers > 1; a candidate
                 reconstruction is confirmed by one prime at a time
    step         rows eliminated at a time inside the tracker
    fast_certify certificates by certify_fast (same proof, Phi built in each region's free
                 coordinates; regions in parallel with workers > 1); False: toricpf.ideal's
    chunk        a layer / round with fewer rows than this is made in-process
    novelty_first  inside search_certified(basis=...), keep a null space that the first two
                 primes do not settle modulo p1 p2, and reconstruct only the rows that are
                 certified (r3.8b; solve() sets it by default since r3.8b.3; needs 2^61 - 1 first)
    numpy_rows   the identity rows of a batch of points computed with numpy (r3.8c; default
                 True): the same rows, entry for entry, at a fraction of the Python time;
                 used when numpy imports and the prime is one it can multiply mod exactly
                 (the default 61-bit primes, any prime < 2^32), else the plain rows
    confirm      how a reconstruction is confirmed modulo one more prime q: 'product' (r3.9;
                 the default since r3.10c) -- the kept rows mod q must annihilate X,
                 S_q X = 0 mod q, one product of r x n by n x dim (see
                 _System._product_confirms); 'canonical' (the default before r3.10c) -- the
                 kept rows' kernel mod q in canonical form, one elimination, must equal X mod
                 q.  Where the product cannot decide (a kept row vanishing mod q, a denominator
                 of X divisible by q, a kernel in the coordinates of an old one, K0), or
                 rejects X, q's canonical form is used as with 'canonical'
    incremental  incremental elimination across rungs (r3.10a; the default since r3.10f, after
                 three 200-class checks and the bench gave the same answers and presentations):
                 with identity rows, the null space of a box continues the last one of the
                 same order -- its kept rows are carried over, rescaled to the new box and
                 extended to the new columns, newly gauged columns get a unit row -- instead
                 of starting from nothing (_incremental_kernel; the design is in the multimodular note).
                 incremental=False: every null space from nothing, as before r3.10f.  The
                 state kept between boxes raises the peak memory of a null space of up to
                 about 11600 columns to 2 d^2 words (about 2 GB at the default incremental_mb)
    incremental_step  the largest share of new columns a box may bring and still continue
                 (default 0.3); a bigger step starts afresh, which is then the cheaper of the two
    incremental_mb  the most memory (MB) the state kept between boxes may take (default 2048):
                 a null space on d columns is recorded and kept only if its 2 d^2 words fit
                 (about 11600 columns at the default); a larger one runs as on the default
                 path, recording nothing, and the next box starts afresh
    primes       explicit list of primes (overrides prime_bits)
    max_primes   give up a reconstruction after this many primes
    batch        first batch of random rows per coset (rows='identity'), x4 per round
    seed         of the random points (rows='identity')
    last         statistics of the last null space: rows made / kept, the primes (count and
                 list), and the seconds spent on regions, rows, elimination, reconstruction
    history      the same for every null space of this ideal, in order
    total        their sum ('max primes': the most any one of them needed), and the number
                 and seconds of the certificates ('certificates', 'certify seconds')
    """

    def __init__(self, rows="series", workers=0, primes=None, chunk=256, max_primes=64,
                 batch=4, seed=1, prime_bits=61, recon_batch=None, threads=None, step=512,
                 fast_certify=True, novelty_first=False, numpy_rows=True, confirm="product",
                 incremental=True, incremental_step=0.3, incremental_mb=2048):
        if rows not in ("series", "identity"):
            raise ValueError("rows must be 'series' or 'identity'")
        if confirm not in ("canonical", "product"):
            raise ValueError("confirm must be 'canonical' or 'product'")
        if not 20 <= int(prime_bits) <= 62:
            raise ValueError("prime_bits must be between 20 and 62")
        if not 0 <= float(incremental_step) <= 1:
            raise ValueError("incremental_step must be between 0 and 1")
        if float(incremental_mb) < 0:
            raise ValueError("incremental_mb must be >= 0")
        self.rows, self.workers, self.primes, self.chunk = rows, workers, primes, chunk
        self.max_primes, self.batch, self.seed = max_primes, batch, seed
        self.prime_bits, self.recon_batch = int(prime_bits), recon_batch
        self.threads, self.step, self.fast_certify = threads, int(step), bool(fast_certify)
        self.novelty_first = bool(novelty_first)
        self.numpy_rows = bool(numpy_rows)
        self.confirm = confirm
        self.incremental = bool(incremental)
        self.incremental_step, self.incremental_mb = float(incremental_step), float(incremental_mb)
        self.last, self.history, self.total = {}, [], {}

    @property
    def nworkers(self) -> int:
        return _ncpu(self.workers)

    def record(self, stats: dict):
        """Store the statistics of one null space (last, history, total)."""
        self.last = stats
        self.history.append(stats)
        T = self.total
        T["null spaces"] = T.get("null spaces", 0) + 1
        for k in ("seconds", "t regions", "t support", "t rows", "t eliminate",
                  "t reconstruct"):
            T[k] = round(T.get(k, 0.0) + stats.get(k, 0.0), 3)
        if "t extend" in stats:                    # r3.10, MMConfig(incremental=True)
            T["t extend"] = round(T.get("t extend", 0.0) + stats["t extend"], 3)
        if str(stats.get("incremental", "")).startswith("continued"):
            T["incremental continued"] = T.get("incremental continued", 0) + 1
            T["rows carried"] = T.get("rows carried", 0) + stats.get("rows carried", 0)
        for k in ("rows made", "rows kept"):
            T[k] = T.get(k, 0) + stats.get(k, 0)
        T["max primes"] = max(T.get("max primes", 0), stats.get("primes", 0))
        if "nf rows" in stats:                     # a null space kept modulo p1 p2 (r3.8b)
            T["nf null spaces"] = T.get("nf null spaces", 0) + 1
            T["nf residue rows"] = T.get("nf residue rows", 0) + stats["nf residue rows"]
        if stats.get("confirmed by product"):      # r3.9, MMConfig(confirm="product")
            T["confirmed by product"] = T.get("confirmed by product", 0) + 1

    def first_prime(self) -> int:
        b = self.prime_bits
        if b == 61:
            return int(_pf._P61)
        q = (1 << b) - 1                 # 2^31 - 1 is itself prime
        while not _is_prime(q):
            q -= 1
        return q

    def prime(self, i: int) -> int:
        if self.primes is not None:
            if i >= len(self.primes):
                raise RuntimeError(f"ran out of primes ({len(self.primes)} given)")
            return int(self.primes[i])
        return default_primes(i + 1, first=self.first_prime())[i]

    def copy(self) -> "MMConfig":
        return MMConfig(self.rows, self.workers, self.primes, self.chunk, self.max_primes,
                        self.batch, self.seed, self.prime_bits, self.recon_batch,
                        self.threads, self.step, self.fast_certify, self.novelty_first,
                        self.numpy_rows, self.confirm, self.incremental, self.incremental_step,
                        self.incremental_mb)

    def __repr__(self):
        return (f"MMConfig(rows={self.rows!r}, workers={self.workers}, threads={self.threads}, "
                f"prime_bits={self.prime_bits}, "
                f"primes={'default' if self.primes is None else len(self.primes)}"
                + (", novelty_first=True" if self.novelty_first else "")
                + ("" if self.numpy_rows else ", numpy_rows=False")
                + ("" if self.confirm == "product" else f", confirm={self.confirm!r}")
                + (", incremental=False" if not self.incremental else
                   "" if (self.incremental_step, self.incremental_mb) == (0.3, 2048) else
                   f", incremental step {self.incremental_step:g}, {self.incremental_mb:g} MB")
                + ")")


class _Threads:
    """with _Threads(n): FLINT runs with n threads (no-op for None or without flint.ctx)."""

    def __init__(self, n):
        self.n, self.old = (None if n is None else (_ncpu(n) or 1)), None

    def __enter__(self):
        if self.n is not None:
            try:
                import flint
                self.old = flint.ctx.threads
                flint.ctx.threads = self.n
            except Exception:  # noqa: BLE001 -- a flint without ctx.threads: leave it
                self.old = None
        return self

    def __exit__(self, *exc):
        if self.old is not None:
            import flint
            flint.ctx.threads = self.old
        return False


# --------------------------------------------------------------------------------------
# rows mod p (module level, so that worker processes can run them)
# --------------------------------------------------------------------------------------

_FACT = {}      # p -> (k! mod p, 1/k! mod p), per process


def _tables(p, need):
    t = _FACT.get(p)
    if t is None or len(t[0]) <= need:
        if need >= p:
            raise ValueError(f"p = {p} is not larger than the factorial arguments ({need})")
        size = min(max(need + 1, 2 * len(t[0]) if t else 512), p)
        fac = [1] * size
        for i in range(1, size):
            fac[i] = fac[i - 1] * i % p
        inv = [1] * size
        inv[-1] = pow(fac[-1], p - 2, p)
        for i in range(size - 1, 0, -1):
            inv[i - 1] = inv[i] * i % p
        t = _FACT[p] = (fac, inv)
    return t


def _closed_cmod(lcols, neg, p):
    """n -> c(n) mod p for c(n) = prod_e (-l_e.n)! / prod_j (l_j.n)!, 0 off the support."""
    cache = {}
    tab = [_tables(p, 512)]

    def c(m):
        v = cache.get(m)
        if v is None:
            fac, inv = tab[0]
            v = 1
            for j, l in enumerate(lcols):
                d = 0
                for x, y in zip(l, m):
                    if x:
                        d += x * y
                isneg = j in neg
                if (d > 0) if isneg else (d < 0):
                    v = 0
                    break
                d = -d if isneg else d
                if d >= len(fac):
                    tab[0] = _tables(p, d if 2 * d >= p else 2 * d)
                    fac, inv = tab[0]
                v = v * (fac[d] if isneg else inv[d]) % p
            cache[m] = v
        return v
    return c


def _series_row(N, groups, n, p, cfun):
    """Entry (a, b) = (N-a)^b c(N-a) mod p; None for a zero row."""
    row, nz = [0] * n, False
    for a, entries in groups:
        m = tuple(x - y for x, y in zip(N, a))
        if min(m) < 0:
            continue
        cm = cfun(m)
        if not cm:
            continue
        for idx, b in entries:
            v = cm
            for mi, bi in zip(m, b):
                if bi:
                    v = v * pow(mi, bi, p) % p
            if v:
                row[idx] = v
                nz = True
    return row if nz else None


def _identity_row(N, groups, n, p, lcols, reg):
    """Entry (a, b) = (N-a)^b num_a(N) den_a(N) mod p for the terms a present in the
    region (the certificate's Phi, column by column); None for a zero row."""
    Ap, facs = reg
    dots = [sum(x * y for x, y in zip(l, N)) for l in lcols]
    row, nz = [0] * n, False
    for gi in Ap:
        a, entries = groups[gi]
        nf, df = facs[gi]
        F = 1
        for e, te, cnt in nf:
            y = -dots[e]
            for i in range(1, cnt + 1):
                F = F * ((y - te + i) % p) % p
        for j, sm, cnt in df:
            x = dots[j]
            for i in range(cnt):
                F = F * ((x - sm - i) % p) % p
        if not F:
            continue
        m = [(x - y) % p for x, y in zip(N, a)]
        for idx, b in entries:
            v = F
            for mi, bi in zip(m, b):
                if bi:
                    v = v * pow(mi, bi, p) % p
            if v:
                row[idx] = v
                nz = True
    return row if nz else None


# ---- the identity rows with numpy (r3.8c) ------------------------------------------------
# The same entries as _identity_row, computed for a whole batch of points at once: the
# factors num_a(N) den_a(N) of every term a of the region, then the theta-monomials
# (N - a)^b, each from one of degree one less, as products of uint64 arrays mod p.  Exact:
# every product of two residues is formed in full (128 bits from 32-bit halves) and reduced,
# so the rows are equal, entry for entry, to _identity_row's (tests/test_multimodular.py
# compares them); only the time changes.  Used for the primes numpy can multiply: p < 2^32,
# and p = 2^61 - c with c < 2^12 (2^61 - 1 and the primes below it, which are all the default
# 61-bit primes).  Without numpy, for any other prime, or with MMConfig(numpy_rows=False):
# _identity_row, one entry at a time.
#
# r3.10d: all terms of a region at once.  Done term by term (r3.8c), a region of G terms cost
# about G (factors + theta-monomials) calls of the modular product on arrays of the batch's R
# points -- 19 million calls in the profile of 95e4939b20fb, their cost the calls' own, not the
# arithmetic.  Now each factor slot and each theta-monomial is one product on a G x R array:
# the terms sorted by their number of factors, so that the terms with a factor in slot s are a
# prefix; the linear forms l_j . N from the coordinates mod p; the values scattered into the
# columns by monomial.  The same residues (the factors in another order).  On the thin model's
# Graver rung (a test environment): 2-6x at order 2, 3.5-7x at order 3.  What a region needs of the
# geometry (`_np_region_plan`) is kept for the last few systems.

_NUMPY = None                 # the numpy module once imported, False if it is not there
_NP_OPS = {}                  # p -> (np, mul, add, sub)
_NP_MIN_ROWS = 16             # regions with fewer points in a batch get _identity_row
_NP_BY_REGION = True          # r3.10d; False: one term at a time, as in r3.8c (to compare)
_NP_CHUNK = 1 << 22           # uint64 entries a region's terms may take at once (32 MB)
_NP_PLANS = {}                # id(spec["regions"]) -> (that list, {region: plan}), the last 4


def _np():
    global _NUMPY
    if _NUMPY is None:
        try:
            import numpy
            _NUMPY = numpy
        except ImportError:                 # pragma: no cover - numpy is a requirement
            _NUMPY = False
    return _NUMPY or None


def _np_ops(p):
    """(np, mul, add, sub): elementwise x*y, x+y and x-y mod p on uint64 arrays of residues
    (0 <= x, y < p), or None when numpy is missing or cannot multiply mod this p exactly."""
    ops = _NP_OPS.get(p)
    if ops is not None or p in _NP_OPS:
        return ops
    np = _np()
    ops = None
    if np is not None and 2 < p < (1 << 61):
        u = np.uint64
        P = u(p)
        if p < (1 << 32):
            def mul(x, y):
                return (x * y) % P                     # < 2^64: exact in uint64
        elif (1 << 60) < p < (1 << 61) and (1 << 61) - p < (1 << 12):
            c = (1 << 61) - p
            C, M32, M61, M29 = u(c), u(0xFFFFFFFF), u((1 << 61) - 1), u((1 << 29) - 1)
            S32, S29, S61, S3 = u(32), u(29), u(61), u(3)

            def mul(x, y):
                # the 128-bit product hi * 2^64 + lo from 32-bit halves (no overflow:
                # x0 y0 < 2^64, x0 y1 + x1 y0 < 2^62, x1 y1 < 2^58)
                x0, x1 = x & M32, x >> S32
                y0, y1 = y & M32, y >> S32
                lo = x0 * y0
                mid = x0 * y1 + x1 * y0
                s = lo + ((mid & M32) << S32)          # wraps modulo 2^64
                hi = x1 * y1 + (mid >> S32) + (s < lo).astype(u)
                # = A 2^61 + B with A = 8 hi + (s >> 61) < 2^61 + 8, and 2^61 = c mod p
                B = s & M61
                A = (hi << S3) | (s >> S61)
                if c == 1:
                    t = A + B                          # < 2^62 + 8
                else:
                    A1c = (A >> S32) * C               # < 2^41
                    t = ((A1c >> S29) * C + ((A1c & M29) << S32)
                         + (A & M32) * C + B)          # A c + B, mod p, < 2^63
                t = (t >> S61) * C + (t & M61)         # < 2^61 + 2^14 < 2p
                return np.where(t >= P, t - P, t)
        else:
            mul = None
        if mul is not None:
            def add(x, y):
                t = x + y                              # < 2p < 2^63
                return np.where(t >= P, t - P, t)

            def sub(x, y):
                return np.where(x >= y, x - y, x + (P - y))
            # a self-test against Python's integers, at the edges and at random residues
            rng = random.Random(p)
            xs = [0, 1, 2, p - 1, p - 2, (p - 1) // 2] + [rng.randrange(p) for _ in range(250)]
            ys = [p - 1, p - 1, 0, p - 1, 1, 2] + [rng.randrange(p) for _ in range(250)]
            X, Y = np.array(xs, dtype=u), np.array(ys, dtype=u)
            ok = (mul(X, Y).tolist() == [x * y % p for x, y in zip(xs, ys)]
                  and add(X, Y).tolist() == [(x + y) % p for x, y in zip(xs, ys)]
                  and sub(X, Y).tolist() == [(x - y) % p for x, y in zip(xs, ys)])
            ops = (np, mul, add, sub) if ok else None
    _NP_OPS[p] = ops
    return ops


def _identity_rows_np(spec, labels, p):
    """[_identity_row(N, ...) for (ri, N) in labels], or None when numpy cannot do p."""
    ops = _np_ops(p)
    if ops is None:
        return None
    np, mul, add, sub = ops
    u = np.uint64
    groups, n, lcols, regs = spec["groups"], spec["n"], spec["lcols"], spec["regions"]
    out = [None] * len(labels)
    by_region = {}
    for i, (ri, _) in enumerate(labels):
        by_region.setdefault(ri, []).append(i)
    Lm = None
    for ri, idx in by_region.items():
        Ap, facs = regs[ri]
        if not Ap:
            continue                                   # every row of this region is zero
        if len(idx) < _NP_MIN_ROWS:                    # a few rows: numpy's overhead would
            for i in idx:                              # cost more than it saves
                out[i] = _identity_row(labels[i][1], groups, n, p, lcols, regs[ri])
            continue
        pts = [labels[i][1] for i in idx]
        R = len(pts)
        Np = np.array([[x % p for x in N] for N in pts], dtype=u).reshape(R, -1)
        if not _NP_BY_REGION:
            rows = _rows_by_term(np, mul, add, sub, groups, n, lcols, Ap, facs, pts, Np, p)
        else:
            if Lm is None:                             # l_jk mod p, by coordinate k
                Lm = np.array([[l[k] % p for l in lcols] for k in range(Np.shape[1])],
                              dtype=u).reshape(Np.shape[1], len(lcols))
            D = None                                   # l_j . N = sum_k l_jk N_k mod p
            for k in range(Np.shape[1]):
                t = mul(Np[:, k, None], Lm[k][None, :])
                D = t if D is None else add(D, t)
            tab = _np_tables(spec)
            rows = _rows_by_region(np, mul, add, sub, n, D, Np, tab, _np_region_plan(spec, tab, ri), p)
        nz = rows.any(axis=1).tolist()
        lists = rows.tolist()
        for k, i in enumerate(idx):
            if nz[k]:
                out[i] = lists[k]
    return out


def _np_tables(spec):
    """Per system (its region list, by identity; the last four kept): the terms' exponents a
    (n_terms x h), the theta-monomials b that occur in the columns and every b needed to
    build them, each from b - e_k, and the column of (term, b) (-1 where the gauge took it);
    then, filled in by _np_region_plan, what each region needs."""
    regs = spec["regions"]
    ent = _NP_PLANS.get(id(regs))
    if ent is not None and ent[0] is regs:
        return ent[1]
    while len(_NP_PLANS) >= 4:
        _NP_PLANS.pop(next(iter(_NP_PLANS)))
    np = _np()
    groups = spec["groups"]
    h = len(groups[0][0]) if groups else 0
    A = np.array([a for a, _ in groups], dtype=np.int64).reshape(len(groups), h)
    need = set()
    for _, entries in groups:
        for _, b in entries:
            while any(b) and b not in need:
                need.add(b)
                k = next(i for i, x in enumerate(b) if x)
                b = b[:k] + (b[k] - 1,) + b[k + 1:]
    bs = [(0,) * h] + sorted(need, key=lambda b: (sum(b), b))
    at = {b: i for i, b in enumerate(bs)}
    build = []
    for b in bs[1:]:
        k = next(i for i, x in enumerate(b) if x)
        build.append((at[b], at[b[:k] + (b[k] - 1,) + b[k + 1:]], k))
    col = np.full((len(groups), len(bs)), -1, dtype=np.intp)
    for g, (_, entries) in enumerate(groups):
        for c, b in entries:
            col[g, at[b]] = c
    tab = {"A": A, "nb": len(bs), "build": build, "col": col, "regions": {}}
    _NP_PLANS[id(regs)] = (regs, tab)
    return tab


def _np_region_plan(spec, tab, ri):
    """What the rows of region ri need, for any p and any points: its terms (indices into
    the groups) and their factors.  In a region every term's factors are the first few of one
    sequence per linear form -- -l_e.N - tmax_e + i, i = 1, 2, ... and l_j.N - smin_j - i,
    i = 0, 1, ... -- so a term is its counts, cnt[s][term] for the sequences s, each given by
    (its form: e, or L + j; its first constant; its step, +1 or -1)."""
    plan = tab["regions"].get(ri)
    if plan is not None:
        return plan
    np = _np()
    L = len(spec["lcols"])
    Ap, facs = spec["regions"][ri]
    seq, counts = {}, []
    for gi in Ap:
        nf, df = facs[gi]
        cnt = {}
        for e, te, c in nf:
            if c > 0:
                cnt[seq.setdefault((e, 1 - te, 1), len(seq))] = c
        for j, sm, c in df:
            if c > 0:
                cnt[seq.setdefault((L + j, -sm, -1), len(seq))] = c
        counts.append(cnt)
    cnts = np.zeros((len(seq), len(Ap)), dtype=np.intp)
    for t, cnt in enumerate(counts):
        for si, c in cnt.items():
            cnts[si, t] = c
    keys = sorted(seq, key=seq.get)
    plan = tab["regions"][ri] = (np.array(Ap, dtype=np.intp), keys, cnts,
                                 [int(m) for m in cnts.max(axis=1)] if len(keys) else [])
    return plan


def _rows_by_region(np, mul, add, sub, n, D, Np, tab, plan, p):
    """The R x n rows of one region at R points (r3.10d): its terms at once, in chunks of
    terms so that the arrays stay under _NP_CHUNK entries.  The factors: the prefix products
    of the region's sequences at the points, then one product per sequence on the terms x
    points array; the theta-monomials: one product per b; the values scattered by column."""
    u = np.uint64
    gids, keys, cnts, cmax = plan
    R, G, h = D.shape[0], len(gids), Np.shape[1]
    rows = np.zeros((R, n), dtype=u)
    P = None
    if keys:                                       # P[c, s] = product of the first c of s
        forms = np.concatenate([sub(np.zeros_like(D), D).T, D.T])    # -l_e.N, then l_j.N
        base = forms[[f for f, _, _ in keys]]
        c1 = np.array([c for _, c, _ in keys], dtype=np.int64)
        dc = np.array([d for _, _, d in keys], dtype=np.int64)
        P = np.empty((max(cmax) + 1, len(keys), R), dtype=u)
        P[0] = 1
        for c in range(1, P.shape[0]):
            P[c] = mul(P[c - 1], add(base, ((c1 + (c - 1) * dc) % p).astype(u)[:, None]))
    am = ((-tab["A"][gids]) % p).astype(u)                       # -a mod p, terms x h
    col, build = tab["col"], tab["build"]
    step = max(1, _NP_CHUNK // (R * (tab["nb"] + h + 12)))
    for g0 in range(0, G, step):
        g1 = min(G, g0 + step)
        F = None
        for si in range(len(keys)):
            V = P[cnts[si, g0:g1], si]
            F = V if F is None else mul(F, V)
        if F is None:
            F = np.ones((g1 - g0, R), dtype=u)
        m = [add(Np[None, :, k], am[g0:g1, k, None]) for k in range(h)]    # N - a mod p
        mono = [F] + [None] * (tab["nb"] - 1)                     # F (N - a)^b
        for bi, parent, k in build:
            mono[bi] = mul(mono[parent], m[k])
        cg = col[gids[g0:g1]]
        for bi in range(tab["nb"]):
            c = cg[:, bi]
            sel = c >= 0
            if sel.any():
                rows[:, c[sel]] = mono[bi][sel].T
    return rows


def _rows_by_term(np, mul, add, sub, groups, n, lcols, Ap, facs, pts, Np, p):
    """The rows of one region one term at a time (r3.8c; _NP_BY_REGION = False)."""
    u = np.uint64
    R = len(pts)
    # the linear forms l_j . N mod p (exact integers first)
    D = np.array([[sum(x * y for x, y in zip(l, N)) % p for l in lcols] for N in pts],
                 dtype=u).reshape(R, len(lcols))
    mD = sub(np.zeros_like(D), D)                      # -l_j . N mod p
    rows = np.zeros((R, n), dtype=u)
    for gi in Ap:
        a, entries = groups[gi]
        nf, df = facs[gi]
        F = None
        for e, te, cnt in nf:                          # prod_{i=1..cnt} (-l_e.N - te + i)
            for i in range(1, cnt + 1):
                f = add(mD[:, e], u((i - te) % p))
                F = f if F is None else mul(F, f)
        for j, sm, cnt in df:                          # prod_{i<cnt} (l_j.N - sm - i)
            for i in range(cnt):
                f = add(D[:, j], u((-sm - i) % p))
                F = f if F is None else mul(F, f)
        if F is None:
            F = np.ones(R, dtype=u)
        m = [add(Np[:, k], u((-ak) % p)) for k, ak in enumerate(a)]   # N - a mod p
        mono = {(0,) * len(a): F}                      # F (N - a)^b, b by increasing degree
        for col, b in sorted(entries, key=lambda e: (sum(e[1]), e[1])):
            v = mono.get(b)
            if v is None:
                v = _np_mono(mono, b, m, mul)
            rows[:, col] = v
    return rows


def _np_mono(mono, b, m, mul):
    """F (N - a)^b from the cache `mono` of smaller monomials (filled in on the way)."""
    v = mono.get(b)
    if v is not None:
        return v
    k = next(i for i, x in enumerate(b) if x)
    parent = b[:k] + (b[k] - 1,) + b[k + 1:]
    v = mono[b] = mul(_np_mono(mono, parent, m, mul), m[k])
    return v


_UNIT = "u"      # the region of a unit row (incremental elimination, r3.10): label (_UNIT, c)
                 # is the condition x_c = 0 of a column c that the gauge has taken since


def _eval_rows(spec, labels, p, cfun=None):
    if spec.get("units") and labels:
        unit = [lab[0] == _UNIT for lab in labels]
        if any(unit):
            n = spec["n"]
            rest = iter(_eval_rows(dict(spec, units=False),
                                   [lab for lab, u in zip(labels, unit) if not u], p, cfun))
            out = []
            for lab, u in zip(labels, unit):
                if u:
                    row = [0] * n
                    row[lab[1]] = 1
                    out.append(row)
                else:
                    out.append(next(rest))
            return out
    groups, n = spec["groups"], spec["n"]
    if spec["kind"] == "series":
        cfun = cfun or _closed_cmod(spec["lcols"], spec["neg"], p)
        return [_series_row(N, groups, n, p, cfun) for N in labels]
    lcols, regs = spec["lcols"], spec["regions"]
    if spec.get("numpy_rows") and labels:
        rows = _identity_rows_np(spec, labels, p)
        if rows is not None:
            return rows
    return [_identity_row(N, groups, n, p, lcols, regs[ri]) for ri, N in labels]


def _pool_job(args):
    spec, labels, p = args
    return _eval_rows(spec, labels, p)


_POOLS = {}


def _pool(workers):
    ex = _POOLS.get(workers)
    if ex is None:
        from concurrent.futures import ProcessPoolExecutor
        ex = _POOLS[workers] = ProcessPoolExecutor(max_workers=workers)
    return ex


def shutdown_pools():
    """Shut the worker pools down (also done automatically when the interpreter exits)."""
    for ex in list(_POOLS.values()):
        ex.shutdown(wait=False, cancel_futures=True)
    _POOLS.clear()


atexit.register(shutdown_pools)


# --------------------------------------------------------------------------------------
# linear algebra mod p
# --------------------------------------------------------------------------------------

def _entries(M, r, c):
    """The first r rows of an nmod_mat with c columns, as lists of Python ints."""
    try:
        flat = M.entries()
        return [[int(flat[i * c + j]) for j in range(c)] for i in range(r)]
    except Exception:  # noqa: BLE001 -- no entries() in this python-flint build
        return [[int(M[i, j]) for j in range(c)] for i in range(r)]


_NMOD_BACK = None       # whether nmod_mat(m, n, entries, p) takes another's entries() as they are


def _nmod_back() -> bool:
    """Whether the nmod_mat constructor takes back the entries() of an nmod_mat (nmod
    objects) -- python-flint's does, through any_as_nmod -- checked once on a small matrix."""
    global _NMOD_BACK
    if _NMOD_BACK is None:
        try:
            q = 1000003
            M = nmod_mat(1, 3, [5, q - 1, 0], q)
            N = nmod_mat(1, 3, M.entries(), q)
            _NMOD_BACK = [int(N[0, j]) for j in range(3)] == [5, q - 1, 0]
        except Exception:                   # noqa: BLE001 -- then the Python-int round trip
            _NMOD_BACK = False
    return _NMOD_BACK


def _hstack(E, X, k, d, delta, p):
    """[E | X] for nmod_mats E (k x d) and X (k x delta).  python-flint has no hstack, so this
    goes through the entries: passed back as they come when the constructor takes them (r3.10b;
    no int() and no list of lists per entry), else as Python ints."""
    if _nmod_back():
        a, b = E.entries(), X.entries()
        flat = []
        for i in range(k):
            flat += a[i * d:(i + 1) * d]
            flat += b[i * delta:(i + 1) * delta]
        return nmod_mat(k, d + delta, flat, p)
    a, b = _entries(E, k, d), _entries(X, k, delta)
    return nmod_mat(k, d + delta, [x for ra, rb in zip(a, b) for x in ra + rb], p)


def _pivots(E):
    out, j = [], 0
    for row in E:
        while not row[j]:
            j += 1
        out.append(j)
        j += 1
    return out


def _rref_mod(rows, ncols, p):
    """(reduced rows, pivot columns, rank) of a list of rows mod p."""
    if not rows:
        return [], [], 0
    res = nmod_mat(len(rows), ncols, [x for r in rows for x in r], p).rref()
    R, rank = res[0], res[-1]
    E = _entries(R, rank, ncols)
    return E, _pivots(E), rank


def _pivot_cols(R, r, m):
    """Pivot columns of the first r rows of a reduced echelon nmod_mat, reading the entries
    only up to each pivot instead of converting the whole matrix."""
    out, j = [], 0
    for i in range(r):
        while not int(R[i, j]):
            j += 1
        out.append(j)
        j += 1
    return out


def _kernel_basis(S, d, p):
    """(basis of {y : S y = 0 mod p}, rank of S); reads only the free columns of the rref."""
    if not S:
        return [[int(i == j) for j in range(d)] for i in range(d)], 0
    res = nmod_mat(len(S), d, [x for r in S for x in r], p).rref()
    R, r = res[0], res[-1]
    piv = _pivot_cols(R, r, d)
    pset, out = set(piv), []
    for f in range(d):
        if f not in pset:
            v = [0] * d
            v[f] = 1
            for i, pc in enumerate(piv):
                x = int(R[i, f])
                if x:
                    v[pc] = (-x) % p
            out.append(v)
    return out, r


def _getter(P):
    if len(P) == 1:
        j = P[0]
        return lambda r: (r[j],)
    return itemgetter(*P)


class _Tracker:
    """A maximal set of rows independent mod p, in the order they came (at most d of them):
    their labels, and the reduced echelon form of their span -- not the rows themselves.

    The echelon form is kept in blocks (E_k, P_k), one per batch that raised the rank: E_k
    is the identity on its pivot columns P_k and zero on the pivots of every other block.
    A batch B of new rows is handled in steps of `step` rows:
      * a sketch (B - sum_k B[:,P_k] E_k) R with a random d x 4 matrix R, from the stored
        products E_k R, drops the rows already in the span (a nonzero residue has a zero
        sketch with probability p^-4) -- they cost O(d + rank), not O(rank x d);
      * the other rows are reduced, B' = B - sum_k B[:,P_k] E_k (matrix products; B' is zero
        on every old pivot), B' is put in echelon form F with pivots P', and the first
        independent rows of B' are read off its columns P';
      * the old blocks are cleared at P' (E_k -= E_k[:,P'] F) and F becomes a block.
    So a batch costs O(new rows x rank x d) instead of an elimination of everything kept so
    far, and the kernel is read off the blocks.  add() returns which of the new rows were
    kept; memory is the echelon form, rank x d words."""

    SKETCH = 4

    def __init__(self, d, p, step=512, seed=0):
        self.d, self.p, self.step = d, p, max(1, int(step))
        self.lab, self.blocks, self.r, self.seen = [], [], 0, 0
        rng = random.Random(1000003 * seed + p)
        s = self.SKETCH
        self.R = nmod_mat(d, s, [rng.randrange(p) for _ in range(d * s)], p) if d else None

    @property
    def rank(self):
        return self.r

    def add(self, rows, labels):
        self.seen += len(rows)
        kept = [False] * len(rows)
        for s in range(0, len(rows), self.step):
            if self.r >= self.d:
                break
            for i in self._add(rows[s:s + self.step]):
                kept[s + i] = True
                self.lab.append(labels[s + i])
        return kept

    def _blocks_at(self, part):
        """(B, [B[:, P_k] for each block]) for the rows `part`."""
        d, p, m = self.d, self.p, len(part)
        B = nmod_mat(m, d, [x for r in part for x in r], p)
        return B, [nmod_mat(m, len(P), [x for r in part for x in ig(r)], p)
                   for _, P, ig, _ in self.blocks]

    def _add(self, part):
        d, p, m = self.d, self.p, len(part)
        idx = list(range(m))
        B, BPs = self._blocks_at(part)
        if self.blocks:
            Z = B * self.R                          # sketch of the residues: drop the rows
            for BP, (_, _, _, ER) in zip(BPs, self.blocks):     # already in the span
                Z = Z - BP * ER
            zs = _entries(Z, m, self.SKETCH)
            idx = [i for i in idx if any(zs[i])]
            if not idx:
                return []
            if len(idx) < m:
                part = [part[i] for i in idx]
                m = len(part)
                B, BPs = self._blocks_at(part)
            for BP, (E, _, _, _) in zip(BPs, self.blocks):
                B = B - BP * E                      # the residues: zero on every old pivot
        res = B.rref()
        F, rF = res[0], res[-1]
        if not rF:
            return []
        Pn = _pivot_cols(F, rF, d)
        if rF == m:
            J = list(range(m))
        else:                                       # which residues are independent
            CT = nmod_mat(rF, m, [int(B[i, j]) for j in Pn for i in range(m)], p).rref()
            J = _pivot_cols(CT[0], CT[-1], m)
            F = nmod_mat(rF, d, [int(F[i, j]) for i in range(rF) for j in range(d)], p)
        FR = F * self.R
        blocks, Gs = [], []
        for E, P, ig, ER in self.blocks:            # clear the old blocks at the new pivots
            k = E.nrows()
            g = [int(E[i, j]) for i in range(k) for j in Pn]
            G = None
            if any(g):
                G = nmod_mat(k, rF, g, p)
                E, ER = E - G * F, ER - G * FR
            Gs.append(G)
            blocks.append((E, P, ig, ER))
        self._record(part, J, B, BPs, Pn, Gs)
        blocks.append((F, Pn, _getter(Pn), FR))
        self.blocks = blocks
        self.r += rF
        return [idx[j] for j in J]

    def _record(self, part, J, B, BPs, Pn, Gs):
        """How the new block was formed (_ReplayTracker keeps it; here nothing)."""

    def kernel(self):
        """Basis of {y : row . y = 0 for every kept row} mod p, one vector per free column."""
        d, p = self.d, self.p
        piv = set()
        for _, P, _, _ in self.blocks:
            piv.update(P)
        free = [f for f in range(d) if f not in piv]
        out = []
        for f in free:
            v = [0] * d
            v[f] = 1
            out.append(v)
        for E, P, _, _ in self.blocks:
            for i, c in enumerate(P):
                for v, f in zip(out, free):
                    x = int(E[i, f])
                    if x:
                        v[c] = p - x
        return out


class _ReplayTracker(_Tracker):
    """A _Tracker whose columns can grow (incremental elimination across rungs, r3.10).

    Each block of the echelon form came from one batch: the kept rows J of the batch, minus
    B[J, P_k] E_k for the blocks before it (their residues), times C^-1 with C the residues
    on the new pivots, and later cleared by the blocks after it (E_k -= G F).  The block
    records those multipliers -- B[J, P_k] for every earlier block (the kept rows' own
    entries at its pivots), C^-1, and the G of every later clearing -- all fixed matrices.
    extend() then computes every block's entries on new columns by replaying the same
    operations on those columns alone: about r^2 delta instead of a new elimination's
    r^2 n, given the kept rows' entries on the new columns.  Memory: the multipliers,
    about r^2 words beside the echelon form's r n (words()).

    The kept rows themselves are not stored; each keeps two witnesses (a column and its
    entry), against which _continue checks the factor Lambda it computes when the row is
    re-normalised for a larger box (an identity row of the larger box is the old row times
    one factor: the multimodular note, incremental elimination)."""

    def __init__(self, d, p, step=512, seed=0):
        super().__init__(d, p, step, seed)
        self.hist = []          # per block: [rF, C (C^-1 once inverted), [B[J, P_k] per earlier
                                # block], [G per later block], inverted]
        self.wit = []           # per kept row: [(column, entry), ...] (up to two)
        self.seed = seed
        self.hist_words = 0     # the words of the multipliers (memory beside r x d)

    def words(self, d=None) -> int:
        """The nmod_mat words kept: the echelon form (r x d) and the multipliers."""
        return self.r * (self.d if d is None else d) + self.hist_words

    def add(self, rows, labels):
        kept = super().add(rows, labels)
        for r, k in zip(rows, kept):
            if k:
                w = []
                for j, x in enumerate(r):
                    if x:
                        w.append((j, x))
                        if len(w) == 2:
                            break
                self.wit.append(w)
        return kept

    def _record(self, part, J, B, BPs, Pn, Gs):
        p, rF = self.p, len(J)
        # C itself, inverted at the first extension (r3.10b): a null space that is never
        # continued -- the last one of its order, or one before too large a step -- skips
        # the r_F^3 of every inversion
        C = nmod_mat(rF, rF, [int(B[j, c]) for j in J for c in Pn], p)
        if rF == len(part):                         # every row kept: B[J, P_k] is B[:, P_k]
            BPJ = list(BPs)
        else:
            BPJ = [nmod_mat(rF, len(P), [x for j in J for x in ig(part[j])], p)
                   for _, P, ig, _ in self.blocks]
        words = rF * rF + rF * sum(len(P) for _, P, _, _ in self.blocks)
        for h, G in zip(self.hist, Gs):             # the earlier blocks' later clearings
            h[3].append(G)
            if G is not None:
                words += G.nrows() * rF
        self.hist_words += words
        self.hist.append([rF, C, BPJ, [], False])

    def extend(self, new_rows, delta):
        """Append delta columns; new_rows[i] holds the i-th kept row's entries on them (kept
        order, in the normalisation the row had when it was kept)."""
        if len(new_rows) != self.r or any(len(r) != delta for r in new_rows):
            raise ValueError(f"extend: {len(new_rows)} rows given for {self.r} kept, "
                             f"each must have {delta} entries")
        if not delta:
            return
        p, d = self.p, self.d
        En, pos = [], 0
        for h in self.hist:                         # replay, in the order of the batches
            rF, BPJ = h[0], h[2]
            if not h[4]:                            # C -> C^-1, once
                h[1], h[4] = h[1].inv(), True
            R = nmod_mat(rF, delta, [x for i in range(pos, pos + rF) for x in new_rows[i]], p)
            pos += rF
            for k, BP in enumerate(BPJ):
                R = R - BP * En[k]
            F = h[1] * R
            j = len(En)
            for k in range(j):                      # this block cleared the earlier ones
                G = self.hist[k][3][j - k - 1]
                if G is not None:
                    En[k] = En[k] - G * F
            En.append(F)
        rng = random.Random(1000003 * self.seed + p + 7919 * d)
        s = self.SKETCH
        Rn = nmod_mat(delta, s, [rng.randrange(p) for _ in range(delta * s)], p)
        self.R = nmod_mat(d + delta, s, [x for r in _entries(self.R, d, s) + _entries(Rn, delta, s)
                                         for x in r], p)
        blocks = self.blocks
        for i, X in enumerate(En):                  # [E | X], one block at a time
            E, P, ig, ER = blocks[i]
            blocks[i] = (_hstack(E, X, E.nrows(), d, delta, p), P, ig, ER + X * Rn)
            del E
        self.d = d + delta


# --------------------------------------------------------------------------------------
# rational reconstruction
# --------------------------------------------------------------------------------------

# r3.11.41: the CRT and rational reconstruction live in toricpf.linalg (they had a copy in ideal)
_crt_rows = _la.crt_dense_rows
_ratrec = _la.rational_reconstruction
_crt_sparse = _la.crt_sparse_rows


def _reconstruct_rows(good):
    """Rows of Fractions agreeing with every residue matrix in `good`, or None."""
    X, M = _crt_rows(good)
    B = isqrt(M // 2)
    out = []
    for row in X:
        D, fr = 1, []
        for u in row:
            if not u:
                fr.append(Fraction(0))
                continue
            w = u * D % M
            if w <= B:
                fr.append(Fraction(w, D))
            elif M - w <= B:
                fr.append(Fraction(w - M, D))
            else:
                q = _ratrec(w, M, B)
                if q is None:
                    return None
                fr.append(Fraction(q[0], q[1] * D))
                D *= q[1]
                if D > B:
                    return None
        out.append(fr)
    return out


def _agrees(X, R, q):
    for xr, rr in zip(X, R):
        for x, v in zip(xr, rr):
            if x.denominator % q == 0 or x.numerator * pow(x.denominator, q - 2, q) % q != v:
                return False
    return True


def _sparse_rows(E):
    """Dense rows -> [{column: value}] of their nonzero entries."""
    return [{j: v for j, v in enumerate(r) if v} for r in E]


def _reconstruct_sparse(good):
    """_reconstruct_rows on sparse rows: [{j: Fraction}] agreeing with every residue row of
    `good`, or None.  The columns are read in increasing order, as the dense version reads
    them, so the common denominators and hence the results are the same."""
    X, M = _crt_sparse(good)
    B = isqrt(M // 2)
    out = []
    for row in X:
        D, fr = 1, {}
        for j in sorted(row):
            w = row[j] * D % M
            if w <= B:
                fr[j] = Fraction(w, D)
            elif M - w <= B:
                fr[j] = Fraction(w - M, D)
            else:
                q = _ratrec(w, M, B)
                if q is None:
                    return None
                fr[j] = Fraction(q[0], q[1] * D)
                D *= q[1]
                if D > B:
                    return None
        out.append(fr)
    return out


def _agrees_sparse(X, R, q):
    for xr, rr in zip(X, R):
        for j in set(xr) | set(rr):
            x, v = xr.get(j, 0), rr.get(j, 0)
            if not x:
                if v:
                    return False
                continue
            if x.denominator % q == 0 or x.numerator * pow(x.denominator, q - 2, q) % q != v:
                return False
    return True


def _canonical_from_kernel(Y, perm, p, K0rows=None):
    """(pivots, rows) of the reduced echelon form, columns in the order perm, of the span of
    the kernel vectors Y mod p, mapped through K0 when given; None if K0 loses rank mod p."""
    n = len(perm)
    if K0rows is not None and Y:
        Y = [[sum(k * y for k, y in zip(K0rows[i], v)) % p for i in range(n)] for v in Y]
    if not Y:
        return (), []
    E, piv, r = _rref_mod([[v[k] for k in perm] for v in Y], n, p)
    if r < len(Y):
        return None
    return tuple(piv), E


def _canonical_from_rows(S, d, perm, p, K0rows=None):
    """The same for the kernel of the rows S (d unknowns) mod p; None if S is dependent."""
    Y, r = _kernel_basis(S, d, p)
    if r != len(S):
        return None
    return _canonical_from_kernel(Y, perm, p, K0rows)


def _canonical_job(args):
    """The canonical form at one prime, in a worker process (closed-form or identity rows)."""
    spec, labels, p, K0, perm, d = args
    raw = _eval_rows(spec, labels, p)
    if any(r is None for r in raw):
        return None
    rows = raw
    if K0 is not None:
        rows = [[sum(x * K0[i][j] for i, x in enumerate(r) if x) % p for j in range(d)]
                for r in raw]
        if any(not any(r) for r in rows):
            return None
    return _canonical_from_rows(rows, d, perm, p, K0)


def _stats(sysm, tr, **extra):
    """rows made / kept, the primes up to the confirming one ('primes', 'primes used'; bad
    ones included), how many were evaluated (with recon_batch > 1 some are not needed), and
    the seconds per phase."""
    used = sysm.primes_list or [tr.p]
    out = {"rows made": tr.seen, "rows kept": tr.rank, **extra, "primes": len(used),
           "primes used": used, "primes evaluated": max(sysm.evaluated, len(used)),
           "prime bits": sysm.cfg.prime_bits}
    if getattr(sysm, "confirmed_by_product", False):
        out["confirmed by product"] = True
    out.update({f"t {k}": round(v, 3) for k, v in sysm.t.items()})
    return out


# --------------------------------------------------------------------------------------
# the system of one null space
# --------------------------------------------------------------------------------------

class _System:
    """The columns of one search (or the kernel K0 of a stored search), how to make its
    rows mod p, and how to turn a tracker into an exact kernel."""

    def __init__(self, I, cols, kind, K0=None, out=None):
        self.I, self.cols, self.kind, self.cfg = I, list(cols), kind, I.mm
        self.n = len(self.cols)
        # incremental elimination (r3.10): the system's columns are the tracker's, a superset
        # of the search's `out` (the gauged ones have unit rows); kernels come back on `out`
        self.out, self.n_out = None, self.n
        if out is not None:
            at = {m: i for i, m in enumerate(out)}
            self.out, self.n_out = [at.get(m) for m in self.cols], len(out)
        self.groups = I._group(self.cols)
        key = I.term_order.key
        self.perm = sorted(range(self.n), key=lambda i: key(self.cols[i]), reverse=True)
        Q, h = I.charges, I.h
        self.closed = Q is not None and isinstance(I.period, _pf.GLSMPeriod)
        neg = frozenset(I.negative)
        lcols = [tuple(Q[a][j] for a in range(h)) for j in range(len(Q[0]))] if Q else None
        self.spec = {"kind": kind, "groups": self.groups, "n": self.n, "lcols": lcols, "neg": neg,
                     "numpy_rows": self.cfg.numpy_rows}
        self.t = {"regions": 0.0, "support": 0.0, "rows": 0.0, "eliminate": 0.0,
                  "reconstruct": 0.0}
        self.primes_list, self.evaluated = [], 0
        if kind == "identity":
            t0 = time.perf_counter()
            A = sorted({a for a, _ in self.groups})
            cache = I.__dict__.setdefault("_mm_regions", {})
            geo = cache.get(tuple(A))
            if geo is None:
                geo = cache[tuple(A)] = _region_geometry(Q, neg, A)
            gi = {a: g for g, (a, _) in enumerate(self.groups)}
            self.spec["regions"] = [([gi[a] for a in Ap], {gi[a]: f[a] for a in Ap})
                                    for Ap, f in geo[0]]
            self.sources = geo[1]
            self.geo = geo
            if self.out is not None:
                self.spec["units"] = True
            self.t["regions"] = time.perf_counter() - t0
        self.K0 = K0
        self.d = self.n if K0 is None else K0.ncols()
        self._cf, self._K0p = {}, {}
        self.primes_used = 0
        self.confirmed_by_product = False

    # ---------------------------------------------------------------- rows
    def layer_labels(self, M):
        """The N with |N| = M that can carry a nonzero series row (as PFIdeal._layer)."""
        t0 = time.perf_counter()
        pv = self.I._pv
        pv.ensure(M)
        cand = set()
        for a, _ in self.groups:
            dd = M - sum(a)
            if dd >= 0:
                for m in pv.support_layer(dd):
                    cand.add(tuple(x + y for x, y in zip(m, a)))
        self.t["support"] += time.perf_counter() - t0
        return sorted(cand)

    def _cfun(self, p):
        f = self._cf.get(p)
        if f is None:
            if self.closed:
                f = _closed_cmod(self.spec["lcols"], self.spec["neg"], p)
            else:                               # any other period object: exact, reduced
                pv, cache = self.I._pv, {}

                def f(m):
                    v = cache.get(m)
                    if v is None:
                        num, den = int(pv(m)), int(pv.den(m))
                        if den % p == 0:
                            raise ArithmeticError(f"p = {p} divides a denominator of c{m}")
                        v = cache[m] = num * pow(den, p - 2, p) % p
                    return v
            self._cf[p] = f
        return f

    def rows(self, labels, p):
        """(rows, labels) mod p with zero rows dropped; projected on K0 when given."""
        if not labels:
            return [], []
        t0 = time.perf_counter()
        cfg, nw = self.cfg, self.cfg.nworkers
        if (nw and len(labels) >= cfg.chunk and len(labels) * self.n >= _ROWS_PAR_ENTRIES
                and (self.closed or self.kind == "identity")):
            size = -(-len(labels) // (2 * nw))
            parts = [labels[i:i + size] for i in range(0, len(labels), size)]
            res = _pool(nw).map(_pool_job, [(self.spec, part, p) for part in parts])
            raw = [r for part in res for r in part]
        else:
            raw = _eval_rows(self.spec, labels, p,
                             self._cfun(p) if self.kind == "series" else None)
        rows = [r for r in raw if r is not None]
        labs = [lab for lab, r in zip(labels, raw) if r is not None]
        if self.K0 is not None and rows:
            B = nmod_mat(len(rows), self.n, [x for r in rows for x in r], p) * self._K0mod(p)
            rows = _entries(B, len(rows), self.d)
            keep = [i for i, r in enumerate(rows) if any(r)]
            rows, labs = [rows[i] for i in keep], [labs[i] for i in keep]
        self.t["rows"] += time.perf_counter() - t0
        return rows, labs

    def track(self, tr, rows, labs):
        """tr.add, timed as elimination."""
        t0 = time.perf_counter()
        kept = tr.add(rows, labs)
        self.t["eliminate"] += time.perf_counter() - t0
        return kept

    def feed(self, tr, labels):
        """rows(labels) made and tracked a chunk at a time, so that about _CHUNK_ENTRIES
        row entries exist at once however many labels there are (a round over thousands
        of cosets, a deep layer of a thin support); stops making rows once the tracker has
        full rank.  Returns (labels of the nonzero rows tracked, kept flags), in order: the
        tracker sees the same rows in the same order as with one rows() and one track()."""
        size = max(64, min(len(labels), _CHUNK_ENTRIES // max(1, self.n)))
        labs, kept = [], []
        for i in range(0, len(labels), size):
            if tr.rank >= tr.d:
                break
            rows, lb = self.rows(labels[i:i + size], tr.p)
            if rows:
                kept.extend(self.track(tr, rows, lb))
                labs.extend(lb)
        return labs, kept

    def _K0mod(self, p):
        K = self._K0p.get(p)
        if K is None:
            K0 = self.K0
            K = self._K0p[p] = nmod_mat(K0.nrows(), K0.ncols(),
                                        [int(K0[i, j]) % p for i in range(K0.nrows())
                                         for j in range(K0.ncols())], p)
        return K

    # ---------------------------------------------------------------- kernel
    def canonical_at(self, labels, p):
        """(pivots, rows): reduced echelon form, columns biggest monomial first, of the
        kernel (in the columns of the search) of the rows `labels` mod p; None when those
        rows are dependent mod p (a bad prime)."""
        S, labs = self.rows(labels, p)
        if len(S) != len(labels):
            return None
        K0rows = _entries(self._K0mod(p), self.n, self.d) if self.K0 is not None else None
        return _canonical_from_rows(S, self.d, self.perm, p, K0rows)

    def canonical_many(self, labels, qs):
        """canonical_at for several primes; in parallel when the pool can make the rows."""
        nw = self.cfg.nworkers
        if (len(qs) > 1 and nw and len(labels) * self.n >= _ROWS_PAR_ENTRIES
                and (self.closed or self.kind == "identity")):
            K0 = None
            if self.K0 is not None:
                K0 = [[int(self.K0[i, j]) for j in range(self.d)] for i in range(self.n)]
            jobs = [(self.spec, labels, q, K0, self.perm, self.d) for q in qs]
            return list(_pool(nw).map(_canonical_job, jobs))
        return [self.canonical_at(labels, q) for q in qs]

    def reconstruct(self, tr, nf=False):
        """The exact kernel of the rows the tracker kept: n x dim fmpz_mat whose columns
        are the primitive integer rows of its reduced echelon form.  The first prime's
        canonical form comes from the tracker's echelon form; further primes are drawn
        recon_batch at a time while no reconstruction exists (evaluated in parallel with
        workers > 1), one at a time once one does, and each either confirms the current
        reconstruction, which it did not help to build, or joins it.

        nf (novelty-first, r3.8b): when the first two primes, cfg.prime(0) and
        cfg.prime(1), agree on the pivots but the rows do not all come back from the first
        one, stop there and return an _NFKernel: the rows that do come back (confirmed by
        the second prime) are exact, the others are kept modulo p1 p2 until
        search_certified asks for them (_NFKernel.exact_rows).  A kernel that the first
        two primes settle is returned exactly, as without nf."""
        t0, rows_before = time.perf_counter(), self.t["rows"]
        cfg, n = self.cfg, self.n
        K0rows = _entries(self._K0mod(tr.p), n, self.d) if self.K0 is not None else None
        first = _canonical_from_kernel(tr.kernel(), self.perm, tr.p, K0rows)
        self.primes_list, self.evaluated = [tr.p], 1
        if first is not None and not first[0]:
            return self._done(fmpz_mat(self.n_out, 0), t0, rows_before)
        piv, good, X = None, [], None
        if first is not None:
            piv, good = first[0], [(tr.p, first[1])]
            X = _reconstruct_rows(good)
        i, batch = 1, max(1, int(cfg.recon_batch or cfg.nworkers or 1))
        batch = min(batch, _mem_parallel(n))
        while True:
            # a candidate only needs confirming: one prime, its rows in the pool and its
            # elimination with FLINT's threads; without one, `batch` primes side by side
            want, qs = (1 if X is not None else batch), []
            while len(qs) < want:
                if i >= cfg.max_primes:
                    raise RuntimeError(f"no rational reconstruction after {i} primes "
                                       f"(kernel {n - tr.rank} of {n})")
                q = cfg.prime(i)
                i += 1
                if q != tr.p:
                    qs.append(q)
            self.evaluated += len(qs)
            if X is not None and cfg.confirm == "product" and self.K0 is None:
                # r3.9: S_q X = 0 mod q confirms X as well as its canonical form would, for a
                # product instead of an elimination; anything else continues as before
                q = qs[0]
                if self._product_confirms(X, tr.lab, q):
                    self.primes_list.append(q)
                    self.confirmed_by_product = True
                    return self._done(self._integer_kernel(X), t0, rows_before)
                res = [(q, self.canonical_at(tr.lab, q))]
            else:
                res = list(zip(qs, self.canonical_many(tr.lab, qs)))
            for k, (q, can) in enumerate(res):
                self.primes_list.append(q)
                if can is None:
                    continue                  # the kept rows are dependent mod q: a bad prime
                if piv is None or can[0] < piv:
                    # the first usable prime, or an earlier pattern: the primes so far were bad
                    piv, good = can[0], [(q, can[1])]
                    X = _reconstruct_rows(good)
                    continue
                if can[0] != piv:
                    continue                  # a later pattern: q is bad
                if X is not None and _agrees(X, can[1], q):
                    return self._done(self._integer_kernel(X), t0, rows_before)
                good.append((q, can[1]))
                if nf and [p for p, _ in good] == [cfg.prime(0), cfg.prime(1)]:
                    K = _NFKernel(self, tr.lab, piv, good, res[k + 1:], i)
                    return self._done(K, t0, rows_before)
                X = _reconstruct_rows(good)

    def _product_confirms(self, X, labels, q) -> bool:
        """True iff the kept rows, evaluated mod q, annihilate the reconstruction X:
        S_q X = 0 mod q, with X (dim rows of Fractions, columns in the order perm) taken as
        an n x dim matrix mod q.

        Why this confirms X as well as comparing canonical forms mod q does.  The kept rows
        are independent mod the first prime, hence over Q, so their kernel over Q has
        dimension exactly n - (number of kept rows) = dim, whatever q; X has rank dim (it is
        a reduced echelon form).  So S X = 0 over Q means X spans that kernel exactly.  A wrong
        X has S X != 0 over Q, and passes only if q divides every entry of S X -- the kind of
        failure, and the bound on it, that the canonical comparison has (it fails only if q
        divides every difference of the two forms).  A kept row that vanishes mod q, or a
        denominator of X divisible by q, makes q unusable here: False, and the caller goes on
        with q's canonical form as before.  Cost: the rows mod q (as before) and one product,
        r x n by n x dim, instead of an elimination of the r x n rows."""
        S, _ = self.rows(labels, q)
        if len(S) != len(labels):
            return False
        n, dim = self.n, len(X)
        flat = [0] * (n * dim)
        for j, row in enumerate(X):
            for pos, x in enumerate(row):
                if x:
                    den = x.denominator % q
                    if not den:
                        return False
                    flat[self.perm[pos] * dim + j] = x.numerator * pow(den, q - 2, q) % q
        P = nmod_mat(len(S), n, [v for r in S for v in r], q) * nmod_mat(n, dim, flat, q)
        return not any(any(r) for r in _entries(P, len(S), dim))

    def _done(self, K, t0, rows_before):
        self.t["reconstruct"] += time.perf_counter() - t0
        self.t["rows"] = rows_before          # the extra primes' rows count as reconstruction
        self.primes_used = len(self.primes_list)
        return K

    def _integer_kernel(self, X):
        n, out = self.n_out, self.out
        dim, flat = len(X), [0] * (n * len(X))
        for j, row in enumerate(X):
            L = 1
            for x in row:
                L = lcm(L, x.denominator)
            ints = [int(x * L) for x in row]
            g = 0
            for v in ints:
                g = gcd(g, v)
            for k, v in zip(self.perm, ints):
                if out is not None:
                    k = out[k]
                    if k is None:                 # a gauged column: zero in every element
                        if v:
                            raise ArithmeticError("incremental: a kernel element is not zero "
                                                  "on a gauged column")
                        continue
                flat[k * dim + j] = v // g
        return fmpz_mat(n, dim, flat)


class _NFKernel:
    """The kernel of one search known modulo p1 p2 = cfg.prime(0) cfg.prime(1): what
    PFIdeal._kernel returns with mm.novelty_first inside search_certified(basis=...) when the
    first two primes do not settle it (novelty-first, r3.8b).

    Its rows are those of the reduced echelon form (columns biggest monomial first, pivot 1)
    that _System.reconstruct would return.  A row that comes back from p1 alone and agrees
    with p2 is exact already; every other row is kept as its CRT residue modulo p1 p2 -- a
    nonzero multiple, modulo p1 and modulo p2, of the exact (normalized) operator, which is all
    the gauge table (mod p1), _accept (mod p1, then mod p2) and the C(z)-counts (mod 2^61 - 1
    = p1) ever read.  exact_rows(rows) makes rows exact by replaying _System.reconstruct on
    them alone: a candidate from the good primes so far, confirmed by the next good prime
    that did not help to build it.  The primes evaluated are kept, so a later call goes on
    from them; a row's exact value is the one the full reconstruction gives -- it only needs
    as many primes as its own coefficients ask for.  The redundant rows, the ones with the
    large coefficients, are never reconstructed: search_certified certifies only the rows
    that add a C(z)-direction, and solve() drops the residue generators at the end
    (drop_residues).  Should a later prime show an earlier pivot pattern -- p1 and p2 both
    unlucky for this kernel in the same way -- exact_rows raises instead of guessing."""

    def __init__(self, sysm, lab, piv, good, rest, next_i):
        self.sysm, self.cfg, self.lab, self.piv = sysm, sysm.cfg, list(lab), tuple(piv)
        self.n, self.dim, self.next_i = sysm.n, len(piv), next_i
        self.cans = [(q, (self.piv, _sparse_rows(R))) for q, R in good]
        self.cans += [(q, None if c is None else (c[0], _sparse_rows(c[1]))) for q, c in rest]
        (p1, (_, S1)), (p2, (_, S2)) = self.cans[0], self.cans[1]
        self.M = p1 * p2
        self.exact, self.residue = {}, {}
        for i in range(self.dim):
            X = _reconstruct_sparse([(p1, [S1[i]])])
            if X is not None and _agrees_sparse(X, [S2[i]], p2):
                self.exact[i] = X[0]
            else:
                self.residue[i] = _crt_sparse([(p1, [S1[i]]), (p2, [S2[i]])])[0][0]
        self.stats = None                 # the null space's statistics (set by _kernel)
        sysm._cf.clear()                  # the c(n) mod p caches of the series rows

    def ncols(self) -> int:
        return self.dim

    def __repr__(self):
        return (f"_NFKernel({self.dim} rows of {self.n} columns: {len(self.exact)} exact, "
                f"{len(self.residue)} modulo p1 p2; {len(self.cans)} primes evaluated)")

    # ---------------------------------------------------------------- operators
    def _op(self, I, cols, row) -> "_pf.PFOperator":
        # the system's own columns: the search's `cols`, or with incremental elimination
        # (r3.10) the tracker's, where the gauged columns are zero in every row
        perm, scol = self.sysm.perm, self.sysm.cols
        return _pf.PFOperator({scol[perm[j]]: v for j, v in row.items()}, h=I.h,
                              term_order=I.term_order)

    def exact_operator(self, I, cols, i) -> "_pf.PFOperator":
        """Row i as PFIdeal._operators_from_kernel makes it from an exact kernel: the
        primitive integer row, normalized."""
        row = self.exact[i]
        L = 1
        for x in row.values():
            L = lcm(L, x.denominator)
        ints = {j: int(x * L) for j, x in row.items()}
        g = 0
        for v in ints.values():
            g = gcd(g, v)
        return self._op(I, cols, {j: v // g for j, v in ints.items()}).normalized()

    def operators(self, I, cols) -> list:
        """The operators of the kernel in the order _operators_from_kernel returns them
        (smallest leading monomial first): exact rows normalized, the others as residues
        (leading coefficient 1, coefficients in [0, p1 p2)), registered in I._nf_ops."""
        reg = I.__dict__.setdefault("_nf_ops", {})
        out = []
        for i in reversed(range(self.dim)):
            if i in self.exact:
                out.append(self.exact_operator(I, cols, i))
            else:
                g = self._op(I, cols, self.residue[i])
                reg[id(g)] = (g, self, i)
                out.append(g)
        return out

    # ---------------------------------------------------------------- exactness
    def exact_rows(self, rows) -> dict:
        """Make the rows `rows` exact; {row: {column: Fraction}}."""
        rows = list(rows)
        todo = [i for i in rows if i not in self.exact]
        if todo:
            t0 = time.perf_counter()
            with _Threads(self.cfg.threads):
                X, used = self._replay(todo)
            for i, x in zip(todo, X):
                self.exact[i] = x
                self.residue.pop(i, None)
            self._account(used, time.perf_counter() - t0, len(todo))
        return {i: self.exact[i] for i in rows}

    def exact_kernel(self):
        """The fmpz_mat _System.reconstruct returns without novelty-first (every row exact)."""
        X = self.exact_rows(range(self.dim))
        dense = []
        for i in range(self.dim):
            r = [Fraction(0)] * self.n
            for j, x in X[i].items():
                r[j] = x
            dense.append(r)
        return self.sysm._integer_kernel(dense)

    def _replay(self, rows):
        good, X, k = [], None, 0
        while True:
            if k == len(self.cans):
                self._more(1 if X is not None else self._batch())
            q, can = self.cans[k]
            k += 1
            if can is None:
                continue                  # the kept rows are dependent mod q: a bad prime
            if can[0] < self.piv:
                raise RuntimeError(
                    f"novelty-first: the prime {q} gives an earlier pivot pattern than "
                    f"{self.cans[0][0]} and {self.cans[1][0]}, which were both unlucky for this "
                    f"kernel; rerun without novelty_first")
            if can[0] != self.piv:
                continue                  # a later pattern: q is bad
            R = [can[1][i] for i in rows]
            if X is not None and _agrees_sparse(X, R, q):
                return X, k
            good.append((q, R))
            X = _reconstruct_sparse(good)

    def _batch(self) -> int:
        cfg = self.cfg
        return min(max(1, int(cfg.recon_batch or cfg.nworkers or 1)), _mem_parallel(self.n))

    def _more(self, want):
        cfg, qs = self.cfg, []
        while len(qs) < want:
            if self.next_i >= cfg.max_primes:
                raise RuntimeError(f"no rational reconstruction after {self.next_i} primes "
                                   f"(novelty-first; kernel {self.dim} of {self.n})")
            q = cfg.prime(self.next_i)
            self.next_i += 1
            if q != self.cans[0][0]:
                qs.append(q)
        res = self.sysm.canonical_many(self.lab, qs)
        self.sysm._cf.clear()
        for q, can in zip(qs, res):
            self.cans.append((q, None if can is None else (can[0], _sparse_rows(can[1]))))

    def _account(self, used, dt, nrows):
        """The null space's statistics and the ideal's totals, after rows were made exact:
        its primes are now those up to the confirming one of the largest replay."""
        st, T, dt = self.stats, self.cfg.total, round(dt, 3)
        if st is not None:
            if used > st.get("primes", 0):
                st["primes"] = used
                st["primes used"] = [q for q, _ in self.cans[:used]]
            st["primes evaluated"] = max(st.get("primes evaluated", 0), len(self.cans))
            st["t reconstruct"] = round(st.get("t reconstruct", 0.0) + dt, 3)
            st["seconds"] = round(st.get("seconds", 0.0) + dt, 3)
            st["nf rows made exact"] = st.get("nf rows made exact", 0) + nrows
        T["max primes"] = max(T.get("max primes", 0), used)
        for key in ("t reconstruct", "seconds", "nf exact seconds"):
            T[key] = round(T.get(key, 0.0) + dt, 3)
        T["nf rows made exact"] = T.get("nf rows made exact", 0) + nrows


# --------------------------------------------------------------------------------------
# the regions of the certificate, as row sources
# --------------------------------------------------------------------------------------

class _RandomSource:
    """Random integer points of one coset N_free = base + sum_s t_s W_s (or of the whole
    free space), the fixed coordinates set."""
    finite = False

    def __init__(self, ri, h, fixed, free, base=None, W=None):
        self.ri, self.h, self.fixed, self.free, self.base, self.W = ri, h, fixed, free, base, W

    def sample(self, b, rng):
        out = []
        for _ in range(b):
            N = [0] * self.h
            for i, v in self.fixed.items():
                N[i] = v
            if self.W is None:
                for i in self.free:
                    N[i] = rng.getrandbits(62)
            else:
                t = [rng.getrandbits(62) for _ in self.W]
                for k, i in enumerate(self.free):
                    N[i] = self.base[k] + sum(ts * w[k] for ts, w in zip(t, self.W))
            out.append((self.ri, tuple(N)))
        return out


class _PointSource:
    """The lattice points of a 0-dimensional region (all of them, once)."""
    finite = True

    def __init__(self, ri, pts):
        self.ri, self.pts = ri, pts

    def sample(self, b, rng):
        return [(self.ri, N) for N in self.pts]


def _region_geometry(Q, neg, A):
    """The regions of certify_annihilation for the z-exponents A of a box: [(A', factor
    data)], the row sources (cosets / point sets) exactly as _check_region cuts them, and
    each region's key (B, c): the coordinates B fixed at the values c (r3.10, for the
    incremental elimination's relabelling).  The cosets come from _coset_geometry, shared
    with (and cached for) the certificates."""
    h, ncol = len(Q), len(Q[0])
    lcols = [tuple(Q[a][j] for a in range(h)) for j in range(ncol)]
    pos = [j for j in range(ncol) if j not in neg]
    amax = tuple(max(a[i] for a in A) for i in range(h))

    def dot(l, v):
        return sum(x * y for x, y in zip(l, v))

    regions, sources, keys = [], [], []
    for r in range(h + 1):
        for B in itertools.combinations(range(h), r):
            for c in itertools.product(*(range(amax[i]) for i in B)):
                fixed = dict(zip(B, c))
                Ap = [a for a in A if all(a[i] <= fixed[i] for i in B)]
                if not Ap:
                    continue
                tmax = {e: max(-dot(lcols[e], a) for a in Ap) for e in neg}
                smin = {j: min(dot(lcols[j], a) for a in Ap) for j in pos}
                facs = {a: ([(e, tmax[e], tmax[e] + dot(lcols[e], a)) for e in neg],
                            [(j, smin[j], dot(lcols[j], a) - smin[j]) for j in pos])
                        for a in Ap}
                free = [i for i in range(h) if i not in fixed]
                k = len(free)
                ineqs = [([Fraction(int(q == t)) for q in range(k)], Fraction(-amax[i]))
                         for t, i in enumerate(free)]
                for j in pos:
                    const = sum(lcols[j][i] * fixed[i] for i in fixed) - smin[j]
                    ineqs.append(([Fraction(lcols[j][i]) for i in free], Fraction(const)))
                ri = len(regions)
                if k == 0:
                    if all(cst >= 0 for _, cst in ineqs):
                        regions.append((Ap, facs))
                        keys.append((B, c))
                        sources.append(_PointSource(ri, [tuple(fixed[i] for i in range(h))]))
                    continue
                gkey = (k, tuple((tuple(a_), cst) for a_, cst in ineqs))
                geo = _GEO.get(gkey)
                if geo is None:
                    geo = _GEO[gkey] = _coset_geometry(ineqs, k)
                if geo is None:                      # no real points
                    continue
                d, W, bases = geo
                regions.append((Ap, facs))
                keys.append((B, c))
                if d == k:
                    sources.append(_RandomSource(ri, h, fixed, free))
                elif d:
                    sources.extend(_RandomSource(ri, h, fixed, free, b, W) for b in bases)
                else:
                    pts = []
                    for b in bases:
                        N = [0] * h
                        for i, v in fixed.items():
                            N[i] = v
                        for t, i in enumerate(free):
                            N[i] = b[t]
                        pts.append(tuple(N))
                    if pts:
                        sources.append(_PointSource(ri, pts))
    return regions, sources, keys


# --------------------------------------------------------------------------------------
# certificates: the same proof as toricpf.ideal.certify_annihilation, computed faster
# --------------------------------------------------------------------------------------

def _mul_linear(t, c0, coef):
    """{packed exponent: coeff} * (c0 + sum c x_i), coef = [(increment of x_i, c)]."""
    out = {e: v * c0 for e, v in t.items()} if c0 else {}
    get = out.get
    for di, c in coef:
        for e, v in t.items():
            g = e + di
            out[g] = get(g, 0) + v * c
    return out


def _theta_free(P, a, fixed, inc):
    """P_a(N - a) as a polynomial in the free coordinates (N_i = fixed[i] on B)."""
    out = {}
    for b, c in P.items():
        t = {0: int(c)}
        for i, d in enumerate(b):
            if not d:
                continue
            if i in fixed:
                v = (fixed[i] - a[i]) ** d
                if not v:
                    t = {}
                    break
                t = {e: w * v for e, w in t.items()}
            else:
                for _ in range(d):
                    t = _mul_linear(t, -int(a[i]), [(inc[i], 1)])
        for e, w in t.items():
            out[e] = out.get(e, 0) + w
    return out


_EVALUATE = True     # r3.9: region checks by value where possible (False: expand Phi always)


def _phi_terms(h, cols, neg, by_z, Ap, tmax, smin):
    """For _phi_at: per term a of the region, its theta-terms {b: c}, how many linear
    factors of each column it takes, and its largest exponent per coordinate."""
    out = []
    for a in Ap:
        P = [(b, int(c)) for b, c in by_z[a].items() if c]
        if not P:
            continue
        ce = [(e, tmax[e] + sum(cols[e][i] * a[i] for i in range(h))) for e in neg]
        cj = [(j, sum(cols[j][i] * a[i] for i in range(h)) - sm) for j, sm in smin.items()]
        top = [max(b[i] for b, _ in P) for i in range(h)]
        out.append((a, P, ce, cj, top))
    return out


def _phi_at(N, h, cols, terms, tmax, smin):
    """Phi(N) = sum_a P_a(N - a) num_a(N) den_a(N) at one integer point N (all h
    coordinates), from its definition -- the value of the polynomial _check_region_free
    builds, without building it: num_a = prod_{i=1..cnt} (y_e - tmax_e + i), y_e = -l_e.N,
    den_a = prod_{i=0..cnt-1} (x_j - smin_j - i), x_j = l_j.N."""
    pre = {}
    for e, t in tmax.items():
        cnt = max((c for _, _, ce, _, _ in terms for f, c in ce if f == e), default=0)
        Y = -sum(cols[e][i] * N[i] for i in range(h)) - t
        arr = [1] * (cnt + 1)
        for i in range(1, cnt + 1):
            arr[i] = arr[i - 1] * (Y + i)
        pre[e] = arr
    for j, sm in smin.items():
        cnt = max((c for _, _, _, cj, _ in terms for f, c in cj if f == j), default=0)
        X = sum(cols[j][i] * N[i] for i in range(h)) - sm
        arr = [1] * (cnt + 1)
        for i in range(1, cnt + 1):
            arr[i] = arr[i - 1] * (X - i + 1)
        pre[j] = arr
    total = 0
    for a, P, ce, cj, top in terms:
        F = 1
        for e, c in ce:
            F *= pre[e][c]
        for j, c in cj:
            F *= pre[j][c]
        if not F:
            continue
        pw = []
        for i in range(h):
            m, row = N[i] - a[i], [1] * (top[i] + 1)
            for q in range(1, top[i] + 1):
                row[q] = row[q - 1] * m
            pw.append(row)
        v = 0
        for b, c in P:
            for i, bi in enumerate(b):
                if bi:
                    c *= pw[i][bi]
            v += c
        total += F * v
    return total


CERT_EXPAND = "dict"   # r3.11.22 (draft): Phi's expansion for a region that must vanish identically


def set_cert_expand(mode: str):
    """CERT_EXPAND = mode: "dict" (Python ints, the default) or "flint" (python-flint's
    fmpz_mpoly, where it is available; the dict expansion where it is not)."""
    global CERT_EXPAND
    if mode not in ("dict", "flint"):
        raise ValueError("cert_expand: 'dict' or 'flint'")
    CERT_EXPAND = mode


def _phi_zero_flint(h, cols, neg, by_z, Ap, fixed, free, tmax, smin):
    """r3.11.22 (draft): whether Phi -- expand()'s polynomial in the free coordinates -- is zero,
    by python-flint's fmpz_mpoly; None where fmpz_mpoly is not available.  A column's linear
    factors are consecutive shifts of one linear form, and a term a takes a prefix of them, so
    each column's prefix products are built once, a term is P_a(N - a) times one prefix product a
    column, and Phi is their sum: a few large products in FLINT where expand() makes one pass
    over a growing dict a factor (on c7c9bfc76c05's operator of z-degree 15, the interior
    region's expansion was 230 s of its 242 s certificate in a test environment)."""
    try:
        from flint import fmpz_mpoly_ctx
    except ImportError:
        return None
    k = len(free)
    if not k:
        return None
    ctx = fmpz_mpoly_ctx.get(tuple(f"x{t}" for t in range(k)))
    xs = ctx.gens()
    zero = xs[0] - xs[0]                            # constants by int arithmetic: the calls every
    at = {i: t for t, i in enumerate(free)}         # python-flint since 0.7 has

    def const(c):
        return zero + int(c)

    def fsum(vec):
        return sum(vec[i] * fixed[i] for i in fixed)

    def linear(c0, coef):
        f = const(c0)
        for i, c in coef:
            f = f + int(c) * xs[at[i]]
        return f
    lin = {}
    for e in neg:                                   # y_e = -l_e.N
        lin[e] = (-fsum(cols[e]), [(i, -cols[e][i]) for i in free if cols[e][i]])
    for j in smin:                                  # x_j = l_j.N
        lin[j] = (fsum(cols[j]), [(i, cols[j][i]) for i in free if cols[j][i]])
    count = {}
    for a in Ap:
        for e in neg:
            count[(e, a)] = tmax[e] + sum(cols[e][i] * a[i] for i in range(h))
        for j, sm in smin.items():
            count[(j, a)] = sum(cols[j][i] * a[i] for i in range(h)) - sm
    prefix = {}
    for e in neg:
        c0, coef = lin[e]
        top = max(count[(e, a)] for a in Ap)
        R = [const(1)]
        for i in range(1, top + 1):
            R.append(R[-1] * linear(c0 + (i - tmax[e]), coef))
        prefix[e] = R
    for j, sm in smin.items():
        c0, coef = lin[j]
        top = max(count[(j, a)] for a in Ap)
        R = [const(1)]
        for i in range(top):
            R.append(R[-1] * linear(c0 + (-sm - i), coef))
        prefix[j] = R
    total = const(0)
    for a in Ap:
        theta = const(0)
        for b, c in by_z[a].items():
            if not c:
                continue
            t = const(c)
            for i, d in enumerate(b):
                if not d:
                    continue
                if i in fixed:
                    t = t * int((fixed[i] - a[i]) ** d)
                else:
                    t = t * (xs[at[i]] - int(a[i])) ** d
            theta = theta + t
        if theta == 0:
            continue
        for c in sorted(list(neg) + list(smin), key=lambda c: count[(c, a)]):   # smaller first
            theta = theta * prefix[c][count[(c, a)]]
        total = total + theta
    return bool(total == 0)


def _check_region_free(h, cols, neg, by_z, Ap, fixed, amax):
    """toricpf.ideal._check_region, with Phi built directly in the free coordinates of the region.

    _check_region expands Phi = sum_a P_a(N-a) num_a(N) den_a(N) in all h coordinates and
    then substitutes N_i = c_i (i in B).  Substitution commutes with sums and products, so
    substituting into every linear factor first gives the same polynomial in k = h - |B|
    variables -- far smaller for every region but the interior one.  The products by linear
    factors run on exponents packed into one integer (`bits` per variable, more than the
    degree of Phi, so no carry).  From Phi on, the checks are _check_region's: same verdict,
    same cosets, same witness.

    r3.9: Phi is expanded only where a polynomial is needed -- a region whose coset is all
    of its free coordinates (d = k: Phi must be the zero polynomial), a grid too large to
    evaluate, or a witness after a failed check.  Every other check is a value: Phi at the
    point of a 0-dimensional coset, and on a coset base + W t of dimension d < k, Phi at
    the grid t in {0..deg}^d, deg >= the degree of Phi, which decides exactly whether Phi
    vanishes on the coset (_Poly.vanishes_on); the values come from Phi's definition
    (_phi_at) without expanding it.  On an h11 = 5 class (98e32f910967) most regions are
    of this kind, and their expansion was most of a certificate's time."""
    tmax = {e: max(-sum(cols[e][i] * a[i] for i in range(h)) for a in Ap) for e in neg}
    smin = {j: min(sum(cols[j][i] * a[i] for i in range(h)) for a in Ap)
            for j in range(len(cols)) if j not in neg}
    free = [i for i in range(h) if i not in fixed]
    k = len(free)
    deg = 0
    for a in Ap:
        da = max(sum(b) for b in by_z[a])
        for e in neg:
            da += tmax[e] + sum(cols[e][i] * a[i] for i in range(h))
        for j, sm in smin.items():
            da += sum(cols[j][i] * a[i] for i in range(h)) - sm
        deg = max(deg, da)
    expanded = []

    def expand():
        """Phi as a _Poly in the k free coordinates (built once, on first need)."""
        if expanded:
            return expanded[0]
        bits = max(8, deg.bit_length() + 1)
        inc = {i: 1 << (bits * t) for t, i in enumerate(free)}

        def fsum(vec):
            return sum(vec[i] * fixed[i] for i in fixed)
        lin = {}
        for e in neg:                               # y_e = -l_e.N
            lin[e] = (-fsum(cols[e]), [(inc[i], -cols[e][i]) for i in free if cols[e][i]])
        for j in smin:                              # x_j = l_j.N
            lin[j] = (fsum(cols[j]), [(inc[i], cols[j][i]) for i in free if cols[j][i]])
        total = {}
        for a in Ap:
            t = _theta_free(by_z[a], a, fixed, inc)
            if not t:
                continue
            for e in neg:
                c0, coef = lin[e]
                t_a = -sum(cols[e][i] * a[i] for i in range(h))
                for i in range(1, tmax[e] - t_a + 1):
                    t = _mul_linear(t, c0 + (i - tmax[e]), coef)
            for j, sm in smin.items():
                c0, coef = lin[j]
                s_a = sum(cols[j][i] * a[i] for i in range(h))
                for i in range(s_a - sm):
                    t = _mul_linear(t, c0 + (-sm - i), coef)
            for e, v in t.items():
                total[e] = total.get(e, 0) + v
        mask = (1 << bits) - 1
        expanded.append(_Poly(k, {tuple((e >> (bits * s)) & mask for s in range(k)): v
                                  for e, v in total.items() if v}))
        return expanded[0]

    terms = []

    def value(x):
        """Phi at the free coordinates x (the fixed ones from the region)."""
        if not _EVALUATE:
            return expand()(x)
        if not terms:
            terms.append(_phi_terms(h, cols, neg, by_z, Ap, tmax, smin))
        return _phi_at(_lift(x, fixed, free, h), h, cols, terms[0], tmax, smin)
    # ---- from here on toricpf.ideal._check_region (after its substitutions), with the coset
    # geometry -- a function of the inequalities only -- cached across regions and operators
    ineqs = []
    for pos, i in enumerate(free):
        ineqs.append(([Fraction(int(p == pos)) for p in range(k)], Fraction(-amax[i])))
    for j, sm in smin.items():
        const = sum(cols[j][i] * fixed[i] for i in fixed) - sm
        ineqs.append(([Fraction(cols[j][i]) for i in free], Fraction(const)))
    if k == 0:
        val = value([])
        live = all(c >= 0 for _, c in ineqs)
        return RegionCheck(fixed, len(Ap), 0, 1, (not live) or val == 0,
                           None if (not live or val == 0) else tuple(fixed[i] for i in range(h)))
    gkey = (k, tuple((tuple(a), c) for a, c in ineqs))
    geo = _GEO.get(gkey)
    if geo is None:
        if len(_GEO) > 200000:
            _GEO.clear()
        geo = _GEO[gkey] = _coset_geometry(ineqs, k)
    if geo is None:                                 # infeasible: no lattice points
        return RegionCheck(fixed, len(Ap), 0, 0, True)
    d, W, bases = geo
    if d == k:
        zero = (_phi_zero_flint(h, cols, neg, by_z, Ap, fixed, free, tmax, smin)
                if CERT_EXPAND == "flint" else None)
        if zero:                                    # r3.11.22: FLINT says Phi = 0
            return RegionCheck(fixed, len(Ap), d, 1, True, None)
        Phi = expand()                              # the dict expansion decides otherwise (and
        ok = Phi.is_zero()                          # gives the witness of a failure)
        return RegionCheck(fixed, len(Ap), d, 1, ok,
                           None if ok else _witness(Phi, ineqs, k, fixed, free, h))
    checks, ok, witness = 0, True, None
    grid = _EVALUATE and (deg + 1) ** d <= _pf._GRID_MAX
    for base in bases:
        checks += 1
        if d == 0:
            if value(base) != 0:
                ok = False
                witness = _lift(base, fixed, free, h)
                break
        else:
            if grid:
                vanishes = all(
                    value([b + sum(ts * w[i] for ts, w in zip(t, W)) for i, b in enumerate(base)]) == 0
                    for t in itertools.product(range(deg + 1), repeat=d))
            else:
                vanishes = expand().vanishes_on(base, W)
            if not vanishes:
                ok = False
                witness = _witness(expand(), ineqs, k, fixed, free, h)
                break
    return RegionCheck(fixed, len(Ap), d, checks, ok, witness)


_GEO = {}     # (k, inequalities) -> None | (dim V, W, coset base points), per process

try:
    import PyNormaliz as _NMZ
except ImportError:                                  # optional
    _NMZ = None

# The polyhedral part of a region (mm5): 'fm' -- Fourier-Motzkin (rewritten in mm6), whose
# cosets come in _check_region's order, so certify_fast reproduces certify_annihilation;
# 'normaliz' -- PyNormaliz (12x faster than mm5's Fourier-Motzkin on THIN5's Graver box);
# 'both' -- compute both, raise if they differ, use Fourier-Motzkin's; 'auto' -- Normaliz
# when PyNormaliz imports, else Fourier-Motzkin.  r3.11.77: 'fm' is the default (it was 'auto').
# On 40 h11 = 5 classes (10 Nov, the development machine) it cost x0.99 of Normaliz's time in
# all (x0.90 on the geometry), with the same peak memory and the same results, and 'both' found
# no region where the two disagree -- so no proof needs to rest on Normaliz, whose coset lists
# nothing here checks (a missing coset would leave no trace in a record).
GEOMETRY = "fm"
GEO_STATS = {"normaliz": 0, "empty": 0, "fm": 0, "fallback": 0, "checked": 0}   # this process


def set_geometry(mode: str):
    """GEOMETRY = mode, and forget the cached cosets (they would mix backends)."""
    global GEOMETRY
    if mode not in ("auto", "fm", "normaliz", "both"):
        raise ValueError("geometry must be 'auto', 'fm', 'normaliz' or 'both'")
    if mode in ("normaliz", "both") and _NMZ is None:
        raise ImportError("PyNormaliz is not installed")
    GEOMETRY = mode
    _GEO.clear()


def _coset_geometry(ineqs, k):
    """None if the region {x in R^k : a.x + c >= 0} has no lattice points it needs, else
    (d = dim of its recession span V, W = a basis of the lattice V cap Z^k, one base point per
    coset of V cap Z^k that holds lattice points of the region; [] when d = k, where Phi itself
    must vanish).  Computed by the backend GEOMETRY selects."""
    mode = GEOMETRY if GEOMETRY != "auto" else ("normaliz" if _NMZ is not None else "fm")
    if mode == "fm":
        GEO_STATS["fm"] += 1
        return _coset_geometry_fm(ineqs, k)
    nz = _coset_geometry_nz(ineqs, k)
    if mode == "normaliz" and nz:                    # lattice points, self-consistent
        GEO_STATS["normaliz"] += 1
        return nz
    fm = _coset_geometry_fm(ineqs, k)
    if mode == "normaliz":
        # nz is False (not usable) or None: 'no lattice points' is the one answer nothing in
        # the region can contradict -- a backend that wrongly returned nothing would make the
        # region vacuous, and every operator would pass there -- so Fourier-Motzkin confirms
        # it.  Cheap: infeasibility shows in the first elimination (2% of FM's time on
        # THIN5's Graver box).
        if nz is None and _geometry_key(fm, k) is None:
            GEO_STATS["empty"] += 1
        else:
            GEO_STATS["fallback"] += 1
            if nz is None:
                import warnings
                warnings.warn("Normaliz found no lattice points in a region where "
                              "Fourier-Motzkin finds some; using Fourier-Motzkin's cosets")
        return fm
    if nz is False:                                  # 'both': Normaliz's answer not usable
        GEO_STATS["fallback"] += 1
        return fm
    if _geometry_key(fm, k) != _geometry_key(nz, k):
        raise RuntimeError(f"Normaliz and Fourier-Motzkin disagree on a region: {ineqs}")
    GEO_STATS["checked"] += 1
    return fm


def _geometry_key(geo, k):
    """What any correct geometry must agree on: d, and the set of cosets with lattice points
    (as classes modulo V cap Z^k).  A region with real but no lattice points counts as empty."""
    if geo is None or (geo[0] < k and not geo[2]):
        return None
    d, W, bases = geo
    if d == k:
        return (d, None)
    perp = _integer_kernel(W, k)[0] if W else [[int(i == j) for j in range(k)] for i in range(k)]
    H = fmpz_mat(len(perp), k, [x for p in perp for x in p]).hnf()    # one basis per lattice
    perp = [[int(H[i, j]) for j in range(k)] for i in range(len(perp))]
    return (d, frozenset(tuple(sum(p[i] * b[i] for i in range(k)) for p in perp) for b in bases))


def _coset_geometry_nz(ineqs, k):
    """The same with PyNormaliz: module generators of the region's lattice points (every
    lattice point is one plus an element of the recession monoid, which lies in V cap Z^k, so
    they meet every coset that holds lattice points) and the recession cone's extreme rays.
    None means 'no lattice points' (confirmed by _coset_geometry).  False -- use
    Fourier-Motzkin -- if the answer is not self-consistent: a generator not at level 1 or
    outside the region, a ray outside the recession cone, or rays whose rank is not the
    recession rank (checked for every d, 0 and k included)."""
    try:
        M = []
        for a, c in ineqs:
            den = lcm(*[x.denominator for x in a], c.denominator)
            M.append([int(x * den) for x in a] + [int(c * den)])
        C = _NMZ.Cone(inhom_inequalities=M)
        raw = [[int(x) for x in g] for g in C.ModuleGenerators()]
        if not raw:
            return None
        if any(g[k] != 1 for g in raw):
            return False                             # not the module generators at level 1
        gens = sorted({tuple(g[:k]) for g in raw})
        if any(sum(r[i] * g[i] for i in range(k)) + r[k] < 0 for r in M for g in gens):
            return False                             # a 'generator' outside the region
        d = int(C.RecessionRank())
        rays = [r[:k] for r in ([int(x) for x in v] for v in C.ExtremeRays()) if r[k] == 0]
        if any(sum(r[i] * v[i] for i in range(k)) < 0 for r in M for v in rays):
            return False                             # a 'ray' outside the recession cone
        perp = (_integer_kernel(rays, k)[0] if rays else
                [[int(i == j) for j in range(k)] for i in range(k)])
        if len(perp) != k - d:
            return False                             # rays and recession rank disagree
        if d == k:
            return (k, None, [])
        if d == 0:
            return (0, [], [list(g) for g in gens])
        W, _ = _integer_kernel(perp, k)
        seen, bases = set(), []
        for g in gens:
            key = tuple(sum(p[i] * g[i] for i in range(k)) for p in perp)
            if key not in seen:
                seen.add(key)
                bases.append(list(g))
        return (d, W, bases)
    except Exception:                                # noqa: BLE001 -- an API we did not expect
        return False


def _coset_geometry_fm(ineqs, k):
    """_check_region's polyhedral part, in integer arithmetic: None if the region has no
    real points, else (d = dim V, W = a basis of the lattice V cap Z^k, one base point per
    coset of V cap Z^k with lattice points, in lexicographic order of the complement
    coordinates; [] when d = k, where Phi itself must vanish).  mm6: the same cosets as
    certify_annihilation's computation (the same points, in the same order, when d = 0),
    with the recession span from implicit equalities instead of every (k-1)-subset of the
    rows, the base points by project-and-lift instead of scanning a bounding box, and
    integer rows instead of fractions."""
    rows = []
    for a, c in ineqs:
        den = lcm(*[Fraction(x).denominator for x in a], Fraction(c).denominator)
        rows.append(tuple(int(Fraction(x) * den) for x in a) + (int(Fraction(c) * den),))
    rows = _iprune(rows)
    if rows is None or _projections(rows, k) is None:
        return None
    V = _recession_span(rows, k)
    d = len(V)
    if d == k:
        return d, None, []
    if d:
        perp, _ = _integer_kernel([[int(x) for x in v] for v in V], k)
        W, Wc = _integer_kernel(perp, k)
    else:
        W, Wc = [], [[int(i == j) for i in range(k)] for j in range(k)]
    kd = len(Wc)
    uin = [tuple(sum(r[i] * w[i] for i in range(k)) for w in W)
           + tuple(sum(r[i] * w[i] for i in range(k)) for w in Wc) + (r[-1],) for r in rows]
    if d:
        uin = _fm_chain(uin, [0] * d)[-1]
    return d, W, [[sum(Wc[s][i] * u[s] for s in range(kd)) for i in range(k)]
                  for u in _lattice_points(uin, kd)]


def _region_job(chunk, mode="auto", expand="dict"):
    """Regions of a certificate in a worker process, with the parent's geometry backend (a
    worker forked earlier keeps the mode it was forked with; its coset cache must follow) and
    expansion (r3.11.22)."""
    global GEOMETRY, CERT_EXPAND
    if mode != GEOMETRY:
        GEOMETRY = mode
        _GEO.clear()
    CERT_EXPAND = expand
    return [_check_region_free(*args) for args in chunk]


def _region_args(op, charges, negative):
    """The arguments of every region check of certify_annihilation, in its order."""
    h = op.h
    Q = [tuple(int(x) for x in r) for r in charges]
    cols = [[Q[a][j] for a in range(h)] for j in range(len(Q[0]))]
    neg = set(negative)
    by_z = {tuple(a): {tuple(b): int(c) for b, c in P.items()} for a, P in op.by_z().items()}
    A = list(by_z)
    amax = tuple(max(a[i] for a in A) for i in range(h))
    out = []
    for r in range(h + 1):
        for B in itertools.combinations(range(h), r):
            for c in itertools.product(*(range(amax[i]) for i in B)):
                fixed = dict(zip(B, c))
                Ap = [a for a in A if all(a[i] <= fixed[i] for i in B)]
                if Ap:
                    out.append((h, cols, neg, by_z, Ap, fixed, amax))
    return out


def certify_fast(op, charges, negative=(0,), stop_on_failure: bool = False,
                 workers=0) -> Certificate:
    """toricpf.ideal.certify_annihilation -- the same regions, polynomials and checks, hence the
    same Certificate -- with each region's Phi built in its free coordinates
    (_check_region_free) and, with workers > 1 ('auto': one per CPU), the regions checked
    in parallel (results read in order, so stop_on_failure stops at the same region)."""
    args = _region_args(op, charges, negative)
    nw = _ncpu(workers)
    regions, all_ok = [], True
    nterms = sum(len(P) for P in op.by_z().values())
    if nw and len(args) >= 2 * nw and len(args) * nterms >= _CERT_PAR_WORK:
        size = max(1, len(args) // (4 * nw))
        chunks = [args[:1]] + [args[i:i + size] for i in range(1, len(args), size)]
        futs = [_pool(nw).submit(_region_job, ch, GEOMETRY, CERT_EXPAND) for ch in chunks]
        results = (chk for f in futs for chk in f.result())
    else:
        futs, results = [], (_check_region_free(*a) for a in args)
    for chk in results:
        regions.append(chk)
        all_ok &= chk.ok
        if stop_on_failure and not all_ok:
            for f in futs:
                f.cancel()
            return Certificate(False, regions)
    return Certificate(all_ok, regions)


# --------------------------------------------------------------------------------------
# the three null spaces
# --------------------------------------------------------------------------------------

def _series_kernel(I, cols, margin, max_row_degree, min_row_degree, nf=False):
    """PFIdeal._kernel with the same rows and the same stopping rule, mod p."""
    n = len(cols)
    sysm = _System(I, cols, "series")
    zmax = max(sum(a) for a, _ in sysm.groups)
    required = zmax + I.unisolvent_depth(max(sum(b) for _, b in cols))
    if min_row_degree is not None:
        required = max(required, int(min_row_degree))
    tr = _Tracker(n, I.mm.prime(0), I.mm.step)
    total, M = 0, -1
    while True:                                   # the initial block
        M += 1
        labs, _ = sysm.feed(tr, sysm.layer_labels(M))
        total += len(labs)
        if M >= zmax and (total >= n or M >= required):
            break
        if max_row_degree is not None and M >= max_row_degree:
            break
    rank, stable = tr.rank, 0
    while rank < n and (stable < margin or M < required + margin):
        if max_row_degree is not None and M >= max_row_degree:
            I._stop_warning(M, required, margin)
            break
        M += 1
        labs, _ = sysm.feed(tr, sysm.layer_labels(M))
        if labs:
            if tr.rank > rank:
                rank, stable = tr.rank, 0
                continue
        stable += 1
    K = sysm.reconstruct(tr, nf) if tr.rank < n else fmpz_mat(n, 0)
    I.last_system = (cols, M)
    return K, M, required, _stats(sysm, tr, depth=M, **_nf_stats(K))


def _identity_kernel(I, cols, nf=False):
    """The annihilators inside span(cols) from the certificate's region identities."""
    n, cfg = len(cols), I.mm
    if cfg.incremental:
        return _incremental_kernel(I, cols, nf)
    sysm = _System(I, cols, "identity")
    tr = _Tracker(n, cfg.prime(0), cfg.step)
    rounds = _sample(sysm, tr, cfg, random.Random(cfg.seed))
    K = sysm.reconstruct(tr, nf) if tr.rank < n else fmpz_mat(n, 0)
    I.last_system = (cols, -1)
    return K, -1, 0, _stats(sysm, tr, rounds=rounds, regions=len(sysm.spec["regions"]),
                            cosets=len(sysm.sources), **_nf_stats(K))


def _sample(sysm, tr, cfg, rng) -> int:
    """Rows from every coset of the system's regions into the tracker, cfg.batch points per
    coset and then four times as many while a coset's whole batch was new, until every coset
    is exhausted (a batch not entirely new) or the rank is full; the number of rounds."""
    n = tr.d
    active, rounds = [(s, cfg.batch) for s in sysm.sources], 0
    while active and tr.rank < n:
        rounds += 1
        labels, owner = [], {}
        for si, (src, b) in enumerate(active):
            for lab in src.sample(b, rng):
                labels.append(lab)
                owner[lab] = si
        labs, kept = sysm.feed(tr, labels)
        nk = [0] * len(active)
        for lab, k in zip(labs, kept):
            nk[owner[lab]] += k
        # a coset whose whole batch was new may have more; any other is exhausted
        active = [(src, min(4 * b, n - tr.rank + cfg.batch))
                  for (src, b), c in zip(active, nk) if not src.finite and c == b]
    return rounds


# ---- incremental elimination (r3.10, MMConfig(incremental=True)) -------------------------

class _Fresh(Exception):
    """Why a null space starts afresh instead of continuing the last one of its order."""


class _IncState:
    """What incremental elimination keeps of the last null space of one order (kept in
    I._mm_incremental[order]): the tracker and its columns, the geometry its labels refer
    to, the normalisation each identity row was kept in, and the columns with a unit row."""

    def __init__(self, order, p):
        self.order, self.p = order, p
        self.tr = None                  # _ReplayTracker over self.cols
        self.cols, self.A = [], frozenset()
        self.geo = self.info = None     # the geometry of tr.lab's regions; _region_info of it
        self.rnorm = []                 # per kept row: (tmax, smin) it was kept in; None: unit
        self.killed = set()             # columns (indices into self.cols) with a unit row
        self.rungs = 0                  # null spaces so far (the seed of the next points)


def _incremental_kernel(I, cols, nf=False):
    """_identity_kernel with incremental elimination (MMConfig(incremental=True), r3.10).

    The last null space of the same order (I._mm_incremental[order]) is continued when it
    can be (_continue): its kept rows stay, relabelled to the regions of the new box and
    rescaled; its echelon form is extended to the new columns by replaying how it was formed
    (_ReplayTracker.extend); every column the gauge has taken since gets a unit row; then
    every coset of the new box is sampled as in a fresh null space until it is exhausted.
    Otherwise -- the first box of an order, a smaller box, a gauged column back, another
    first prime, too many new columns (incremental_step), a row on no coset of the new box --
    the null space starts afresh, with a _ReplayTracker, so that the next box can continue
    it.  A null space too large to keep (2 d^2 words over incremental_mb, _fits) runs with
    the default path's _Tracker and keeps nothing: recording would double its memory.

    Why the kernel is a fresh null space's.  Every carried row is an identity row of the new
    box.  A point N of region (B, c) keeps its region unless some coordinate i outside B is
    constant on its coset and below the new amax_i; then it moves to the region with those
    coordinates fixed too, and that it lies on one of that region's cosets is checked
    exactly (lattice membership).  There its row, on the old columns, is the old row times
    Lambda(N) = C_old(N) / C_new(N): the old region's terms are terms of the new one, so the
    normalisation only widens, and Lambda is a product of linear factors
    (the multimodular note, incremental elimination), checked at two witness entries of every row.  Rows
    scaled by nonzero scalars span the same space, so the carried echelon form, extended by
    the rows' new entries divided by Lambda, is that of identity rows of the new box.  A
    unit row imposes x_c = 0, which a fresh search imposes by leaving the gauged column c
    out.  Each coset is then sampled until a batch is not entirely new, the stopping rule of
    a fresh null space, so the kernel is the annihilator space of the box modulo the gauge
    -- the same, with the same probability, and its reduced echelon form over Q, the
    operators, the same.  Every operator is still certified."""
    cfg = I.mm
    order = max(sum(b) for _, b in cols)
    store = I.__dict__.setdefault("_mm_incremental", {})
    for o in [o for o in store if o < order]:
        del store[o]                    # the ladder has moved past that order
    st = store.pop(order, None)
    sysm = tr = None
    extra = {}
    if st is not None:
        try:
            sysm, tr, extra = _continue(st, I, cols, cfg)
        except _Fresh as e:
            extra = {"incremental": f"fresh ({e})"}
    if sysm is None:
        st = _IncState(order, cfg.prime(0))
        sysm = _System(I, cols, "identity")
        reason, d = extra.get("incremental", "fresh"), len(cols)
        jump = _next_jump(I, cfg)
        if _fits(d, cfg) and jump is None:
            tr = _ReplayTracker(d, cfg.prime(0), cfg.step)
        else:
            # too large to keep, or the next rung would start afresh anyway: the default
            # path's tracker, which records nothing (the multipliers would double the memory
            # of a null space that cannot be continued, and cost time)
            tr = _Tracker(d, cfg.prime(0), cfg.step)
            if jump is not None:
                reason += f"; not recorded (the next rung adds {jump[0]} of {jump[1]} monomials)"
            elif "incremental_mb" not in reason:
                reason += "; not kept (incremental_mb)"
        extra["incremental"] = reason
        extra["seen before"] = 0
        rng = random.Random(cfg.seed)              # the points of the default path
    else:
        rng = random.Random(1000003 * cfg.seed + 7919 * st.rungs + 1)   # new points
    seen0 = extra.pop("seen before")
    rounds = _sample(sysm, tr, cfg, rng)
    if tr.rank >= tr.d:
        K = fmpz_mat(len(cols), 0)
    else:
        osys = _on_columns(I, sysm, tr, cols) if _RECON_ON_COLUMNS else None
        if osys is None:
            K = sysm.reconstruct(tr, nf)
        else:
            K = osys[0].reconstruct(osys[1], nf)
            _adopt_reconstruction(sysm, osys[0])
            extra["reconstructed on"] = "the search's columns"
    I.last_system = (cols, -1)
    stats = _stats(sysm, tr, rounds=rounds, regions=len(sysm.spec["regions"]),
                   cosets=len(sysm.sources), **extra, **_nf_stats(K))
    stats["rows made"] = tr.seen - seen0
    if not isinstance(tr, _ReplayTracker):
        return K, -1, 0, stats
    # the state the next box of this order continues
    st.tr, st.cols, st.geo = tr, list(sysm.cols), sysm.geo
    st.A = frozenset(a for a, _ in cols)
    st.info = _region_info(I, sysm)
    regions = sysm.geo[0]
    for lab in tr.lab[len(st.rnorm):]:
        st.rnorm.append(None if lab[0] == _UNIT else _region_norm(regions[lab[0]]))
    st.rungs += 1
    jump = _next_jump(I, cfg)
    if jump is not None:                    # the next rung starts afresh: free the memory now
        stats["incremental"] += f"; not kept (the next rung adds {jump[0]} of {jump[1]} monomials)"
    elif tr.words() * 8 <= cfg.incremental_mb * (1 << 20):
        store[order] = st
    else:
        stats["incremental"] += "; state dropped (incremental_mb)"
    return K, -1, 0, stats


def _next_jump(I, cfg):
    """(monomials the next rung adds, its monomials) when solve() knows the next rung and it
    adds clearly more than incremental_step of them, else None (r3.10b).  The next null space
    would then start afresh, so this one is not recorded.  solve() knows the next rung only
    on the fixed ladder's Graver levels (each doubles the set), and says so in
    I._mm_rung_sizes = (this rung's monomials, the next one's or None).  The test is on
    monomials, with a margin of 0.15: the share of new columns, which decides, can be a
    little smaller (the gauge takes more of the old z-exponents' columns, and the tracker
    keeps those)."""
    sizes = I.__dict__.get("_mm_rung_sizes")
    if not sizes or sizes[1] is None:
        return None
    cur, nxt = sizes
    if nxt - cur > min(1.0, cfg.incremental_step + 0.15) * nxt:
        return nxt - cur, nxt
    return None


def _fits(d, cfg) -> bool:
    """Whether the state of a null space on d columns may be kept: its echelon form (r <= d
    rows of d words) and the multipliers (about r^2 words), 2 d^2 words at most, within
    incremental_mb -- about 11600 columns at the default 2048 MB."""
    return 16 * d * d <= cfg.incremental_mb * (1 << 20)


def _continue(st, I, cols, cfg):
    """(system, tracker, statistics) of the null space on `cols` that continues the state st
    (see _incremental_kernel); raises _Fresh when it cannot."""
    p = cfg.prime(0)
    if st.p != p:
        raise _Fresh("another first prime")
    tr = st.tr
    A_new = frozenset(a for a, _ in cols)
    if not st.A <= A_new:
        raise _Fresh("not a larger box")
    want = set(cols)
    if any(st.cols[c] in want for c in st.killed):
        raise _Fresh("a gauged column is back")
    have = set(st.cols)
    added = [m for m in cols if m not in have]
    gone = [c for c, m in enumerate(st.cols) if m not in want and c not in st.killed]
    d_new = len(st.cols) + len(added)
    if len(added) > cfg.incremental_step * d_new:
        raise _Fresh(f"{len(added)} of {d_new} columns new")
    if not _fits(d_new, cfg):
        raise _Fresh("over incremental_mb")
    tcols = st.cols + added
    # the geometry of the tracker's columns: their z-exponents are A_new, and those of
    # columns gauged on every theta-monomial since (rare; their unit rows take them out)
    sysm = _System(I, tcols, "identity", out=cols)
    t0 = time.perf_counter()
    regions, _, keys = sysm.geo
    at = {k: ri for ri, k in enumerate(keys)}
    h, lcols = I.h, sysm.spec["lcols"]
    A_sys = {a for a, _ in sysm.groups}
    amax = tuple(max(a[i] for a in A_sys) for i in range(h))
    oconst, okeys = st.info[0], st.geo[2]
    memb = _region_info(I, sysm)[1]
    labels, ids, moved = [], [], 0
    for i, lab in enumerate(tr.lab):                # each kept point: its region now
        if lab[0] == _UNIT:
            labels.append(lab)
            continue
        ri, N = lab
        B, c = okeys[ri]
        fixed = dict(zip(B, c))
        for t in oconst[ri]:
            if N[t] < amax[t]:
                fixed[t] = N[t]
        Bn = tuple(sorted(fixed))
        moved += len(Bn) > len(B)
        r2 = at.get((Bn, tuple(fixed[t] for t in Bn)))
        if r2 is None or not _on_coset(memb[r2], N):
            raise _Fresh("a kept row is on no coset of the new box")
        labels.append((r2, N))
        ids.append(i)
    delta = len(added)
    raw = None
    if delta and ids:                               # the kept rows on the new columns
        raw = _eval_rows(_sub_spec(I, sysm, added), [labels[i] for i in ids], p)
    norms, invs = {}, []
    for i in ids:
        r2, N = labels[i]
        new = norms.get(r2)
        if new is None:
            new = norms[r2] = _region_norm(regions[r2])
        lam = _lambda(N, st.rnorm[i], new, lcols, p)
        if not lam:
            raise _Fresh("a normalisation narrowed" if lam is None else
                         "a scale factor vanishes mod p")
        facs = regions[r2][1]
        for w, x in tr.wit[i]:
            a, b = tcols[w]
            f = facs.get(a)
            if (0 if f is None else _identity_entry(N, a, b, f, lcols, p)) != lam * x % p:
                import warnings
                warnings.warn("incremental elimination: a kept row is not a multiple of its "
                              "row in the new box; the null space starts afresh")
                raise _Fresh("a witness disagrees")
        invs.append(pow(lam, p - 2, p))
    zero = [0] * delta
    ext = [zero] * tr.r
    if raw is not None:                             # the new entries in each row's own scale
        for i, row in zip(ids, _scale_rows(raw, invs, p)):
            if row is not None:
                ext[i] = row
    carried = tr.r
    tr.extend(ext, delta)
    tr.lab = labels
    t_ext = time.perf_counter() - t0
    seen0 = tr.seen
    if gone:                                        # x_c = 0 for the newly gauged columns
        n = tr.d
        units = []
        for c in gone:
            row = [0] * n
            row[c] = 1
            units.append(row)
        sysm.track(tr, units, [(_UNIT, c) for c in gone])
    st.killed |= set(gone)
    return sysm, tr, {"incremental": "continued", "rows carried": carried,
                      "rows moved": moved, "columns added": delta, "unit rows": len(gone),
                      "columns": tr.d, "t extend": round(t_ext, 3), "seen before": seen0}


def _scale_rows(rows, factors, p):
    """[row * f mod p] for rows (lists of residues; None stays None) and factors f, with
    numpy when it can multiply mod p (the same values)."""
    idx = [k for k, r in enumerate(rows) if r is not None]
    out = [None] * len(rows)
    ops = _np_ops(p) if len(idx) >= _NP_MIN_ROWS else None
    if ops is not None:
        np, mul, _, _ = ops
        A = np.array([rows[k] for k in idx], dtype=np.uint64).reshape(len(idx), -1)
        f = np.array([factors[k] for k in idx], dtype=np.uint64).reshape(-1, 1)
        for k, r in zip(idx, mul(A, np.broadcast_to(f, A.shape)).tolist()):
            out[k] = r
        return out
    for k in idx:
        f = factors[k]
        out[k] = [v * f % p for v in rows[k]]
    return out


_RECON_ON_COLUMNS = True     # r3.10b; False: reconstruct on the tracker's columns (to compare)


class _OnColumns:
    """A continued null space's tracker as _System.reconstruct reads it (p, lab, rank,
    kernel()), seen on the search's own columns: its identity rows only, and its kernel
    restricted to those columns -- zero on the gauged columns, which every kept unit row
    fixes, so nothing is lost."""

    def __init__(self, tr, tcols, cols):
        at = {m: i for i, m in enumerate(tcols)}
        self.p, self._tr, self._idx = tr.p, tr, [at[m] for m in cols]
        self.lab = [lab for lab in tr.lab if lab[0] != _UNIT]
        self.rank = len(self.lab)

    def kernel(self):
        idx = self._idx
        return [[v[i] for i in idx] for v in self._tr.kernel()]


def _on_columns(I, sysm, tr, cols):
    """(system on cols, _OnColumns) for reconstructing a continued null space on the search's
    own columns, or None to reconstruct on the tracker's (r3.10b).

    The reconstruction re-evaluates the kept rows modulo further primes; on the tracker's
    columns these are the identity rows and the unit rows of the gauged columns, on all the
    columns.  When every gauged column has a kept unit row, rank [S; U] = |U| + rank S[:, cols]
    with S the identity rows, so S[:, cols] alone -- the rows on the search's columns, no unit
    row -- is independent and has the same kernel there: the reconstruction of a fresh null
    space, on the same rows as before but fewer columns.  It needs the regions of the search's
    columns to be the tracker's (the same z-exponents, so the same geometry and region
    indices), which fails only when the gauge has taken every theta-monomial of some
    z-exponent; then, or when a unit row was dependent, None."""
    if sysm.out is None:
        return None                         # a fresh null space: its columns are the search's
    if {a for a, _ in sysm.groups} != {a for a, _ in cols}:
        return None
    want = set(cols)
    gauged = {i for i, m in enumerate(sysm.cols) if m not in want}
    if {lab[1] for lab in tr.lab if lab[0] == _UNIT} != gauged:
        return None
    osys = _System(I, cols, "identity")
    if osys.geo is not sysm.geo:            # the same cached geometry, the same regions
        return None
    return osys, _OnColumns(tr, sysm.cols, cols)


def _adopt_reconstruction(sysm, osys):
    """The statistics of a reconstruction on osys, carried over to the null space's system."""
    sysm.t["reconstruct"] += osys.t["reconstruct"]
    sysm.primes_list, sysm.evaluated = osys.primes_list, osys.evaluated
    sysm.primes_used = osys.primes_used
    sysm.confirmed_by_product = osys.confirmed_by_product


def _region_norm(region):
    """(tmax, smin) of a region (Ap, facs): the normalisation of its identity rows."""
    Ap, facs = region
    nf_, df_ = facs[Ap[0]]
    return {e: te for e, te, _ in nf_}, {j: sm for j, sm, _ in df_}


def _lambda(N, old, new, lcols, p):
    """C_old(N) / C_new(N) mod p: the factor of every old term's entry when a row normalised
    by old = (tmax, smin) is normalised by new instead (the multimodular note); None if
    the normalisation narrowed (no polynomial then; a carried row cannot have that)."""
    (to, so), (tn, sn) = old, new
    if to.keys() != tn.keys() or so.keys() != sn.keys():
        return None
    v = 1
    for e, t1 in tn.items():
        t0 = to[e]
        if t1 < t0:
            return None
        if t1 > t0:
            y = -sum(x * z for x, z in zip(lcols[e], N))
            for i in range(1, t1 - t0 + 1):
                v = v * ((y - t1 + i) % p) % p
    for j, s1 in sn.items():
        s0 = so[j]
        if s1 > s0:
            return None
        if s1 < s0:
            x = sum(u * z for u, z in zip(lcols[j], N))
            for i in range(s0 - s1):
                v = v * ((x - s1 - i) % p) % p
    return v


def _identity_entry(N, a, b, f, lcols, p):
    """The entry (a, b) of the identity row at N in a region whose factor data for the term
    a is f: one entry of _identity_row."""
    nf_, df_ = f
    F = 1
    for e, te, cnt in nf_:
        y = -sum(x * z for x, z in zip(lcols[e], N))
        for i in range(1, cnt + 1):
            F = F * ((y - te + i) % p) % p
    for j, sm, cnt in df_:
        x = sum(u * z for u, z in zip(lcols[j], N))
        for i in range(cnt):
            F = F * ((x - sm - i) % p) % p
    for Ni, ai, bi in zip(N, a, b):
        if bi:
            F = F * pow((Ni - ai) % p, bi, p) % p
    return F


def _sub_spec(I, sysm, sub):
    """The identity-row spec of sysm restricted to the columns `sub` (same regions, same
    normalisations): rows on those columns only."""
    groups = I._group(sub)
    gi = {a: g for g, (a, _) in enumerate(groups)}
    regs = [([gi[a] for a in Ap if a in gi], {gi[a]: f[a] for a in Ap if a in gi})
            for Ap, f in sysm.geo[0]]
    return dict(sysm.spec, groups=groups, n=len(sub), regions=regs, units=False)


def _region_info(I, sysm):
    """Per region of the system's geometry: the free coordinates constant on its cosets, and
    what tells whether a point lies on one of them -- ('all',) for a full-dimensional region,
    ('lat', free, perp, keys) for cosets base + V cap Z^k (a point x is on one iff perp . x is
    some perp . base: V cap Z^k is saturated), ('pts', points), or ('none',).  Cached with
    the geometry."""
    key = tuple(sorted({a for a, _ in sysm.groups}))
    cache = I.__dict__.setdefault("_mm_region_info", {})
    info = cache.get(key)
    if info is not None:
        return info
    _, sources, keys = sysm.geo
    h = I.h
    by = {}
    for s in sources:
        by.setdefault(s.ri, []).append(s)
    perps, const, memb = {}, [], []
    for ri, (B, _) in enumerate(keys):
        free = [i for i in range(h) if i not in B]
        srcs = by.get(ri)
        if not srcs:
            const.append(frozenset(free))
            memb.append(("none",))
        elif srcs[0].finite:
            const.append(frozenset(free))
            memb.append(("pts", frozenset(N for s in srcs for N in s.pts)))
        elif srcs[0].W is None:
            const.append(frozenset())
            memb.append(("all",))
        else:
            W, k = srcs[0].W, len(free)
            const.append(frozenset(free[t] for t in range(k) if not any(w[t] for w in W)))
            wk = tuple(tuple(w) for w in W)
            perp = perps.get(wk)
            if perp is None:
                perp = perps[wk] = _integer_kernel(W, k)[0]
            memb.append(("lat", tuple(free), perp,
                         frozenset(tuple(sum(q[t] * s.base[t] for t in range(k)) for q in perp)
                                   for s in srcs)))
    info = cache[key] = (const, memb)
    return info


def _on_coset(m, N) -> bool:
    """Whether the point N lies on a coset of a region, from its _region_info entry m."""
    if m[0] == "all":
        return True
    if m[0] == "pts":
        return N in m[1]
    if m[0] == "lat":
        _, free, perp, keys = m
        x = [N[i] for i in free]
        return tuple(sum(q * v for q, v in zip(row, x)) for row in perp) in keys
    return False


def _nf_stats(K) -> dict:
    """What a null space kept modulo p1 p2 adds to its statistics."""
    if not isinstance(K, _NFKernel):
        return {}
    return {"nf residue rows": len(K.residue), "nf rows": K.dim}


def _series_deepen(I, cols, K0, start, depth):
    """Continue the kernel K0 with the series layers start..depth: the unknowns are the
    d = K0.ncols() coordinates in K0, the rows are B K0 mod p."""
    sysm = _System(I, cols, "series", K0=K0)
    tr = _Tracker(sysm.d, I.mm.prime(0), I.mm.step)
    M = start - 1
    for M in range(max(start, 0), depth + 1):
        labs, _ = sysm.feed(tr, sysm.layer_labels(M))
        if labs and tr.rank >= sysm.d:
            break
    K = sysm.reconstruct(tr) if tr.rank < sysm.d else fmpz_mat(len(cols), 0)
    return K, _stats(sysm, tr, depth=M)


# --------------------------------------------------------------------------------------
# what is installed into toricpf.ideal
# --------------------------------------------------------------------------------------

_SETTINGS = {"rows": "series", "workers": 0, "primes": None, "prime_bits": 61,
             "recon_batch": None, "threads": None, "novelty_first": False, "numpy_rows": True,
             "confirm": "product", "incremental": True, "incremental_step": 0.3,
             "incremental_mb": 2048}
_DEFAULTS = {"method": None, **_SETTINGS}
_ORIG = {}


def _init(self, period=None, *, method=None, rows=None, workers=None, primes=None,
          prime_bits=None, recon_batch=None, threads=None, novelty_first=None,
          numpy_rows=None, confirm=None, incremental=None, incremental_step=None,
          incremental_mb=None, **kw):
    method = method or _DEFAULTS["method"] or "modular"
    if method not in ("modular", "exact", "multimodular"):
        raise ValueError("method must be 'modular', 'exact' or 'multimodular'")
    _ORIG["init"](self, period, method="exact" if method == "exact" else "modular", **kw)
    self.method = method
    given = dict(rows=rows, workers=workers, primes=primes, prime_bits=prime_bits,
                 recon_batch=recon_batch, threads=threads, novelty_first=novelty_first,
                 numpy_rows=numpy_rows, confirm=confirm, incremental=incremental,
                 incremental_step=incremental_step, incremental_mb=incremental_mb)
    self.mm = MMConfig(**{k: _DEFAULTS[k] if v is None else v for k, v in given.items()})
    if method == "multimodular":
        self._pv.lazy = True


def novelty_first_possible(cfg) -> str | None:
    """None if novelty-first can run with these settings, else why not: the residues must
    be modulo 2^61 - 1, the prime of the C(z)-counts (CzBasis), as the first prime."""
    if cfg.prime(0) != int(_pf._P61):
        return "the first prime is not 2^61 - 1 (prime_bits / primes)"
    return None


def _kernel(self, cols, margin, max_row_degree, min_row_degree=None):
    if self.method != "multimodular":
        return _ORIG["kernel"](self, cols, margin, max_row_degree, min_row_degree)
    t0 = time.perf_counter()
    cfg = self.mm
    # novelty-first only inside search_certified(basis=...), which makes exact what it
    # certifies or screens (PFIdeal._deferred_ok); a bare search() stays exact
    nf = bool(cfg.novelty_first and getattr(self, "_deferred_ok", False)
              and novelty_first_possible(cfg) is None)
    with _Threads(cfg.threads):
        if cfg.rows == "identity" and min_row_degree is None and self.charges is not None:
            K, M, req, stats = _identity_kernel(self, cols, nf)
            stats["rows"] = "identity"
        else:
            K, M, req, stats = _series_kernel(self, cols, margin, max_row_degree,
                                              min_row_degree, nf)
            stats["rows"] = "series"
    stats.update(unknowns=len(cols), kernel=K.ncols(),
                 seconds=round(time.perf_counter() - t0, 3))
    cfg.record(stats)
    if isinstance(K, _NFKernel):
        K.stats = stats                  # updated in place when rows are made exact
    return K, M, req


def _deepen_search(self, order, zdeg, depth, *, reduce_new=True, verbose=False):
    if self.method != "multimodular":
        return _ORIG["deepen"](self, order, zdeg, depth, reduce_new=reduce_new, verbose=verbose)
    t0 = time.perf_counter()
    V = Ansatz(self.h, order, zdeg)
    stored = self.kernels.get((V.order, V.zdeg))
    prev = next((st for st in reversed(self.steps)
                 if st.order == V.order and st.zdeg == V.zdeg), None)
    if stored is None or prev is None or prev.row_degree is None:
        return None
    cols, K = stored
    if isinstance(K, _NFKernel):
        K = K.exact_kernel()     # novelty-first: every row exact, as a search without it stores
    T = self._search_table(V)
    monos = sorted(V.monomials(), key=self.term_order.key)
    if [m for m in monos if m not in T.piv] != list(cols):
        return None                               # the gauge changed: the old kernel is stale
    M0 = max(prev.row_degree, -1)
    if K.ncols() and depth > M0:
        t1, d0 = time.perf_counter(), K.ncols()
        with _Threads(self.mm.threads):
            K, stats = _series_deepen(self, cols, K, M0 + 1, depth)
        stats.update(rows="series (deepen)", unknowns=d0, kernel=K.ncols(),
                     seconds=round(time.perf_counter() - t1, 3))
        self.mm.record(stats)
    self.kernels[(V.order, V.zdeg)] = (cols, K)
    step = SearchStep(V.order, V.zdeg, len(monos), len(monos) - len(cols), len(cols))
    step.row_degree, step.row_degree_required = max(depth, M0), depth
    step.own_gauge = T is not self._tables.get(V.order)
    new = self._operators_from_kernel(K, cols) if K.ncols() else []
    return self._accept(new, V, T, step, reduce_new, t0, verbose)


# --------------------------------------------------------------------------------------
# novelty-first (r3.8b)
# --------------------------------------------------------------------------------------

def _operators_from_kernel(self, K, cols):
    if isinstance(K, _NFKernel):
        return K.operators(self, cols)
    return _ORIG["operators"](self, K, cols)


def _make_exact(self, ops, new):
    """PFIdeal._make_exact: the residue operators among `ops` (kept modulo p1 p2 by a
    novelty-first null space) are reconstructed -- one replay per kernel, for their rows
    only -- and replaced, in `new` and in the generators, by the exact operators the
    search would have returned; the theta-multiples cached for them are dropped (the gauge
    table's rows stay: modulo p1 and p2 they are multiples of the exact products)."""
    reg = self.__dict__.get("_nf_ops")
    ops = list(ops)
    if not reg:
        return ops
    by_kernel = {}
    for g in ops:
        e = reg.get(id(g))
        if e is not None and e[0] is g:
            by_kernel.setdefault(id(e[1]), (e[1], []))[1].append((g, e[2]))
    if not by_kernel:
        return ops
    repl = {}
    for K, items in by_kernel.values():
        K.exact_rows([i for _, i in items])
        for g, i in items:
            repl[id(g)] = K.exact_operator(self, K.sysm.cols, i)
            del reg[id(g)]
    gens = self._gens
    touched = set()
    for i, g in enumerate(gens):
        e = repl.get(id(g))
        if e is not None:
            gens[i] = e
            touched.add(i)
    for i, g in enumerate(new):
        e = repl.get(id(g))
        if e is not None:
            new[i] = e
    if touched:
        for key in [key for key in self._thetamul if key[0] in touched]:
            del self._thetamul[key]
    return [repl.get(id(g), g) for g in ops]


def drop_residues(I) -> int:
    """Remove from I the generators novelty-first kept modulo p1 p2 only (C(z)-redundant
    operators, never certified, used only for the gauge of the searches); returns how many.
    solve() calls it at the end, so that every generator of the ideal it returns is exact."""
    reg = I.__dict__.pop("_nf_ops", None) or {}
    n = 0
    for i in range(len(I._gens) - 1, -1, -1):
        e = reg.get(id(I._gens[i]))
        if e is not None and e[0] is I._gens[i]:
            I.remove(i)
            n += 1
    return n


# --------------------------------------------------------------------------------------
# the gauge table mod p (mm4)
# --------------------------------------------------------------------------------------

def _neg_key_of(key):
    """TermOrder.neg_key (cached; the reverse of key's order, for heapq) when `key` is a
    TermOrder's key method, else None."""
    to = getattr(key, "__self__", None)
    if isinstance(to, _pf.TermOrder) and getattr(key, "__func__", None) is _pf.TermOrder.key:
        return to.neg_key
    return None


def _reduce_mod_plain(t, piv, key, p):
    """_reduce_mod for any key: max(t, key=key) at every step (ties, which a TermOrder's key
    never has, broken by the order of t's entries)."""
    while t:
        lm = max(t, key=key)
        row = piv.get(lm)
        if row is None:
            inv = pow(t[lm], p - 2, p)
            return {m: v * inv % p for m, v in t.items()}
        c = t[lm]
        for m, v in row.items():
            w = (t.get(m, 0) - c * v) % p
            if w:
                t[m] = w
            else:
                t.pop(m, None)
    return None


def _reduce_mod(t, piv, key, p):
    """Remainder of the sparse row t mod p against the semi-echelon rows piv ({leading
    monomial: row with leading coefficient 1}), eliminating leading monomials in
    decreasing order; None if it reduces to 0, else the remainder scaled to leading 1.

    With a TermOrder's key the biggest monomial left is taken from a heap (r3.8c):
    max(t, key=key) at every step was quadratic in the length of the row, and the gauge
    tables are built of rows of hundreds of terms.  The steps, and so the result (and the
    order of its entries), are those of the plain loop, which any other key still gets."""
    t = {m: int(v) % p for m, v in t.items()}
    t = {m: v for m, v in t.items() if v}
    neg = _neg_key_of(key)
    if neg is None:
        return _reduce_mod_plain(t, piv, key, p)
    heap = [(neg(m), m) for m in t]
    heapq.heapify(heap)
    while heap:
        lm = heapq.heappop(heap)[1]
        c = t.get(lm)
        if c is None:
            continue                      # cancelled since it was pushed
        row = piv.get(lm)
        if row is None:
            inv = pow(c, p - 2, p)
            return {m: v * inv % p for m, v in t.items()}
        for m, v in row.items():
            old = t.get(m)
            w = ((old or 0) - c * v) % p
            if w:
                t[m] = w
                if old is None:
                    heapq.heappush(heap, (neg(m), m))
            elif old is not None:
                del t[m]
    return None


def _echelon_mod(rows, key, p, piv=None):
    """Insert sparse rows into a semi-echelon form mod p (in place); returns piv."""
    piv = {} if piv is None else piv
    for t in rows:
        r = _reduce_mod(t, piv, key, p)
        if r is not None:
            piv[max(r, key=key)] = r
    return piv


class _ModGaugeTable(_pf._GaugeTable):
    """toricpf.ideal's gauge table with its echelon form computed mod p, incrementally: only the
    rows added since the last use are reduced, and no exact rref is ever formed.  Its pivots
    (piv's keys) are the leading monomials of span{z^c theta^d g in V} mod p.  At a good
    prime they are the exact ones.  At a bad one fewer or later monomials are gauged; they
    still form a set of coordinates on which the span projects bijectively over Q (a minor
    nonzero mod p is nonzero), so every annihilator of the box is still a product plus an
    operator on the remaining unknowns: the search stays complete, and certification is
    untouched.  piv's values are rows mod p (for gauge_nodes, the S-node bookkeeping)."""

    def __init__(self, order, term_order, p):
        super().__init__(order, term_order)
        self.p, self._mp_n, self._nominal = p, 0, {}

    def _reduce(self):
        if not self._dirty:
            return
        for row, lm, par in self.rows[self._mp_n:]:
            self._nominal.setdefault(lm, par)
            r = _reduce_mod(row, self._piv, self.key, self.p)
            if r is not None:
                self._piv[max(r, key=self.key)] = r
        self._mp_n = len(self.rows)
        self._parent = {lm: self._nominal.get(lm) for lm in self._piv}
        self._s = {lm: lm not in self._nominal for lm in self._piv}
        self._dirty = False


def _new_table(self, order):
    if self.method != "multimodular":
        return _ORIG["new_table"](self, order)
    return _ModGaugeTable(order, self.term_order, self.mm.prime(0))


def _accept(self, new, V, T, step, reduce_new, t0, verbose):
    """PFIdeal._accept with the 'reduce the new operators against one another's products
    inside V' step done mod p on the table's echelon form.  A new operator is dropped only
    if it reduces to 0 mod p AND mod a second prime q (against an echelon form of the same
    rows), so dropping a genuinely new operator needs both primes to be bad at once; and
    even that would only cost completeness, which the C(z) targets check, never a proof.

    The echelon form mod q is built the first time an operator reduces to 0 mod p, from the
    gauge table's rows and the products so far, and from then on every product goes into it
    as it goes into the one mod p (r3.8c.3).  Until r3.8c.2 it was rebuilt from all those
    rows for every such operator: on the h11 = 5 class 56552ae2063e (c3 = 4) about 97
    rebuilds of about 570 rows, 55900 reductions and most of the solve.  Either way it spans
    the same rows, and whether an operator reduces to 0 against an echelon form depends only
    on that span, so the same operators are kept and dropped."""
    if self.method != "multimodular" or not reduce_new or not isinstance(T, _ModGaugeTable):
        return _ORIG["accept"](self, new, V, T, step, reduce_new, t0, verbose)
    key, p = self.term_order.key, T.p
    piv = dict(T.piv)
    thetas, zs = V.theta_exponents(), V.z_exponents()
    kept, dropped, prods = [], [], []
    q, pq = None, None          # the second prime's echelon form: built on first need, then kept up

    def products(g):
        for d in thetas:
            if not self._product_fits(g, (0,) * V.h, d, V):
                continue
            Td = g.theta_power_mul(d)
            for c in zs:
                if self._product_fits(g, c, d, V):
                    yield Td.z_mul(c)._t

    for g in sorted(new, key=lambda g: key(g.leading_monomial)):
        if kept and _reduce_mod(g._t, piv, key, p) is None:
            if pq is None:
                q = self.mm.prime(1)
                pq = _echelon_mod([r for r, _, _ in T.rows] + prods, key, q)
            if _reduce_mod(g._t, pq, key, q) is None:
                dropped.append(g)
                continue
        kept.append(g)
        for t in products(g):
            prods.append(t)
            _echelon_mod([t], key, p, piv)
            if pq is not None:
                _echelon_mod([t], key, q, pq)
    self._gens.extend(kept)
    if kept:
        T.extend(self, V)
    step.box_redundant = len(dropped)
    self.order, self.deg = V.order, V.zdeg
    step.found = [g.leading_monomial for g in kept]
    step.seconds = time.perf_counter() - t0
    self.steps.append(step)
    if verbose:
        print(step)
    return kept


def _certify(self, op, stop_on_failure: bool = False):
    cfg = getattr(self, "mm", None)
    if self.method != "multimodular" or cfg is None or not cfg.fast_certify:
        return _ORIG["certify"](self, op, stop_on_failure=stop_on_failure)
    if self.charges is None:
        return _ORIG["certify"](self, op, stop_on_failure=stop_on_failure)   # its error
    t0 = time.perf_counter()
    cert = certify_fast(op, self.charges, negative=self.negative,
                        stop_on_failure=stop_on_failure, workers=cfg.workers)
    T = cfg.total
    T["certificates"] = T.get("certificates", 0) + 1
    T["certify seconds"] = round(T.get("certify seconds", 0.0) + time.perf_counter() - t0, 3)
    return cert


def _change_chart(self, charges_new, **kw):
    J = _ORIG["change_chart"](self, charges_new, **kw)
    if getattr(self, "mm", None) is not None:
        J.mm = self.mm.copy()
    return J


def _ensure(self, degree):
    # GLSMPeriod computes c(n) on demand; its extend() would form every bigint c(n)
    if getattr(self, "lazy", False) and isinstance(self.period, _pf.GLSMPeriod):
        self._extended = max(self._extended, degree)
        return
    return _ORIG["ensure"](self, degree)


def _support_layer(self, M):
    # for a GLSMPeriod every point the cone enumerator lists has c(n) > 0, so the
    # exact test c(n) != 0 (a bigint per support point) is skipped
    if (getattr(self, "lazy", False) and self.enumerator is not None
            and isinstance(self.period, _pf.GLSMPeriod)):
        L = self._layers.get(M)
        if L is None:
            L = self._layers[M] = self.enumerator.layer(M)
        return L
    return _ORIG["support_layer"](self, M)


def install():
    """Install the backend into toricpf.ideal.PFIdeal: done on first use (method="multimodular"
    or enable()), never on import; idempotent.  Call again after reloading toricpf.ideal."""
    P, V = _pf.PFIdeal, _pf._PeriodView
    if getattr(P.__init__, "_mm", False):
        return
    _ORIG.update(init=P.__init__, kernel=P._kernel, deepen=P.deepen_search,
                 change_chart=P.change_chart, certify=P.certify, ensure=V.ensure,
                 support_layer=V.support_layer, new_table=P._new_table, accept=P._accept,
                 operators=P._operators_from_kernel, make_exact=P._make_exact)
    for f in (_init, _kernel, _deepen_search, _change_chart, _certify, _ensure, _support_layer,
              _new_table, _accept, _operators_from_kernel, _make_exact):
        f._mm = True
    P.__init__, P._kernel, P.deepen_search, P.change_chart, P.certify = (
        _init, _kernel, _deepen_search, _change_chart, _certify)
    P._new_table, P._accept = _new_table, _accept
    P._operators_from_kernel, P._make_exact = _operators_from_kernel, _make_exact
    V.ensure, V.support_layer = _ensure, _support_layer


def enable(rows: str = "series", workers=0, primes=None, prime_bits: int = 61,
           recon_batch=None, threads=None, numpy_rows: bool = True, confirm: str = "product",
           incremental: bool = True, incremental_step: float = 0.3,
           incremental_mb: float = 2048):
    """Make method='multimodular' the default of every PFIdeal built from now on
    (toricpf.driver.solve() builds its own, so this is how it gets the path).
    The keywords are those of MMConfig; workers / threads may be 'auto' (one per CPU)."""
    install()
    s = dict(rows=rows, workers=workers, primes=primes, prime_bits=prime_bits,
             recon_batch=recon_batch, threads=threads, numpy_rows=numpy_rows, confirm=confirm,
             incremental=incremental, incremental_step=incremental_step,
             incremental_mb=incremental_mb)
    MMConfig(**s)                                  # validates the settings
    _DEFAULTS.update(method="multimodular", **s)


def disable():
    """Back to toricpf.ideal's own default (method='modular')."""
    _DEFAULTS.update(method=None, **_SETTINGS)


def normaliz_available() -> bool:
    """True when PyNormaliz imported, so that the 'auto' geometry uses Normaliz."""
    return _NMZ is not None


coset_geometry = _coset_geometry
