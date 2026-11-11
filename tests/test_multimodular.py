"""The multimodular backend against the existing paths (formerly test_multimodular.py, whose
lines all had to say SAME).

1. the three paths (modular, multimodular series rows, identity rows) give the same generators
2. the settings (prime sizes, workers, reconstruction batches, threads, the mm3 sizes at their
   extremes) do not change them
3. certify_fast gives certify_annihilation's certificates region by region, on every generator
   and on a false variant of each, sequentially and with the regions in 2 processes
4. two rungs in a row: the gauge table mod p against the exact one
5. with PyNormaliz: Normaliz's cosets against Fourier-Motzkin's, in the solver and region by
   region on THIN5's Graver box (formerly check_normaliz.py)
"""
import inspect
import itertools
import random
from fractions import Fraction
from math import lcm

import pytest

import toricpf.ideal as pf
import toricpf.multimodular as mm
from toricpf.examples import EXAMPLES
from toricpf.ideal import PFIdeal, PFOperator

CASES = [pytest.param("OCTIC", "charges", id="OCTIC"),
         pytest.param("FIVE_RAY", "mum_charges", id="FIVE_RAY", marks=pytest.mark.slow),
         pytest.param("X30", "mum_charges", id="X30", marks=pytest.mark.slow)]
PATHS = [dict(method="multimodular", rows="series"), dict(method="multimodular", rows="identity")]
SETTINGS = [dict(prime_bits=31), dict(prime_bits=26),
            dict(prime_bits=31, recon_batch=3, workers=2), dict(workers="auto", threads="auto")]


@pytest.fixture(autouse=True, scope="module")
def backend():
    mm.install()
    before = mm.GEOMETRY
    yield
    mm.set_geometry(before)


def case(name, chart):
    ex = EXAMPLES[name]
    return ex[chart], ex["mori_rays"]


def run(Q, rays, **kw):
    I = PFIdeal.from_charges(Q, mori_rays=rays, **kw)
    z = I.mori_monomials(rays)
    I.seed_gkz(relations=rays, check_contained=False)
    for k in (2, 3):
        I.search_certified(k, z)
    return I, [frozenset((m, int(v)) for m, v in g.terms.items()) for g in I.gens]


def false_variant(g, rng):
    terms = dict(g.terms)
    key = rng.choice(list(terms))
    terms[key] = terms[key] + 1
    return PFOperator(terms, h=g.h)


def cert_key(c):
    return c.ok, [(r.fixed, r.present, r.dim_V, r.cosets, r.ok, r.witness) for r in c.regions]


@pytest.mark.parametrize("name,chart", CASES)
def test_paths_agree(name, chart):
    Q, rays = case(name, chart)
    _, ref = run(Q, rays, method="modular")
    for kw in PATHS:
        I, gens = run(Q, rays, **kw)
        assert gens == ref, kw
        assert not I.certify_all(), kw


@pytest.mark.parametrize("name,chart", CASES)
def test_settings_do_not_change_the_answer(name, chart):
    Q, rays = case(name, chart)
    _, ref = run(Q, rays, method="multimodular", rows="identity")
    for kw in SETTINGS:
        assert run(Q, rays, method="multimodular", rows="identity", **kw)[1] == ref, kw


@pytest.mark.parametrize("name,chart", CASES)
def test_small_chunks_and_forced_pools(name, chart, monkeypatch):
    Q, rays = case(name, chart)
    _, ref = run(Q, rays, method="multimodular", rows="identity")
    monkeypatch.setattr(mm, "_CHUNK_ENTRIES", 1)
    monkeypatch.setattr(mm, "_ROWS_PAR_ENTRIES", 0)
    monkeypatch.setattr(mm, "_CERT_PAR_WORK", 0)
    for rows in ("identity", "series"):
        assert run(Q, rays, method="multimodular", rows=rows, workers=2)[1] == ref, rows


@pytest.mark.parametrize("name,chart", CASES)
def test_certify_fast_matches_certify_annihilation(name, chart, monkeypatch):
    Q, rays = case(name, chart)
    I, _ = run(Q, rays, method="multimodular", rows="identity")
    mm.set_geometry("fm")          # identical certificates need Fourier-Motzkin's base points
    rng = random.Random(1)
    for g in I.gens:
        for op in (g, false_variant(g, rng)):
            A = pf.certify_annihilation(op, Q, negative=I.negative)
            B = mm.certify_fast(op, Q, negative=I.negative)
            with monkeypatch.context() as m:
                m.setattr(mm, "_CERT_PAR_WORK", 0)          # regions in 2 processes
                C = mm.certify_fast(op, Q, negative=I.negative, workers=2)
            assert cert_key(A) == cert_key(B) == cert_key(C)


@pytest.mark.parametrize("name,chart,extra", [
    pytest.param("OCTIC", "charges", 99, id="OCTIC"),
    pytest.param("FIVE_RAY", "mum_charges", 12, id="FIVE_RAY", marks=pytest.mark.slow),
    pytest.param("X30", "mum_charges", 10, id="X30", marks=pytest.mark.slow)])
def test_two_rungs_gauge_table(name, chart, extra):
    Q, rays = case(name, chart)
    res = {}
    for label, kw in (("existing", dict(method="modular")),
                      ("identity", dict(method="multimodular", rows="identity"))):
        I = PFIdeal.from_charges(Q, mori_rays=rays, **kw)
        z1 = I.mori_monomials(rays)
        l0 = [-Q[a][0] for a in range(len(Q))]
        G = sorted(set(pf.graver_monomials(Q)) - set(z1),
                   key=lambda a: (sum(x * y for x, y in zip(l0, a)), sum(a), a))
        z2 = z1 | frozenset(G[:extra])
        I.seed_gkz(relations=rays, check_contained=False)
        for z in (z1, z2):
            for k in (2, 3):
                I.search_certified(k, z)
        res[label] = ([frozenset((m, int(v)) for m, v in g.terms.items()) for g in I.gens],
                      {k: sorted(I._table(k).piv) for k in (2, 3)},
                      [st.box_redundant for st in I.steps])
    assert res["existing"] == res["identity"]


@pytest.mark.normaliz
@pytest.mark.parametrize("name,chart", CASES)
def test_normaliz_geometry(name, chart):
    pytest.importorskip("PyNormaliz")
    Q, rays = case(name, chart)
    gens = {}
    for mode in ("fm", "normaliz", "both"):
        mm.set_geometry(mode)
        gens[mode] = run(Q, rays, method="multimodular", rows="identity")
    assert gens["fm"][1] == gens["normaliz"][1] == gens["both"][1]
    I, rng = gens["fm"][0], random.Random(5)
    for g in I.gens:
        for op in (g, false_variant(g, rng)):
            verdicts = []
            for mode in ("fm", "normaliz"):
                mm.set_geometry(mode)
                c = mm.certify_fast(op, Q, negative=I.negative)
                verdicts.append((c.ok, [(r.fixed, r.ok) for r in c.regions]))
            assert verdicts[0] == verdicts[1]


def same_class(x, y, W):
    """x - y in span(W) (the lattice is saturated, so this is x = y modulo it)."""
    rows = [list(map(Fraction, w)) for w in W] + [[Fraction(a - b) for a, b in zip(x, y)]]
    r = 0
    for c in range(len(x)):
        piv = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                f = rows[i][c] / rows[r][c]
                rows[i] = [u - f * v for u, v in zip(rows[i], rows[r])]
        r += 1
    return r == len(W)


@pytest.mark.normaliz
def test_normaliz_regions_agree_with_fourier_motzkin_on_thin5():
    PyNormaliz = pytest.importorskip("PyNormaliz")
    ex = EXAMPLES["THIN5"]
    Q, rays = ex.get("mum_charges", ex["charges"]), ex["mori_rays"]
    I = pf.PFIdeal.from_charges(Q, mori_rays=rays)
    A = sorted(frozenset(pf.graver_monomials(Q)) | I.mori_monomials(rays))
    h, neg = len(Q), {0}
    pos = [j for j in range(len(Q[0])) if j not in neg]
    lcols = [[Q[a][j] for a in range(h)] for j in range(len(Q[0]))]
    amax = [max(a[i] for a in A) for i in range(h)]

    def ineqs_of(fixed):
        Ap = [a for a in A if all(a[i] <= v for i, v in fixed.items())]
        smin = {j: min(sum(x * y for x, y in zip(lcols[j], a)) for a in Ap) for j in pos}
        free = [i for i in range(h) if i not in fixed]
        out = [([Fraction(int(q == t)) for q in range(len(free))], Fraction(-amax[i]))
               for t, i in enumerate(free)]
        for j in pos:
            const = sum(lcols[j][i] * v for i, v in fixed.items()) - smin[j]
            out.append(([Fraction(lcols[j][i]) for i in free], Fraction(const)))
        return out, len(free)

    n, bad = 0, []
    for r in range(h):
        for B in itertools.combinations(range(h), r):
            for c in itertools.product(*(range(amax[i]) for i in B)):
                fixed = dict(zip(B, c))
                ineqs, k = ineqs_of(fixed)
                geo = mm._coset_geometry_fm(ineqs, k)
                M = []
                for a, cst in ineqs:
                    den = lcm(*[x.denominator for x in a], cst.denominator)
                    M.append([int(x * den) for x in a] + [int(cst * den)])
                C = PyNormaliz.Cone(inhom_inequalities=M)
                gens = [g[:k] for g in C.ModuleGenerators()]
                rr = C.RecessionRank() if gens else None
                if geo is None or not gens:
                    ok = (geo is None or (geo[0] < k and not geo[2])) and not gens
                elif geo[0] == k:
                    ok = rr == k
                else:
                    classes = []
                    for g in gens:
                        if not any(same_class(g, x, geo[1] or []) for x in classes):
                            classes.append(g)
                    ok = rr == geo[0] and len(classes) == len(geo[2])
                n += 1
                if not ok:
                    bad.append(fixed)
    assert n > 0 and not bad, f"{len(bad)} of {n} regions differ, e.g. {bad[:3]}"


# ---- r3.8c: the identity rows with numpy, the heap in _reduce_mod, the cached keys ----------

def _system(name, chart, extra, order, drop=0.0):
    ex = EXAMPLES[name]
    Q, rays = ex[chart], ex["mori_rays"]
    I = PFIdeal.from_charges(Q, mori_rays=rays, method="multimodular", rows="identity")
    z1 = I.mori_monomials(rays)
    l0 = [-Q[a][0] for a in range(len(Q))]
    G = sorted(set(pf.graver_monomials(Q)) - set(z1),
               key=lambda a: (sum(x * y for x, y in zip(l0, a)), sum(a), a))
    cols = sorted(pf.Ansatz(I.h, order, z1 | frozenset(G[:extra])).monomials(),
                  key=I.term_order.key)
    if drop:                     # as if the gauge had taken these: terms with some columns only
        rng = random.Random(11)
        cols = [c for c in cols if rng.random() >= drop]
    return mm._System(I, cols, "identity")


@pytest.mark.parametrize("name,chart,extra,order", [
    ("OCTIC", "charges", 30, 3), ("P1FOUR", "charges", 20, 2),
    pytest.param("FIVE_RAY", "mum_charges", 25, 2, marks=pytest.mark.slow),
    pytest.param("THIN5", "charges", 25, 2, marks=pytest.mark.slow)])
def test_numpy_rows_are_the_rows(name, chart, extra, order, monkeypatch):
    """Entry for entry the rows of _identity_row: every region (a few points from each
    source, and a big batch from the largest), the default 61-bit primes (2^61 - 1 and
    primes below it), 31- and 26-bit primes; a 50-bit prime falls back to _identity_row.
    Both ways of making them with numpy -- a region's terms at once (r3.10d; also in chunks
    of a few terms) and one term at a time (r3.8c) -- and with terms that have only some of
    their columns (as after the gauge took the others)."""
    pytest.importorskip("numpy")
    primes = mm.default_primes(40)[:2] + [mm.default_primes(40)[39], (1 << 31) - 1, 67108859]
    assert all(mm._np_ops(q) is not None for q in primes)
    assert mm._np_ops(1125899906842597) is None                     # 50 bits: not numpy's
    chunk = mm._NP_CHUNK
    for drop in (0.0, 0.3):
        S = _system(name, chart, extra, order, drop)
        rng = random.Random(5)
        labels = [lab for src in S.sources for lab in src.sample(3, rng)]
        regs = S.spec["regions"]
        big = max((s for s in S.sources if not s.finite), key=lambda s: len(regs[s.ri][0]))
        labels += big.sample(64, rng)
        rng.shuffle(labels)
        spec_py, spec_np = dict(S.spec, numpy_rows=False), dict(S.spec, numpy_rows=True)
        for threshold in (mm._NP_MIN_ROWS, 0):                        # 0: numpy for every region
            monkeypatch.setattr(mm, "_NP_MIN_ROWS", threshold)
            for by_region, size in ((True, chunk), (True, 64), (False, chunk)):
                monkeypatch.setattr(mm, "_NP_BY_REGION", by_region)
                monkeypatch.setattr(mm, "_NP_CHUNK", size)
                for q in primes + [1125899906842597]:
                    assert mm._eval_rows(spec_np, labels, q) == mm._eval_rows(spec_py, labels, q), \
                        (q, threshold, by_region, size, drop)


def test_numpy_mulmod_edges():
    """x y mod p at the edges of the 128-bit product (residues near p, near 2^32 and 2^61)."""
    np = pytest.importorskip("numpy")
    for p in [mm.default_primes(1)[0], mm.default_primes(64)[63], (1 << 31) - 1]:
        _, mul, add, sub = mm._np_ops(p)
        vals = sorted({v % p for v in (0, 1, 2, p - 1, p - 2, (1 << 32) - 1, 1 << 32,
                                       (1 << 32) + 1, p // 2, 1 << 60, (1 << 61) - 2,
                                       3 * ((1 << 59) // 3))})     # residues only
        X = np.array([x for x in vals for _ in vals], dtype=np.uint64)
        Y = np.array([y for _ in vals for y in vals], dtype=np.uint64)
        pairs = [(x, y) for x in vals for y in vals]
        assert mul(X, Y).tolist() == [x * y % p for x, y in pairs]
        assert add(X, Y).tolist() == [(x + y) % p for x, y in pairs]
        assert sub(X, Y).tolist() == [(x - y) % p for x, y in pairs]


def _reduce_mod_plain(t, piv, key, p):
    """_reduce_mod before r3.8c: max(t, key=key) at every step."""
    t = {m: int(v) % p for m, v in t.items()}
    t = {m: v for m, v in t.items() if v}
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


@pytest.mark.parametrize("p", [97, int(pf._P61)])
def test_heap_reduction_is_the_plain_one(p):
    """The same remainders, with the same entries in the same order, as the plain loop --
    also when the rows cancel monomials and bring them back (p = 97 makes that common)."""
    rng = random.Random(p)
    to = pf.TermOrder(3)
    monos = [((a, b, c), (d, e, f)) for a in range(3) for b in range(2) for c in range(2)
             for d in range(3) for e in range(3) for f in range(2) if d + e + f <= 3]
    for trial in range(40):
        rows = [{m: rng.randrange(1, p) for m in rng.sample(monos, rng.randrange(1, 30))}
                for _ in range(rng.randrange(5, 40))]
        piv_a, piv_b = {}, {}
        for r in rows:
            a = _reduce_mod_plain(r, piv_a, to.key, p)
            b = mm._reduce_mod(r, piv_b, to.key, p)
            assert a == b and (a is None or list(a.items()) == list(b.items()))
            if a is not None:
                piv_a[max(a, key=to.key)] = a
                piv_b[max(b, key=to.key)] = b
        assert piv_a == piv_b
        key2 = lambda m: to.key(m)          # not a TermOrder's key method: the plain loop
        for r in rows[:5]:
            assert mm._reduce_mod(r, piv_a, key2, p) == _reduce_mod_plain(r, piv_a, to.key, p)
    # a key with ties (no TermOrder's has any): the plain loop's tie-break, entry order and all
    tie = lambda m: ((sum(m[1]),), (0,))                                  # noqa: E731
    t = {((1, 0), (1, 0)): 2, ((0, 1), (0, 1)): 3}
    piv = {((1, 0), (1, 0)): {((1, 0), (1, 0)): 1, ((0, 1), (0, 1)): 5}}
    a, b = _reduce_mod_plain(dict(t), piv, tie, p), mm._reduce_mod(dict(t), piv, tie, p)
    assert a == b and (a is None or list(a.items()) == list(b.items()))
    assert mm._neg_key_of(to.theta_key) is None and mm._neg_key_of(to.key) == to.neg_key


def test_cached_keys():
    import pickle
    to = pf.TermOrder(4, theta="grlex", z="lex", priority=(2, 0, 3, 1))
    ref = pf.TermOrder(4, theta="grlex", z="lex", priority=(2, 0, 3, 1))
    ref._kc = type("NoCache", (dict,), {"get": lambda self, k: None,
                                        "__setitem__": lambda self, k, v: None})()
    rng = random.Random(1)
    monos = [(tuple(rng.randrange(4) for _ in range(4)), tuple(rng.randrange(3) for _ in range(4)))
             for _ in range(500)]
    for m in monos + monos:
        assert to.key(m) == ref.key(m)
        nk = to.neg_key(m)
        assert nk == tuple(tuple(-x for x in part) for part in to.key(m))
    assert sorted(monos, key=to.key) == sorted(monos, key=to.neg_key, reverse=True)
    assert to.key(([1, 0, 0, 0], [0, 1, 0, 0])) == to.key(((1, 0, 0, 0), (0, 1, 0, 0)))  # lists too
    to2 = pickle.loads(pickle.dumps(to))
    assert to2 == to and to2._kc == {} and to2.key(monos[0]) == to.key(monos[0])
    small = pf.TermOrder(2)
    small._CACHE_MAX = 3                                   # the cache is bounded
    for a in range(10):
        small.key(((a, 0), (0, a)))
    assert len(small._kc) <= 3


# ---- r3.8c.3: _accept's echelon form mod the second prime, built once per call ------------

def _accept_products(I, g, V):
    """The products z^c theta^d g inside V, as _accept forms them."""
    for d in V.theta_exponents():
        if not I._product_fits(g, (0,) * V.h, d, V):
            continue
        Td = g.theta_power_mul(d)
        for c in V.z_exponents():
            if I._product_fits(g, c, d, V):
                yield Td.z_mul(c)


def _accept_by_rebuilding(I, new, V, T):
    """_accept's choice as it was until r3.8c.2, rebuilding the echelon form mod the second
    prime for every operator that reduced to 0 mod the first: the reference for r3.8c.3.
    It only decides; neither I nor T changes."""
    key, p, q = I.term_order.key, T.p, I.mm.prime(1)
    piv, kept, dropped, prods = dict(T.piv), [], [], []
    for g in sorted(new, key=lambda g: key(g.leading_monomial)):
        if kept and mm._reduce_mod(g._t, piv, key, p) is None:
            pq = mm._echelon_mod([r for r, _, _ in T.rows] + prods, key, q)
            if mm._reduce_mod(g._t, pq, key, q) is None:
                dropped.append(g)
                continue
        kept.append(g)
        for t in _accept_products(I, g, V):
            prods.append(t._t)
            mm._echelon_mod([t._t], key, p, piv)
    return kept, dropped


def test_accept_builds_the_second_prime_echelon_once(monkeypatch):
    """r3.8c.3: _accept keeps and drops exactly the operators that rebuilding the echelon form
    mod the second prime for every candidate did, and builds that form once per call.  On the
    octic, in the box of order <= 3 and z-degree <= 3: L1 is accepted first, so that its
    products fill the gauge table; then a batch of L2, its products, L1's products and random
    combinations of them, most of it redundant inside the box -- the situation of the c3 = 4
    classes, whose order-3 null spaces return many products of their own new operators."""
    import time
    from toricpf.examples import operators
    from toricpf.ideal import Ansatz, SearchStep
    ex = EXAMPLES["OCTIC"]
    L1, L2 = operators("OCTIC")
    I = PFIdeal.from_charges(ex["mum_charges"], mori_rays=ex["mori_rays"],
                             method="multimodular", rows="identity")
    V = Ansatz(I.h, 3, 3)
    T = I._table(V.order)
    T.extend(I, V)
    assert I._accept([L1], V, T, SearchStep(V.order, V.zdeg, 0, 0, 0), True,
                     time.perf_counter(), False) == [L1]
    p1, p2 = list(_accept_products(I, L1, V)), list(_accept_products(I, L2, V))
    rng = random.Random(3)

    def combo(x, y):
        a, b = rng.randrange(1, 9), rng.randrange(-9, 9) or 1
        t = {m: a * x._t.get(m, 0) + b * y._t.get(m, 0) for m in set(x._t) | set(y._t)}
        return PFOperator({m: v for m, v in t.items() if v}, h=I.h)

    batch = ([L2] + p2[1:] + p1 + [combo(rng.choice(p1), rng.choice(p1)) for _ in range(6)]
             + [combo(rng.choice(p2), rng.choice(p1)) for _ in range(6)])
    calls, real = [], mm._echelon_mod

    def counting(rows, key, p, piv=None):
        if piv is None:                                   # a fresh echelon form: a rebuild
            calls.append(len(rows))
        return real(rows, key, p, piv)

    monkeypatch.setattr(mm, "_echelon_mod", counting)
    ref_kept, ref_dropped = _accept_by_rebuilding(I, batch, V, T)
    rebuilds_before = len(calls)
    calls.clear()
    step = SearchStep(V.order, V.zdeg, 0, 0, 0)
    kept = I._accept(batch, V, T, step, True, time.perf_counter(), False)
    assert [id(g) for g in kept] == [id(g) for g in ref_kept] and kept
    assert step.box_redundant == len(ref_dropped) >= 20
    assert rebuilds_before == len(ref_dropped) and len(calls) == 1


def test_second_prime_echelon_takes_flint_integers():
    """The rows _accept puts into its echelon forms carry the operators' coefficients, which
    python-flint gives as fmpz (neither int nor numbers.Rational): _echelon_mod and
    _reduce_mod read them with int(), so a flint-like integer gives the same pivots."""
    rng = random.Random(5)
    to, q = pf.TermOrder(2), int(mm.default_primes(2)[1])
    monos = [((a, b), (c, d)) for a in range(3) for b in range(3) for c in range(3) for d in range(3)]
    rows = [{m: rng.randrange(-50, 50) or 1 for m in rng.sample(monos, 6)} for _ in range(12)]
    flint = [{m: _FlintLikeInt(v) for m, v in r.items()} for r in rows]
    a, b = mm._echelon_mod(rows, to.key, q), mm._echelon_mod(flint, to.key, q)
    assert a == b and a
    assert all(mm._reduce_mod(r, b, to.key, q) is None for r in flint)


# ---- r3.8c: forced factors (Lemma 'forced' of pf_algorithm.tex) ----------------------------

def _rational(v):
    """A coefficient as a Fraction.  python-flint's fmpz and fmpq are not numbers.Rational, so
    Fraction(v) raises TypeError on them; the sandbox's FLINT stand-in derives fmpz from int (and
    fmpq from Fraction), which hid this until the tests ran with python-flint (r3.8c.1).  str()
    reads all of them exactly."""
    return Fraction(str(v))


class _FlintLikeInt:
    """An exact integer that, like python-flint's fmpz, is neither an int nor a numbers.Rational
    (the stand-in's fmpz is an int, so it cannot show the difference)."""

    def __init__(self, n):
        self.n = int(n)

    def __int__(self):
        return self.n

    __index__ = __int__

    def __str__(self):
        return str(self.n)

    __repr__ = __str__


def _divides(P, lam, mu, a):
    """Exactly: does lam(theta + a)^mu divide P(theta)?  P = {theta exponent: coefficient},
    lam = (c, t) for c . N - t.  Substitute theta_i = (u - rest) / c_i for an i with c_i != 0
    and read the lowest power of u."""
    c, t = lam
    h = len(c)
    i = next(k for k in range(h) if c[k])
    const = Fraction(sum(c[k] * a[k] for k in range(h)) - t)   # lam(theta + a) = c.theta + const
    # theta_i = (u - const - sum_{k != i} c_k theta_k) / c_i, as a polynomial {(u, others): coef}
    sub = {(1,) + (0,) * (h - 1): Fraction(1, c[i])}
    if const:
        sub[(0,) * h] = -const / c[i]
    for k in range(h):
        if k != i and c[k]:
            e = [0] * h
            e[1 + k - (k > i)] = 1
            sub[tuple(e)] = Fraction(-c[k], c[i])

    def mul(A, B):
        C = {}
        for x, u in A.items():
            for y, v in B.items():
                z = tuple(p + q for p, q in zip(x, y))
                C[z] = C.get(z, 0) + u * v
        return {z: v for z, v in C.items() if v}
    total = {}
    for b, v in P.items():
        term = {(0,) * h: _rational(v)}
        for _ in range(b[i]):
            term = mul(term, sub)
        rest = [0] * h
        for k in range(h):
            if k != i:
                rest[1 + k - (k > i)] = b[k]
        term = mul(term, {tuple(rest): Fraction(1)})
        for z, w in term.items():
            total[z] = total.get(z, 0) + w
    return all(z[0] >= mu for z, w in total.items() if w)


@pytest.mark.parametrize("name", ["OCTIC", "P1FOUR"])
def test_forced_factors_divide_every_operator(name):
    """Every operator the solver finds is its own core, and each z-coefficient is divisible
    by the factors forced on its support (in the ledgers: 9467 basis operators, 30883 forced
    factors, 31 Oct 2026); a box operator's two terms are forced to at most its order."""
    from toricpf.driver import solve
    ex = EXAMPLES[name]
    Q, rays = ex.get("mum_charges") or ex["charges"], ex["mori_rays"]
    I = solve(charges=Q, mori_rays=rays, verbose=False, method="multimodular", rows="identity")
    ops = list(I.setup["cz"]["basis"]) + [g for g in I.gens if g.order <= 4]
    nforced = 0
    for g in ops:
        by = g.by_z()
        core, f = pf.support_core(Q, set(by), g.order)
        assert core == frozenset(by), g
        for a, facs in f.items():
            for lam, mu in facs.items():
                nforced += 1
                assert _divides(by[a], lam, mu, a), (g, a, lam, mu)
    assert nforced > 0
    box = pf.box_operator(Q, rays[0])
    f = pf.forced_factors(Q, set(box.by_z()))
    assert all(sum(v.values()) <= box.order for v in f.values())


@pytest.mark.parametrize("name,forced", [("QUINTIC", 5), ("OCTIC", 8), ("X30", 40), ("H5", 34),
                                         ("THIN5", 29), ("P5_33", 3)])
def test_forced_factors_of_the_stored_operators(name, forced):
    """The literature's operators of the stored models (in the chart of their charge rows; the
    octic's in mum_charges): their own cores, every forced factor dividing -- the quintic's
    theta^4 and (5 theta + 1)...(5 theta + 4), and the complete intersection P5_33 with two
    equation columns.  In the wrong chart the lemma's conclusions fail (the octic in its
    other chart), so the check is not vacuous."""
    from toricpf.examples import operators
    ex = EXAMPLES[name]
    Q = ex["mum_charges"] if name == "OCTIC" else ex["charges"]
    neg = tuple(ex.get("negative") or (0,))
    n = 0
    for g in operators(name):
        by = g.by_z()
        core, f = pf.support_core(Q, set(by), g.order, neg)
        assert core == frozenset(by), g
        for a, facs in f.items():
            for lam, mu in facs.items():
                n += 1
                assert _divides(by[a], lam, mu, a), (g, a, lam, mu)
    assert n == forced
    if name == "OCTIC":                          # the other chart: some factors do not divide
        wrong = [(g, a, lam, mu) for g in operators(name)
                 for a, facs in pf.forced_factors(ex["charges"], set(g.by_z())).items()
                 for lam, mu in facs.items() if not _divides(g.by_z()[a], lam, mu, a)]
        assert wrong


def test_divides_takes_flint_integers():
    """The forced-factor checks read the coefficients python-flint gives them: fmpz, which
    Fraction() refuses (8 failures with real python-flint, 31 Oct; a pure-Python stand-in's fmpz is an int).
    _divides on the octic's operators with flint-like coefficients agrees with plain integers."""
    with pytest.raises(TypeError):
        Fraction(_FlintLikeInt(-4))
    from toricpf.examples import operators
    Q = EXAMPLES["OCTIC"]["mum_charges"]
    n = 0
    for g in operators("OCTIC"):
        by = g.by_z()
        _, f = pf.support_core(Q, set(by), g.order)
        for a, facs in f.items():
            P = {b: int(v) for b, v in by[a].items()}
            Pz = {b: _FlintLikeInt(v) for b, v in P.items()}
            for lam, mu in facs.items():
                n += 1
                assert _divides(Pz, lam, mu, a) is _divides(P, lam, mu, a) is True
                assert _divides(Pz, lam, mu + 1, a) == _divides(P, lam, mu + 1, a)
    assert n == 8


def test_support_core_of_the_octic_pair():
    """Z = {1, z1} on the octic: the box operator of l1 has order 4, but theta1 cancels from
    it (the coincidence 4 theta1 + 4 = 4 (theta1 + 1)), leaving L1 = theta1^2 (theta1 -
    2 theta2) - 4 z1 (4 theta1 + 1)(4 theta1 + 2)(4 theta1 + 3) of order 3.  The forced
    factors are exactly its two coefficients: theta1^2 (theta1 - 2 theta2) at z^0, the three
    linear factors at z1 -- forced degree 3 on each, so no operator of order 2 has a support
    inside Z (empty core) and the pair is its own core at order 3."""
    Q = EXAMPLES["OCTIC"]["charges"]
    Z = {(0, 0), (1, 0)}
    core2, _ = pf.support_core(Q, Z, 2)
    core3, f3 = pf.support_core(Q, Z, 3)
    assert core2 == frozenset() and core3 == frozenset(Z)
    assert f3[(0, 0)] == {((1, 0), 0): 2, ((1, -2), 0): 1}
    assert f3[(1, 0)] == {((4, 0), 3): 1, ((2, 0), 1): 1, ((4, 0), 1): 1}
    assert pf.forced_factors(Q, [(0, 0), (0, 0), (1, 0)]) == pf.forced_factors(Q, Z)   # repeats


# ---- r3.9: region checks by value --------------------------------------------------------

# An order-2 operator of the h11 = 5 class 98e32f910967 (its ledger record, 129 terms) in its
# MUM chart: its certificate has 39 one-dimensional cosets in four free coordinates, the
# regions r3.9 checks by evaluating Phi instead of expanding it.
H5_CHARGES = [[0, 0, 0, 1, -1, -1, 1, 0, 1, -1], [-3, 1, 1, 0, -2, 0, 3, -3, 0, 3],
              [0, 0, 0, 0, 1, 1, -1, 1, -1, -1], [-1, 0, 0, 0, -2, 0, 2, -1, 1, 1],
              [-1, 0, 0, 0, 1, 0, -1, 0, 0, 1]]
H5_OP = ("-(-6*θ0*θ2 - 8*θ0*θ3 + 9*θ0*θ4 + 18*θ1*θ2 + 18*θ1*θ4 - 6*θ2^2 + 2*θ2*θ3 + 18*θ3*θ4"
         " - 9*θ4^2) - 9*z4*(θ2 + θ4 + 1)*(θ0 + 3*θ1 - θ2 + 2*θ3 - θ4) - 6*z0*z2*(4*θ2 + 4*θ3"
         " - 5*θ4 + 2)*(θ0 - 3*θ1 + θ2 - θ3 - θ4) + 4*z2*z3*(θ2 + θ4 + 1)*(θ0 + 2*θ1 - θ2"
         " + 2*θ3 - θ4) + 18*z0*z2*z4*(2*θ2 + 1)*(θ0 + 3*θ1 - θ2 + 2*θ3 - θ4) + 2*z2^2*z3*(3*θ0*θ3"
         " - 8*θ0*θ4 - 9*θ1*θ3 - θ2*θ3 + 8*θ2*θ4 - θ3^2 - 7*θ3*θ4) + z2*z3*z4*(39*θ1*θ2"
         " - 48*θ1*θ3 + 84*θ1*θ4 + 75*θ1 - 8*θ2^2 + 29*θ2*θ3 - 18*θ2*θ4 - 10*θ2 - 16*θ3^2"
         " + 28*θ3*θ4 + 25*θ3 + 5*θ4^2 + 15*θ4 + 10) - 9*z2^2*z3*z4*θ3*(θ0 + 3*θ1 - θ2 + 2*θ3"
         " - θ4) - 2*z0*z2^2*z3*z4*(12*θ0*θ3 - 15*θ0*θ4 - 15*θ0 + 78*θ1*θ2 - 84*θ1*θ3"
         " + 114*θ1*θ4 + 159*θ1 - 16*θ2^2 + 46*θ2*θ3 - 5*θ2*θ4 - 13*θ2 - 28*θ3^2 + 10*θ3*θ4"
         " + 41*θ3 + 38*θ4^2 + 68*θ4 + 30) - 4*z2^3*z3^2*(2*θ2 - θ3 + 1)*(θ0 + 2*θ1 - θ2 + 2*θ3"
         " - θ4) - z2^3*z3^2*z4*(3*θ3 - 7*θ4 - 4)*(3*θ1 + θ3 + θ4 + 1)")


def _random_poly(rng, k, deg, nterms):
    t = {}
    for _ in range(nterms):
        e = [0] * k
        for _ in range(rng.randrange(deg + 1)):
            e[rng.randrange(k)] += 1
        t[tuple(e)] = t.get(tuple(e), 0) + rng.randrange(-50, 51)
    return pf._Poly(k, t)


def test_vanishes_on_matches_compose(monkeypatch):
    """_Poly.vanishes_on gives compose(...).is_zero()'s answer, on polynomials that vanish on
    the coset (a factor that is zero there) and on polynomials that do not, with the grid
    and with the composition."""
    rng = random.Random(3)
    seen = set()
    for trial in range(60):
        k, d = rng.choice([(2, 1), (3, 1), (4, 1), (3, 2), (4, 2)])
        base = [rng.randrange(-5, 6) for _ in range(k)]
        W = [[rng.randrange(-3, 4) for _ in range(k)] for _ in range(d)]
        P = _random_poly(rng, k, rng.randrange(1, 5), rng.randrange(1, 12))
        if trial % 2:
            # a linear form zero on base + span(W): a vector orthogonal to every W[s]
            perp = [list(v) for v in pf._null_vectors([[Fraction(x) for x in w] for w in W], k)]
            if not perp:
                continue
            ell = perp[0]
            c0 = -sum(x * y for x, y in zip(ell, base))
            P = P * pf._Poly.linear(k, ell, c0)
        forms = [pf._Poly.linear(d, [W[s][i] for s in range(d)], base[i]) for i in range(k)]
        want = P.compose(forms).is_zero()
        assert P.vanishes_on(base, W) == want
        with monkeypatch.context() as m:
            m.setattr(pf, "_GRID_MAX", 0)                  # the composition
            assert P.vanishes_on(base, W) == want
        seen.add(want)
    assert seen == {True, False}


@pytest.mark.parametrize("name,chart", CASES + [pytest.param("H5", None, id="H5-98e32f910967")])
def test_certificates_by_value_match_expansion(name, chart, monkeypatch):
    """r3.9's region checks by value give the certificates of the expanded Phi (the code
    before r3.9: every Phi expanded, cosets checked by composition), region by region, on
    every generator and on a false variant of each (failed checks, witnesses)."""
    if name == "H5":
        Q, neg = H5_CHARGES, [0]
        ops = [PFOperator.from_string(H5_OP, 5, index_base=0, theta="θ")]
    else:
        Q, rays = case(name, chart)
        I, _ = run(Q, rays, method="multimodular", rows="identity")
        Q, neg, ops = Q, I.negative, list(I.gens)
    mm.set_geometry("fm")
    rng = random.Random(7)
    checked = 0
    for g in ops:
        for op in (g, false_variant(g, rng)):
            new = mm.certify_fast(op, Q, negative=neg)
            with monkeypatch.context() as m:
                m.setattr(mm, "_EVALUATE", False)
                m.setattr(pf, "_GRID_MAX", 0)
                old = mm.certify_fast(op, Q, negative=neg)
            assert cert_key(new) == cert_key(old)
            if op is g:
                checked += sum(r.cosets for r in new.regions
                               if 0 < r.dim_V < len(Q) - len(r.fixed))
    if name == "H5":
        assert checked == 39                              # one-dimensional cosets, checked by value


# ---- r3.9: batch ranks mod p by FLINT ----------------------------------------------------

def test_rank_of_matches_rank_mod():
    """PFIdeal._rank_of (one nmod_mat) gives _rank_mod's rank: on random sparse vectors with
    dependencies built in, and on the theta-multiples the rank bound and the counts use."""
    rng = random.Random(11)
    p = int(pf._P61)
    for trial in range(40):
        keys = [tuple(rng.randrange(4) for _ in range(3)) for _ in range(rng.randrange(1, 15))]
        base = [{m: rng.randrange(p) for m in rng.sample(keys, rng.randrange(1, len(keys) + 1))}
                for _ in range(rng.randrange(0, 8))]
        vecs = list(base)
        for _ in range(rng.randrange(0, 6)):             # combinations of earlier vectors
            if not base:
                break
            v = {}
            for u in rng.sample(base, rng.randrange(1, len(base) + 1)):
                c = rng.randrange(1, p)
                for m, x in u.items():
                    v[m] = (v.get(m, 0) + c * x) % p
            vecs.append({m: x for m, x in v.items() if x})
        vecs.append({})
        rng.shuffle(vecs)
        assert PFIdeal._rank_of(vecs, p) == PFIdeal._rank_mod(vecs, p)[0]
    Q, rays = case("OCTIC", "charges")
    I, _ = run(Q, rays, method="multimodular", rows="identity")
    point = I._random_points(I.h, 1, 1)[0]
    for K in (2, 3, 4):
        vecs = [v for _, _, v in I._cz_vectors(list(I.gens), K, point, p)]
        assert PFIdeal._rank_of(vecs, p) == PFIdeal._rank_mod(vecs, p)[0]


# ---- r3.9: a reconstruction confirmed by a product ----------------------------------------

@pytest.mark.parametrize("name,chart", CASES)
def test_confirm_by_product_gives_the_same_generators(name, chart):
    """MMConfig(confirm="product") -- the default since r3.10c -- confirms a reconstruction by
    S_q X = 0 mod q instead of q's canonical form: the same generators as confirm="canonical",
    and the product path was taken."""
    Q, rays = case(name, chart)
    _, ref = run(Q, rays, method="multimodular", rows="identity", confirm="canonical")
    I, gens = run(Q, rays, method="multimodular", rows="identity")          # the default
    assert I.mm.confirm == "product"
    assert gens == ref
    if any(st.get("kernel") for st in I.mm.history):      # something was reconstructed
        assert I.mm.total.get("confirmed by product", 0) >= 1
    for kw in (dict(prime_bits=31), dict(prime_bits=26)):          # more primes, CRT
        assert run(Q, rays, method="multimodular", rows="identity", **kw)[1] == ref, kw


def test_confirm_by_product_rejects_a_wrong_reconstruction(monkeypatch):
    """A reconstruction that is wrong (one entry changed) fails S_q X = 0 mod q, and the
    reconstruction goes on as before to the right kernel."""
    Q, rays = case("OCTIC", "charges")
    _, ref = run(Q, rays, method="multimodular", rows="identity", confirm="canonical")
    orig, spoiled, rejected = mm._reconstruct_rows, [], []

    def spoil(good):
        X = orig(good)
        if X is not None and not spoiled and any(x for x in X[0]):
            j = next(i for i, x in enumerate(X[0]) if x)
            X[0][j] += 1
            spoiled.append(True)
        return X
    orig_confirm = mm._System._product_confirms

    def confirm(self, X, labels, q):
        ok = orig_confirm(self, X, labels, q)
        if not ok:
            rejected.append(q)
        return ok
    monkeypatch.setattr(mm, "_reconstruct_rows", spoil)
    monkeypatch.setattr(mm._System, "_product_confirms", confirm)
    _, gens = run(Q, rays, method="multimodular", rows="identity", confirm="product")
    assert spoiled and rejected
    assert gens == ref


def test_confirm_must_be_known():
    with pytest.raises(ValueError):
        mm.MMConfig(confirm="maybe")


def test_confirm_by_product_is_the_default():
    """r3.10c, after r3.9's 200-class check (the same answer and presentation in all 200
    classes): the product is the default everywhere a backend is set up, 'canonical' stays
    available, and the repr names the setting only when it is not the default."""
    assert mm.MMConfig().confirm == "product" and mm._SETTINGS["confirm"] == "product"
    assert inspect.signature(mm.enable).parameters["confirm"].default == "product"
    assert "confirm" not in repr(mm.MMConfig())
    assert "confirm='canonical'" in repr(mm.MMConfig(confirm="canonical"))
    Q, rays = case("OCTIC", "charges")
    I = PFIdeal.from_charges(Q, mori_rays=rays, method="multimodular", rows="identity")
    assert I.mm.confirm == "product"


# ---- r3.10: incremental elimination across rungs ------------------------------------------

def _random_rows(n, kdim, p, count, seed):
    """`count` random rows of an n-column system whose kernel has dimension kdim."""
    rng = random.Random(seed)
    base = [[rng.randrange(p) for _ in range(n)] for _ in range(n - kdim)]
    out = []
    for _ in range(count):
        c = [rng.randrange(p) for _ in range(n - kdim)]
        out.append([sum(ci * b[j] for ci, b in zip(c, base)) % p for j in range(n)])
    return out


@pytest.mark.parametrize("seed", range(4))
def test_replay_tracker_extends_like_a_fresh_elimination(seed):
    """_ReplayTracker: rows kept on the first 40 columns, extended twice (to 55, then 70) by
    replaying how its echelon form was formed, more rows after each -- the same rank and the
    same kernel as one _Tracker fed every row on all 70 columns.  Steps of 7 rows, so that
    blocks are cleared many times and some batches keep only part of their rows."""
    p, (n1, n2, n3), kdim = 1000003, (40, 55, 70), 5
    rows = _random_rows(n3, kdim, p, 120, seed)
    fresh = mm._Tracker(n3, p, step=7, seed=seed)
    fresh.add(rows, list(range(120)))
    inc = mm._ReplayTracker(n1, p, step=7, seed=seed)
    kept = []

    def feed(lo, hi, width):
        flags = inc.add([r[:width] for r in rows[lo:hi]], list(range(lo, hi)))
        kept.extend(r for r, k in zip(rows[lo:hi], flags) if k)

    feed(0, 30, n1)
    assert inc.hist and not any(h[4] for h in inc.hist)   # C is inverted only when needed
    inc.extend([r[n1:n2] for r in kept], n2 - n1)
    assert all(h[4] for h in inc.hist)
    feed(30, 60, n2)
    inc.extend([r[n2:n3] for r in kept], n3 - n2)
    feed(60, 120, n3)
    assert inc.rank == fresh.rank == n3 - kdim
    assert (mm._canonical_from_kernel(inc.kernel(), list(range(n3)), p)
            == mm._canonical_from_kernel(fresh.kernel(), list(range(n3)), p))
    assert inc.words() >= inc.rank * n3 and len(inc.wit) == inc.rank


def test_hstack_both_ways(monkeypatch):
    """[E | X] through the entries as they come (r3.10b) and through Python ints: the same."""
    p, rng = 1000003, random.Random(3)
    E = mm.nmod_mat(3, 4, [rng.randrange(p) for _ in range(12)], p)
    X = mm.nmod_mat(3, 2, [rng.randrange(p) for _ in range(6)], p)
    want = [[int(E[i, j]) for j in range(4)] + [int(X[i, j]) for j in range(2)] for i in range(3)]
    for back in (True, False):
        monkeypatch.setattr(mm, "_NMOD_BACK", back)
        H = mm._hstack(E, X, 3, 4, 2, p)
        assert [[int(H[i, j]) for j in range(6)] for i in range(3)] == want, back


def test_replay_tracker_edges():
    """Columns added before any row is kept; a row whose new entries are given; a wrong width."""
    p = 1000003
    tr = mm._ReplayTracker(3, p)
    tr.extend([], 2)
    assert tr.d == 5 and len(tr.kernel()) == 5
    assert tr.add([[1, 0, 0, 0, 2]], ["a"]) == [True]
    assert tr.wit == [[(0, 1), (4, 2)]]
    tr.extend([[3]], 1)
    K = tr.kernel()
    assert len(K) == 5 and all((v[0] + 2 * v[4] + 3 * v[5]) % p == 0 for v in K)
    with pytest.raises(ValueError):
        tr.extend([[1, 2]], 1)


def _box_rungs(Q, rays, Ds):
    """The Mori monomials and the boxes |a| <= D: amax grows from one to the next."""
    z1 = PFIdeal.from_charges(Q, mori_rays=rays).mori_monomials(rays)
    h = len(Q)
    return [z1 | frozenset(a for a in itertools.product(range(D + 1), repeat=h) if sum(a) <= D)
            for D in Ds]


def _graver_rungs(Q, rays, extras):
    """The Mori monomials and the first `extra` Graver monomials (test_two_rungs_gauge_table)."""
    z1 = PFIdeal.from_charges(Q, mori_rays=rays).mori_monomials(rays)
    l0 = [-Q[a][0] for a in range(len(Q))]
    G = sorted(set(pf.graver_monomials(Q)) - set(z1),
               key=lambda a: (sum(x * y for x, y in zip(l0, a)), sum(a), a))
    return [z1 | frozenset(G[:e]) for e in extras]


def run_rungs(Q, rays, zsets, orders=(2, 3), **kw):
    """search_certified on every box at order 2, then on every box at order 3 -- the ladder's
    order: once a higher order is searched, a lower one is not searched again.  Without
    `incremental` given: every null space from nothing (the reference; incremental
    elimination is the default since r3.10f)."""
    kw.setdefault("incremental", False)
    I = PFIdeal.from_charges(Q, mori_rays=rays, method="multimodular", rows="identity", **kw)
    I.seed_gkz(relations=rays, check_contained=False)
    for k in orders:
        for z in zsets:
            I.search_certified(k, z)
    return I, ([frozenset((m, int(v)) for m, v in g.terms.items()) for g in I.gens],
               {k: sorted(I._table(k).piv) for k in (2, 3)})


@pytest.mark.parametrize("name,chart,rungs,steps", [
    pytest.param("OCTIC", "charges", _box_rungs, (1, 2, 3, 4, 5), id="OCTIC-boxes"),
    pytest.param("FIVE_RAY", "mum_charges", _graver_rungs, (0, 4, 8, 12), id="FIVE_RAY",
                 marks=pytest.mark.slow)])
def test_incremental_gives_the_same_generators(name, chart, rungs, steps, recwarn):
    """Box after box at order 2, then at order 3: with incremental elimination every null
    space after the first of its order continues the one before -- its rows carried (some
    moved into regions with more coordinates fixed, as amax grows), rescaled, extended to the
    new columns, the newly gauged columns given unit rows -- and the generators and the gauge
    tables are the default path's; no witness disagrees."""
    Q, rays = case(name, chart)
    zs = rungs(Q, rays, steps)
    _, ref = run_rungs(Q, rays, zs)
    I, got = run_rungs(Q, rays, zs, incremental=True, incremental_step=1.0)
    assert got == ref
    hist = I.mm.history
    one = ["fresh"] + ["continued"] * (len(zs) - 1)
    assert [h["incremental"] for h in hist] == one + one
    assert sum(h["rows moved"] for h in hist if "rows moved" in h) > 0
    assert sum(h["unit rows"] for h in hist if "unit rows" in h) > 0
    assert I.mm.total["incremental continued"] == 2 * (len(zs) - 1)
    assert not [w for w in recwarn if "incremental" in str(w.message)]


def test_incremental_with_pools_and_product_confirmation(monkeypatch):
    """The unit rows' labels in worker processes (rows and canonical forms in a pool), and a
    reconstruction confirmed by a product over the tracker's columns."""
    Q, rays = case("OCTIC", "charges")
    zs = _box_rungs(Q, rays, (1, 2, 3))
    _, ref = run_rungs(Q, rays, zs)
    monkeypatch.setattr(mm, "_ROWS_PAR_ENTRIES", 0)
    for kw in (dict(workers=2, recon_batch=3, prime_bits=26), dict(confirm="product")):
        I = PFIdeal.from_charges(Q, mori_rays=rays, method="multimodular", rows="identity",
                                 incremental=True, incremental_step=1.0, **kw)
        I.mm.chunk = 1
        I.seed_gkz(relations=rays, check_contained=False)
        for k in (2, 3):
            for z in zs:
                I.search_certified(k, z)
        assert [frozenset((m, int(v)) for m, v in g.terms.items()) for g in I.gens] == ref[0], kw
        assert I.mm.total["incremental continued"] == 4, kw


def test_incremental_starts_afresh_when_it_must():
    """A smaller box, too many new columns (incremental_step), a gauged column back (a
    generator removed), a state over incremental_mb: each starts afresh, says why, and the
    generators stay the default path's."""
    Q, rays = case("OCTIC", "charges")
    zs = _box_rungs(Q, rays, (1, 2, 3, 4))
    I, _ = run_rungs(Q, rays, [zs[1], zs[0], zs[3]], orders=(2,), incremental=True)
    assert [h["incremental"] for h in I.mm.history] == [
        "fresh", "fresh (not a larger box)", "fresh (63 of 80 columns new)"]
    # the order-3 generator of the first box gauges a column of the second; without it the
    # column is back
    I = PFIdeal.from_charges(Q, mori_rays=rays, method="multimodular", rows="identity",
                             incremental=True, incremental_step=1.0)
    I.seed_gkz(relations=rays, check_contained=False)
    n0 = len(I.gens)
    new = I.search_certified(3, zs[0])
    I.search_certified(3, zs[1])
    assert new and I.mm.history[-1]["unit rows"] >= 1
    for g in new:
        I.remove(next(i for i, x in enumerate(I._gens) if x is g))
    assert len(I.gens) >= n0
    I.search_certified(3, zs[2])
    assert I.mm.history[-1]["incremental"] == "fresh (a gauged column is back)"
    # no state kept at all: every null space as on the default path (its tracker, no record)
    I, got = run_rungs(Q, rays, zs, incremental=True, incremental_step=1.0, incremental_mb=0)
    assert {h["incremental"] for h in I.mm.history} == {"fresh; not kept (incremental_mb)"}
    assert "_mm_incremental" not in I.__dict__ or not I._mm_incremental
    ref = run_rungs(Q, rays, zs)[1]
    assert got == ref
    # 2 d^2 words fit for the boxes of 17 and 33 columns, not for 54 and 80 (0.03 MB)
    I, got = run_rungs(Q, rays, zs, orders=(2,), incremental=True, incremental_step=1.0,
                       incremental_mb=0.03)
    assert [h["unknowns"] for h in I.mm.history] == [17, 33, 54, 80]
    assert [h["incremental"] for h in I.mm.history] == [
        "fresh", "continued", "fresh (over incremental_mb)", "fresh; not kept (incremental_mb)"]
    assert got[0] == run_rungs(Q, rays, zs, orders=(2,))[1][0]
    with pytest.raises(ValueError):
        mm.MMConfig(incremental_step=1.5)


def test_incremental_solve_matches_with_novelty_first(monkeypatch):
    """solve(incremental=True) on P1FOUR, one unit vector more per rung, with 10-bit primes:
    order 2 continues three times, the last time into a null space kept modulo p1 p2
    (novelty-first) -- and the basis, the presentation, the counts and the fingerprint are
    the default path's.  The state is gone from the returned ideal."""
    from toricpf.driver import solve
    qs, q = [], (1 << 10) - 1
    while len(qs) < 64:
        if mm._is_prime(q):
            qs.append(q)
        q -= 1
    monkeypatch.setattr(pf, "_P61", qs[0])
    ex = EXAMPLES["P1FOUR"]
    e = [tuple(int(i == j) for j in range(4)) for i in range(4)]
    rungs = [[(0, 0, 0, 0)] + e[:k] for k in (1, 2, 3, 4)]
    kw = dict(charges=ex["charges"], mori_rays=ex["mori_rays"], verbose=False, primes=qs,
              rungs=rungs)

    def summary(I):
        cz = I.setup["cz"]
        return ([str(g) for g in cz["basis"]], [str(g) for g in cz["unreduced_basis"]],
                cz["fingerprint"], cz["n_certified"], cz["n_uncertified"], cz["dims"],
                [(r["rung"], r["generators"], r["basis"]) for r in I.setup["ladder"]])

    off = solve(incremental=False, **kw)
    on = solve(incremental=True, incremental_step=1.0, **kw)
    assert summary(on) == summary(off)
    hist = on.mm.history
    assert [h["incremental"] for h in hist] == ["fresh"] + ["continued"] * 3
    assert hist[-1].get("nf rows")                     # a continued null space kept mod p1 p2
    assert "_mm_incremental" not in on.__dict__
    # r3.10b: the continued null spaces were reconstructed on the search's own columns (no
    # unit rows), and reconstructing on the tracker's columns gives the same
    assert [h.get("reconstructed on") for h in hist[1:]] == ["the search's columns"] * 3
    monkeypatch.setattr(mm, "_RECON_ON_COLUMNS", False)
    full = solve(incremental=True, incremental_step=1.0, **kw)
    assert summary(full) == summary(off)
    assert not any(h.get("reconstructed on") for h in full.mm.history)


def test_incremental_is_the_default():
    """r3.10f: incremental elimination is on unless switched off -- MMConfig, enable(), a
    PFIdeal on the multimodular path, and solve() -- with the same generators as without."""
    from toricpf.driver import solve
    assert mm.MMConfig().incremental and mm._SETTINGS["incremental"] is True
    assert "incremental" not in repr(mm.MMConfig(rows="identity"))
    assert "incremental=False" in repr(mm.MMConfig(incremental=False))
    assert inspect.signature(mm.enable).parameters["incremental"].default is True
    Q, rays = case("OCTIC", "charges")
    I = PFIdeal.from_charges(Q, mori_rays=rays, method="multimodular", rows="identity")
    assert I.mm.incremental
    e = EXAMPLES["OCTIC"]
    kw = dict(charges=e["mum_charges"], mori_rays=e["mori_rays"], verbose=False)
    on, off = solve(**kw), solve(incremental=False, **kw)
    assert on.mm.incremental and not off.mm.incremental
    assert all("incremental" in h for h in on.mm.history)
    assert not any("incremental" in h for h in off.mm.history)
    assert ([str(g) for g in on.setup["cz"]["basis"]] == [str(g) for g in off.setup["cz"]["basis"]])
    assert on.setup["cz"]["fingerprint"] == off.setup["cz"]["fingerprint"]


def test_incremental_skips_a_null_space_the_next_rung_cannot_use():
    """r3.10b: told that the next rung adds clearly more than incremental_step of the
    monomials (here half of them), a null space is not recorded and not kept; told a smaller
    step, it is -- and the generators are the default path's either way."""
    Q, rays = case("OCTIC", "charges")
    zs = _box_rungs(Q, rays, (1, 2, 3))
    I = PFIdeal.from_charges(Q, mori_rays=rays, method="multimodular", rows="identity",
                             incremental=True)
    I.seed_gkz(relations=rays, check_contained=False)
    sizes = [(len(zs[0]), 2 * len(zs[0])), (len(zs[1]), len(zs[2])), (len(zs[2]), None)]
    for z, sz in zip(zs, sizes):
        I._mm_rung_sizes = sz
        I.search_certified(2, z)
    states = [h["incremental"] for h in I.mm.history]
    assert states[0] == (f"fresh; not recorded (the next rung adds {len(zs[0])} of "
                         f"{2 * len(zs[0])} monomials)")
    assert states[1] == "fresh"                     # recorded (4 of 10 new: within the margin)
    assert states[2].startswith("fresh (") and "columns new" in states[2]
    gens = [frozenset((m, int(v)) for m, v in g.terms.items()) for g in I.gens]
    assert gens == run_rungs(Q, rays, zs, orders=(2,))[1][0]


def test_solve_tells_incremental_the_next_graver_level(monkeypatch):
    """The fixed ladder's Graver levels double the set; solve() tells the backend this rung's
    monomials and the next one's (I._mm_rung_sizes), None where the ladder does not know the
    next rung, and leaves nothing on the returned ideal.  (A Graver set padded with 16
    monomials, and searches that find nothing, so that the ladder runs through its levels.)"""
    from toricpf.driver import solve
    e = EXAMPLES["OCTIC"]
    real = pf.setup_monomials                   # solve() imports it from toricpf.ideal
    pad = frozenset((i, j) for i in range(4) for j in range(4))

    def padded(setup, kind):
        s = real(setup, kind)
        return frozenset(s) | pad if kind == "graver" else s
    seen = []

    def no_operators(self, order, zdeg, **kw):
        seen.append((len(zdeg), self.__dict__.get("_mm_rung_sizes")))
        self.last_uncertified, self.last_certified_search = [], []
        return []
    monkeypatch.setattr(pf, "setup_monomials", padded)
    monkeypatch.setattr(PFIdeal, "search_certified", no_operators)
    I = solve(charges=e["mum_charges"], mori_rays=e["mori_rays"], verbose=False,
              lattice_powers=(), incremental=True)
    names = [r["rung"] for r in I.setup["ladder"]]
    assert any(n.startswith("+ Graver,") for n in names)
    for (n, s), nxt in zip(seen, seen[1:] + [None]):
        assert s[0] == n
        assert s[1] == (nxt[0] if s[1] is not None else None)
    assert [s[1] is not None for _, s in seen] == [n.startswith("+ Graver,") for n in names]
    assert "_mm_rung_sizes" not in I.__dict__


# ---- r3.11.22: the regions that must vanish identically, expanded by fmpz_mpoly ---------------

@pytest.mark.parametrize("name,chart", CASES + [pytest.param("H5", None, id="H5-98e32f910967")])
def test_certificates_with_the_flint_expansion_match_dict(name, chart, monkeypatch):
    """CERT_EXPAND = "flint" (fmpz_mpoly for the regions whose Phi must vanish identically) gives
    the dict expansion's certificates region by region, on every generator and a false variant of
    each; and the FLINT verdict on the interior region is the dict's (no false zero)."""
    pytest.importorskip("flint").fmpz_mpoly_ctx
    if name == "H5":
        Q, neg = H5_CHARGES, [0]
        ops = [PFOperator.from_string(H5_OP, 5, index_base=0, theta="θ")]
    else:
        Q, rays = case(name, chart)
        I, _ = run(Q, rays, method="multimodular", rows="identity")
        Q, neg, ops = Q, I.negative, list(I.gens)
    mm.set_geometry("fm")
    rng = random.Random(9)
    verdicts = set()
    for g in ops:
        for op in (g, false_variant(g, rng), false_variant(g, rng)):
            old = mm.certify_fast(op, Q, negative=neg)
            with monkeypatch.context() as m:
                m.setattr(mm, "CERT_EXPAND", "flint")
                new = mm.certify_fast(op, Q, negative=neg)
            assert cert_key(new) == cert_key(old)
            interior = [a for a in mm._region_args(op, Q, neg) if not a[5]]
            for args in interior:
                h, cols, ng, by_z, Ap, fixed, amax = args
                tmax = {e: max(-sum(cols[e][i] * a[i] for i in range(h)) for a in Ap) for e in ng}
                smin = {j: min(sum(cols[j][i] * a[i] for i in range(h)) for a in Ap)
                        for j in range(len(cols)) if j not in ng}
                zero = mm._phi_zero_flint(h, cols, ng, by_z, Ap, fixed, list(range(h)), tmax, smin)
                want = mm._check_region_free(*args).ok
                assert zero == want
                verdicts.add(zero)
    assert verdicts == {True, False}


def test_set_cert_expand():
    mm.set_cert_expand("flint")
    assert mm.CERT_EXPAND == "flint"
    mm.set_cert_expand("dict")
    with pytest.raises(ValueError):
        mm.set_cert_expand("sympy")
