"""Novelty-first reconstruction (r3.8b; solve()'s default since r3.8b.3): solve(novelty_first=...),
MMConfig.novelty_first.

The null spaces of the small stored models are settled by the first two 61-bit primes, so
most tests here run with primes of 10 bits -- an explicit `primes` list, with
toricpf.ideal._P61 (the prime of the C(z)-counts, which novelty-first needs as its first
prime) patched to the first of them.  Then the first two primes do not settle some null
spaces and the path runs.  Checked:

1. solve() returns the same basis, fingerprint, counts and ladder with and without it (also
   with series rows in the dense chart, where the residues leave before the transport);
2. a search whose operators are all C(z)-redundant leaves the unsettled ones as residues:
   each is, modulo p1 and modulo p2, a unit multiple of the operator the exact search returns
   in its place; drop_residues removes exactly those, and the others are the exact search's;
3. a kernel kept modulo p1 p2, made exact, is the one the full reconstruction returns, and a
   deepening from it gives what a deepening from the exact kernel gives;
4. with the false-operator screen on, everything is made exact before it is screened;
5. a bare search() stays exact; the flag is off, with the reason recorded, for
   certify="all" and for a first prime other than 2^61 - 1;
6. (r3.8b.3) solve() runs it by default, stays off quietly where it cannot run (the reason
   recorded, nothing printed), and novelty_first=False turns it off;
7. (r3.10c) with it, a reconstruction confirmed by a product (the default) gives what one
   confirmed by a canonical form gives.
The same comparison on FIVE_RAY with the default 61-bit primes, and the screen test (4: about
20 s of reconstruction at 10-bit primes), are marked slow.
"""
import pytest

import toricpf.ideal as pf
import toricpf.multimodular as mm
from toricpf.driver import solve
from toricpf.examples import EXAMPLES
from toricpf.ideal import CzBasis, PFIdeal


@pytest.fixture(autouse=True, scope="module")
def backend():
    mm.install()


def small_primes(bits, k=64):
    qs, q = [], (1 << bits) - 1
    while len(qs) < k:
        if mm._is_prime(q):
            qs.append(q)
        q -= 1
    return qs


@pytest.fixture
def primes10(monkeypatch):
    qs = small_primes(10)
    monkeypatch.setattr(pf, "_P61", qs[0])
    return qs


def spec(name):
    ex = EXAMPLES[name]
    return {"charges": ex.get("mum_charges") or ex["charges"], "mori_rays": ex["mori_rays"]}


def summary(I):
    cz = I.setup["cz"]
    return dict(complete=cz["complete"], basis=[str(g) for g in cz["basis"]],
                unreduced=[str(g) for g in cz["unreduced_basis"]], fingerprint=cz["fingerprint"],
                certified=cz["n_certified"], uncertified=cz["n_uncertified"], dims=cz["dims"],
                ladder=[(e["rung"], e["generators"], e["basis"], e["dims"]) for e in I.setup["ladder"]])


def terms_mod(g, p):
    return {m: int(c) % p for m, c in g.terms.items() if int(c) % p}


def unit_multiple(a, b, p) -> bool:
    """a = lambda b modulo p for some lambda != 0."""
    ta, tb = terms_mod(a, p), terms_mod(b, p)
    if set(ta) != set(tb) or not ta:
        return False
    m = next(iter(tb))
    lam = ta[m] * pow(tb[m], -1, p) % p
    return all((ta[k] - lam * tb[k]) % p == 0 for k in ta)


@pytest.mark.parametrize("name,kw", [
    ("OCTIC", {}), ("P1FOUR", {}),
    # series rows in the dense chart: residue generators dropped before the transport
    ("OCTIC", {"rows": "series", "chart": "dense"})])
def test_solve_is_the_same_with_and_without(name, kw, primes10):
    off = solve(verbose=False, primes=primes10, novelty_first=False, **kw, **spec(name))
    on = solve(verbose=False, primes=primes10, **kw, **spec(name))          # the default
    assert summary(on) == summary(off)
    nf = on.setup["cz"]["novelty_first"]
    assert nf["on"] and nf["nf_null_spaces"] >= 1          # the path ran
    assert "novelty_first" not in off.setup["cz"]
    assert off.setup["cz"]["params"]["novelty_first"] is False
    assert on.setup["cz"]["params"]["novelty_first"] is True
    assert not on.mm.novelty_first                         # off again on the returned ideal
    assert {str(g) for g in on.gens} <= {str(g) for g in off.gens}
    assert len(on.gens) + nf["residue_generators_dropped"] == len(off.gens)


def _either(name, monkeypatch, **kw):
    """solve() with novelty-first (the default) and the reconstructions confirmed by canonical
    forms, then by products (the default since r3.10c).  The backend's confirm is set as
    enable(confirm=...) sets it (solve(confirm=...) sets it too since the release; the second proof is
    rank_certificate)."""
    with monkeypatch.context() as m:
        m.setitem(mm._DEFAULTS, "confirm", "canonical")
        can = solve(verbose=False, **kw, **spec(name))
    prod = solve(verbose=False, **kw, **spec(name))
    assert prod.mm.confirm == "product" and can.mm.confirm == "canonical"
    assert summary(prod) == summary(can)
    assert not can.mm.total.get("confirmed by product")
    return prod


@pytest.mark.parametrize("name", ["OCTIC", "P1FOUR"])
def test_the_same_with_either_confirmation(name, monkeypatch):
    """The scans run novelty-first, and since r3.10c confirm each reconstruction by a product;
    r3.9's 200-class check ran without novelty-first, so the two are compared here: at 61
    bits the first two primes settle every null space and the second confirms by a product."""
    prod = _either(name, monkeypatch)
    assert prod.setup["cz"]["novelty_first"]["on"]
    assert prod.mm.total.get("confirmed by product", 0) >= 1


@pytest.mark.parametrize("name", ["OCTIC", "P1FOUR"])
def test_the_same_with_either_confirmation_and_residues(name, primes10, monkeypatch):
    """The same at 10-bit primes, where null spaces the first two primes do not settle stay
    residues modulo p1 p2 and are made exact later (by canonical forms, either way)."""
    prod = _either(name, monkeypatch, primes=primes10)
    assert prod.setup["cz"]["novelty_first"]["nf_null_spaces"] >= 1     # the path ran


def redundant_search(primes, nf, *, screen=False):
    """P1FOUR's first search (order 2 on the Mori monomials), against a C(z)-basis that is
    already full: every operator it finds is C(z)-redundant, so none is certified."""
    S = spec("P1FOUR")
    full = solve(verbose=False, primes=primes, novelty_first=False, **S)
    B = CzBasis(full, kmax=3)
    B.offer_all(full.setup["cz"]["unreduced_basis"])
    assert B.filled(2)
    I = PFIdeal.from_charges(S["charges"], mori_rays=S["mori_rays"], method="multimodular",
                             rows="identity", primes=primes, novelty_first=nf)
    I.seed_gkz(relations=S["mori_rays"], check_contained=False)
    z = I.mori_monomials(S["mori_rays"])
    I._screen_false = screen
    new = I.search_certified(2, z, basis=B)
    assert I.last_uncertified and len(I.last_uncertified) == len(new)
    return I, z, new


def test_redundant_operators_stay_residues(primes10):
    I0, z, new0 = redundant_search(primes10, False)
    I1, _, new1 = redundant_search(primes10, True)
    reg = I1.__dict__.get("_nf_ops") or {}
    pos = [i for i, g in enumerate(I1.gens) if id(g) in reg]
    assert pos, "the test needs a search the first two primes do not settle"
    assert len(I0.gens) == len(I1.gens) and len(new0) == len(new1)
    p1, p2 = primes10[0], primes10[1]
    for g0, g1 in zip(I0.gens, I1.gens):
        if id(g1) in reg:
            assert str(g0) != str(g1)
            assert unit_multiple(g0, g1, p1) and unit_multiple(g0, g1, p2)
            assert g0.leading_monomial == g1.leading_monomial
        else:
            assert str(g0) == str(g1)
    # the gauge they make is the same
    assert sorted(I0._table(2).piv) == sorted(I1._table(2).piv)
    assert mm.drop_residues(I1) == len(pos)
    assert not I1.__dict__.get("_nf_ops")
    assert [str(g) for g in I1.gens] == [str(g) for i, g in enumerate(I0.gens) if i not in pos]


def test_exact_kernel_and_deepening(primes10):
    I0, z, new0 = redundant_search(primes10, False)
    I1, _, new1 = redundant_search(primes10, True)
    key = (2, z)
    cols0, K0 = I0.kernels[key]
    cols1, K1 = I1.kernels[key]
    assert cols0 == cols1 and isinstance(K1, mm._NFKernel) and K1.residue
    # a deepening from the stored kernels, as search_certified does after a false operator:
    # first take back what the search added (it would change the gauge)
    for I, new in ((I0, new0), (I1, new1)):
        for g in new:
            i = next(i for i, x in enumerate(I._gens) if x is g)
            I.remove(i)
    d0 = I0.deepen_search(2, z, 12)
    d1 = I1.deepen_search(2, z, 12)                   # from the residue kernel
    assert d0 is not None and d1 is not None
    assert [str(g) for g in d0] == [str(g) for g in d1]
    assert not K1.residue                             # the deepening made it exact ...

    def entries(M):
        return [[int(M[i, j]) for j in range(M.ncols())] for i in range(M.nrows())]

    assert entries(K1.exact_kernel()) == entries(K0)  # ... and it is the full reconstruction


@pytest.mark.slow
def test_screen_makes_everything_exact(primes10):
    I0, _, _ = redundant_search(primes10, False, screen=True)
    I1, _, _ = redundant_search(primes10, True, screen=True)
    reg = I1.__dict__.get("_nf_ops") or {}
    assert not [g for g in I1.gens if id(g) in reg]
    assert [str(g) for g in I0.gens] == [str(g) for g in I1.gens]
    assert I1.mm.total.get("nf null spaces", 0) >= 1      # it was kept modulo p1 p2 first


def test_bare_search_stays_exact(primes10):
    S = spec("P1FOUR")
    I = PFIdeal.from_charges(S["charges"], mori_rays=S["mori_rays"], method="multimodular",
                             rows="identity", primes=primes10, novelty_first=True)
    I.seed_gkz(relations=S["mori_rays"], check_contained=False)
    z = I.mori_monomials(S["mori_rays"])
    I.search(2, z)
    assert not I.__dict__.get("_nf_ops")
    assert not isinstance(I.kernels[(2, z)][1], mm._NFKernel)


def test_off_and_why():
    S = spec("OCTIC")
    I = solve(verbose=False, certify="all", novelty_first=True, **S)
    assert I.setup["cz"]["novelty_first"] == {"on": False,
                                               "off_because": "certify='all' certifies every operator"}
    I = solve(verbose=False, prime_bits=31, novelty_first=True, **S)
    nf = I.setup["cz"]["novelty_first"]
    assert not nf["on"] and "2^61 - 1" in nf["off_because"]
    I = solve(verbose=False, method="modular", novelty_first=True, **S)
    assert not I.setup["cz"]["novelty_first"]["on"]


def test_the_default_and_how_to_turn_it_off(capsys):
    """r3.8b.3: on by default; where it cannot run it stays off quietly, with the reason
    recorded; novelty_first=True also prints the reason; False leaves no trace."""
    S = spec("OCTIC")
    I = solve(verbose=False, **S)
    assert I.setup["cz"]["novelty_first"]["on"] and I.setup["cz"]["params"]["novelty_first"]
    I = solve(verbose=False, certify="all", **S)
    assert I.setup["cz"]["novelty_first"] == {"on": False,
                                               "off_because": "certify='all' certifies every operator"}
    capsys.readouterr()
    I = solve(verbose=True, method="modular", **S)
    assert I.setup["cz"]["novelty_first"] == {"on": False,
                                               "off_because": "the backend is not 'multimodular'"}
    assert "novelty-first" not in capsys.readouterr().out
    solve(verbose=True, method="modular", novelty_first=True, **S)
    assert "novelty-first: off (the backend is not 'multimodular')" in capsys.readouterr().out
    I = solve(verbose=False, novelty_first=False, **S)
    assert "novelty_first" not in I.setup["cz"] and I.setup["cz"]["params"]["novelty_first"] is False


@pytest.mark.slow
def test_five_ray_61_bits():
    """The realistic case: 61-bit primes, a ladder whose later null spaces the first two
    primes do not settle, dozens of C(z)-redundant operators."""
    off = solve(verbose=False, novelty_first=False, **spec("FIVE_RAY"))
    on = solve(verbose=False, **spec("FIVE_RAY"))
    assert summary(on) == summary(off)
    assert {str(g) for g in on.gens} <= {str(g) for g in off.gens}
