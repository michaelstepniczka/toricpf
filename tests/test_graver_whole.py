"""r3.10k: the Graver rung from 4ti2 -- the exact scan, the Graver sources, the rung of 4ti2's whole
Graver basis (graver_whole), the graver powers' base (lattice_base) and their records.  No 4ti2 is
needed: where 4ti2's basis is wanted, markov_basis_4ti2 is replaced by a stand-in returning the
exact scan of a larger box -- Graver elements, though not all of them."""
import json
from pathlib import Path

import pytest

import toricpf.ideal as pf
from toricpf.driver import (cost_ordered_rungs, graver_whole_rung, lattice_base_set,
                            lattice_power_set)
from toricpf.ideal import (_lattice_monomials, graver_elements_scan, graver_monomials,
                           setup_monomials)

CASES = json.loads((Path(__file__).parent / "graver_exact_cases.json").read_text())["cases"]

Q4 = [[0, 0, 1, 0, 1, 0, 0, 0, -2], [-2, 1, 1, -1, 0, 0, -1, 2, 0],
      [0, 0, -1, 1, 0, 0, 0, -1, 1], [-2, -1, 0, 0, -1, 1, 2, 0, 1]]
H = 4
MORI = frozenset({(0,) * H} | {tuple(int(i == j) for j in range(H)) for i in range(H)})


def _canon(m):
    m = tuple(int(x) for x in m)
    return max(m, tuple(-x for x in m))


# ------------------------------------------------------------------- (d): the exact scan
@pytest.mark.parametrize("case", CASES[:2], ids=lambda c: c["id"])
def test_exact_scan_is_4ti2s_box(case):
    """On classes where the box scan keeps vectors that are not Graver elements, the exact scan
    keeps exactly 4ti2's elements with max |m_a| <= 3 (fixtures from an export of 4ti2's Graver
    bases, 2 Nov)."""
    Q = case["charges"]
    raw = graver_elements_scan(Q, 3)
    exact = graver_elements_scan(Q, 3, exact=True)
    assert {_canon(m) for m in exact} == {tuple(m) for m in case["box_elements"]}
    assert set(exact) < set(raw)                         # the scan's extra vectors dropped


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES[2:], ids=lambda c: c["id"])
def test_exact_scan_is_4ti2s_box_slow(case):
    test_exact_scan_is_4ti2s_box(case)


def test_scan_elements_and_monomials():
    """graver_monomials is the {0} + {m+, m-} of graver_elements_scan, one element of each +- pair;
    on a lattice without non-Graver vectors in the box the exact scan changes nothing."""
    E = graver_elements_scan(Q4)
    assert len({_canon(m) for m in E}) == len(E) and all(m == _canon(m) for m in E)
    assert graver_monomials(Q4) == _lattice_monomials(Q4, E)
    assert graver_elements_scan(Q4, exact=True) == E
    assert graver_monomials(Q4, 2) <= graver_monomials(Q4, 3)


# --------------------------------------------------------- (a), (d): the Graver sources
def _fake_4ti2(radius=4, asked=None):
    """markov_basis_4ti2 for the tests: no Markov program; the Graver program's answer is the exact
    scan of the box |m_a| <= radius (coefficient vectors, as the stand-in of r3.9f's tests)."""
    def fake(Q, kind="markov", exe=None):
        if asked is not None:
            asked.append(kind)
        return graver_elements_scan(Q, radius, exact=True) if kind == "graver" else None
    return fake


def _setup(**kw):
    return dict({"charges": Q4, "mori_monomials": MORI, "markov_monomials": None,
                 "graver_monomials": None}, **kw)


def test_graver_sources(monkeypatch):
    asked = []
    monkeypatch.setattr(pf, "markov_basis_4ti2", _fake_4ti2(4, asked))
    box3 = _lattice_monomials(Q4, graver_elements_scan(Q4, 3, exact=True))
    whole4 = _lattice_monomials(Q4, graver_elements_scan(Q4, 4, exact=True))
    assert box3 < whole4                                 # the stand-in has more than the box
    s = _setup(graver_source="4ti2-box")
    assert setup_monomials(s, "graver") == box3
    assert setup_monomials(s, "graver_whole") == whole4
    assert asked == ["graver"]                           # 4ti2 once for both sets
    s = _setup(graver_source="4ti2-box", graver_radius=4)
    assert setup_monomials(s, "graver") == whole4
    s = _setup(graver_source="4ti2")
    assert setup_monomials(s, "graver") == whole4 == setup_monomials(s, "graver_whole")
    asked.clear()
    s = _setup(graver_source="scan-exact")
    assert setup_monomials(s, "graver") == box3 and asked == []
    s = _setup(graver_source="scan", graver_radius=2)
    assert setup_monomials(s, "graver") == graver_monomials(Q4, 2)
    with pytest.raises(ValueError, match="graver_source"):
        setup_monomials(_setup(graver_source="full"), "graver")


def test_graver_sources_without_4ti2(monkeypatch):
    """Without 4ti2: 4ti2-box is the exact scan, with a warning; there is no whole set."""
    monkeypatch.setattr(pf, "markov_basis_4ti2", lambda *a, **k: None)
    s = _setup(graver_source="4ti2-box")
    with pytest.warns(UserWarning, match="4ti2-box"):
        G = setup_monomials(s, "graver")
    assert G == _lattice_monomials(Q4, graver_elements_scan(Q4, 3, exact=True))
    assert setup_monomials(s, "graver_whole") is None
    s = _setup(graver_source="4ti2")
    with pytest.warns(UserWarning, match="graver_source='4ti2'"):
        assert setup_monomials(s, "graver") == graver_monomials(Q4)


# ------------------------------------------------------------------- (b): the whole rung
def _rung_setup(monkeypatch, radius=4, **kw):
    monkeypatch.setattr(pf, "markov_basis_4ti2", _fake_4ti2(radius))
    s = _setup(graver_source="4ti2-box", **kw)
    s["markov_monomials"] = setup_monomials(s, "graver")      # Markov = the box, as without 4ti2
    return s


def test_whole_rung(monkeypatch):
    s = _rung_setup(monkeypatch)
    cum = s["mori_monomials"] | setup_monomials(s, "graver")
    whole = setup_monomials(s, "graver_whole")
    name, zs = graver_whole_rung(s, cum, "rung")
    assert name == "+ Graver (whole)" and zs == cum | whole
    info = s["graver_whole_info"]
    assert info["outcome"] == "searched" and info["new"] == len(whole - cum) > 0
    # past the cap: skipped ("rung") -- never a cap of the ladder
    need = lambda z: (2, len(z) * 15)                         # noqa: E731
    assert graver_whole_rung(s, cum, "rung", need=need, max_unknowns=len(cum) * 15 + 1) is None
    assert s["graver_whole_info"]["outcome"].startswith("skipped: ")
    # "cut": the largest radius whose elements fit -- here the box's own radius adds nothing,
    # so nothing fits below the whole set and it is skipped; with room for radius 4, all of it
    assert graver_whole_rung(s, cum, "cut", need=need, max_unknowns=len(cum) * 15 + 1) is None
    r = graver_whole_rung(s, cum, "cut", need=need, max_unknowns=len(zs) * 15)
    assert r == ("+ Graver (whole)", zs)
    # nothing new; no 4ti2
    assert graver_whole_rung(s, zs, "rung") is None
    assert s["graver_whole_info"]["outcome"] == "nothing new"
    monkeypatch.setattr(pf, "markov_basis_4ti2", lambda *a, **k: None)
    s2 = _setup(graver_source="4ti2-box")
    assert graver_whole_rung(s2, cum, "rung") is None
    assert s2["graver_whole_info"]["outcome"] == "no 4ti2"


def test_whole_rung_cut_to_a_radius(monkeypatch):
    """With elements of radius 4 and 5 beyond the box, a cap between the two cuts at radius 4."""
    s = _rung_setup(monkeypatch, radius=5)
    cum = s["mori_monomials"] | setup_monomials(s, "graver")
    E = s["graver_elements"]
    r4 = cum | _lattice_monomials(Q4, [m for m in E if max(map(abs, m)) <= 4])
    full = cum | setup_monomials(s, "graver_whole")
    assert cum < r4 < full
    need = lambda z: (2, len(z))                              # noqa: E731
    name, zs = graver_whole_rung(s, cum, "cut", need=need, max_unknowns=len(r4))
    assert name == "+ Graver (whole, |m| <= 4)" and zs == r4
    assert s["graver_whole_info"]["outcome"] == "cut to radius 4"
    assert graver_whole_rung(s, cum, "rung", need=need, max_unknowns=len(r4)) is None


def test_cost_ladder_takes_the_whole_rung_after_the_levels(monkeypatch):
    s = _rung_setup(monkeypatch)
    s["markov_monomials"] = MORI | frozenset(a for a in setup_monomials(s, "graver") if sum(a) <= 2)
    seq = list(cost_ordered_rungs(s, box_max=2,
                                  whole_rung=lambda cum: graver_whole_rung(s, cum, "rung")))
    names = [n for n, _ in seq]
    i = names.index("+ Graver (whole)")
    assert names[i - 1] == "+ Graver" and all(n.startswith(("+ graver", "+ markov", "+ box"))
                                              for n in names[i + 1:])
    assert all(a < b for (_, a), (_, b) in zip(seq, seq[1:]))
    assert seq[i][1] >= setup_monomials(s, "graver_whole")


# ---------------------------------------------------------------- (b'): the powers' base
def test_lattice_base(monkeypatch):
    s = _rung_setup(monkeypatch)
    box, whole = setup_monomials(s, "graver"), setup_monomials(s, "graver_whole")
    assert lattice_base_set(s) == box and s["lattice_base_used"] == "box"
    s["lattice_base"] = "whole"
    assert lattice_base_set(s) == whole and s["lattice_base_used"] == "whole"
    assert lattice_power_set(s, "graver", 2) >= whole
    s["lattice_base"] = "auto"
    assert lattice_base_set(s) == box                     # the whole rung found nothing (yet)
    s["whole_found"] = True
    assert lattice_base_set(s) == whole
    monkeypatch.setattr(pf, "markov_basis_4ti2", lambda *a, **k: None)
    s2 = _setup(graver_source="scan", lattice_base="whole")
    assert lattice_base_set(s2) == graver_monomials(Q4) and s2["lattice_base_used"] == "box"


# ------------------------------------------------------------------ solve(): options, record
def test_solve_takes_and_records_the_r310k_options(monkeypatch):
    """The OCTIC closes before any Graver rung: the options change nothing but the record."""
    from toricpf.driver import solve
    from toricpf.examples import EXAMPLES
    monkeypatch.setattr(pf, "markov_basis_4ti2", lambda *a, **k: None)
    e = EXAMPLES["OCTIC"]
    kw = dict(charges=e["mum_charges"], mori_rays=e["mori_rays"], verbose=False)
    a = solve(**kw)
    b = solve(graver_source="scan-exact", graver_whole="rung", lattice_base="auto",
              graver_whole_order3=True, goal="proof", **kw)
    p = b.setup["cz"]["params"]
    assert (p["graver_source"], p["graver_whole"], p["lattice_base"], p["graver_whole_order3"],
            p["graver_radius"]) == ("scan-exact", "rung", "auto", True, 3)
    assert a.setup["cz"]["graver_whole"] is None
    assert b.setup["cz"]["graver_whole"]["outcome"] == "not reached"
    assert a.setup["cz"]["fingerprint"] == b.setup["cz"]["fingerprint"]
    for bad in (dict(graver_whole="all"), dict(lattice_base="both"), dict(graver_radius=0),
                dict(graver_source="full")):
        with pytest.raises(ValueError, match=next(iter(bad))):
            solve(**bad, **kw)


def test_whole_rung_in_the_fixed_ladder_x30(monkeypatch):
    """X30 (Markov = the box scan, as without 4ti2; 4ti2's Graver basis stood in for by the exact
    scan of |m_a| <= 4): the rung '+ Graver (whole)' comes after the toric rungs and before the
    first lattice power, where a stand-in for the chart hop's second solve ends the run."""
    from types import SimpleNamespace

    import toricpf.driver as drv
    from toricpf.examples import EXAMPLES
    monkeypatch.setattr(pf, "markov_basis_4ti2", _fake_4ti2(4))
    real = drv.solve
    seen = {}

    def second(**kw):
        seen.update(kw)
        ops = [g for g, _ in kw["known_ops"]]
        return SimpleNamespace(setup={"charges": kw["charges"],
                                      "cz": {"unreduced_basis": ops, "seconds": 0.0,
                                             "setup_seconds": 0.0, "ladder_seconds": 0.0}})
    monkeypatch.setattr(drv, "solve", second)
    ex = EXAMPLES["X30"]
    J = real(charges=ex["mum_charges"], mori_rays=ex["mori_rays"], chart_hop="graver",
             graver_source="4ti2-box", graver_whole="rung", verbose=False)
    ch = J.setup["chart_choice"]
    rungs = [e["rung"] for e in ch["ladder_before"]]
    assert rungs[:2] == ["Mori degree <= 1", "+ Markov"] and rungs[-1] == "+ Graver (whole)"
    # its 9 monomials beyond the box add an order-2 direction (S_2 4/6 -> 5/6 in the sandbox)
    d = [e["dims"]["2"][0] for e in ch["ladder_before"]]
    assert d[-1] > d[-2]
    assert ch["at_rung"].startswith("+ markov^2")
    assert seen["graver_whole"] == "rung" and seen["graver_source"] == "4ti2-box"
