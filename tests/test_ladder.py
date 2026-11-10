"""The ladders of solve() as monomial sets: the fixed sequence (lattice_power_rungs) and the
cost-ordered one (cost_ordered_rungs).  Pure set arithmetic -- no period, no null space --
on the chart of the h11 = 4 model of the development note (orthant Mori cone), with the
Graver set computed here (graver_monomials, no 4ti2) standing in for Markov as well, and a
second fixture with a proper Markov subset so that the Graver levels show."""
import pytest

from toricpf.driver import cost_ordered_rungs, lattice_power_rungs, lattice_power_set
from toricpf.ideal import box_monomials, exponents_upto, graver_monomials

Q4 = [[0, 0, 1, 0, 1, 0, 0, 0, -2], [-2, 1, 1, -1, 0, 0, -1, 2, 0],
      [0, 0, -1, 1, 0, 0, 0, -1, 1], [-2, -1, 0, 0, -1, 1, 2, 0, 1]]
H = 4
MORI = frozenset({(0,) * H} | {tuple(int(i == j) for j in range(H)) for i in range(H)})


@pytest.fixture
def setup():
    G = graver_monomials(Q4)
    return {"charges": Q4, "mori_monomials": MORI, "markov_monomials": G, "graver_monomials": G}


@pytest.fixture
def setup_levels():
    """Markov a proper subset of Graver (its low-degree part), so that the Graver monomials
    come in levels."""
    G = graver_monomials(Q4)
    M = MORI | frozenset(a for a in G if sum(a) <= 2)
    assert M < G | MORI
    return {"charges": Q4, "mori_monomials": MORI, "markov_monomials": M, "graver_monomials": G}


def _check_nested(seq):
    prev = None
    for name, zs in seq:
        assert isinstance(zs, frozenset) and zs
        assert prev is None or prev < zs, f"{name}: not strictly larger than the rung before"
        prev = zs


def _toric_end(names):
    """Index of the last rung of the toric part (Mori, Markov, Graver levels)."""
    return max(i for i, n in enumerate(names)
               if n in ("Mori degree <= 1", "+ Markov") or n.startswith("+ Graver"))


def test_lattice_power_set(setup):
    G = setup["graver_monomials"]
    P = lattice_power_set(setup, "graver", 2)
    assert G <= P
    top = 2 * max(sum(x) for x in G)
    assert all(tuple(x + y for x, y in zip(a, b)) in P
               for a in G for b in G if sum(a) + sum(b) <= top)
    assert lattice_power_set(setup, "mori", 2, dmax=2) == frozenset(exponents_upto(H, 2))
    # the Markov powers sit inside the Graver powers (Markov ⊂ Graver)
    assert lattice_power_set(setup, "markov", 3) <= lattice_power_set(setup, "graver", 3)


def test_fixed_rungs_nested_and_named(setup):
    cum = setup["mori_monomials"] | setup["graver_monomials"]
    seq = list(lattice_power_rungs(setup, cum, (("markov", 2), ("graver", 2), ("graver", 3))))
    _check_nested([("start", cum)] + seq)
    assert all(n.startswith(("+ markov^2 deg<=", "+ graver^2 deg<=", "+ graver^3 deg<="))
               for n, _ in seq)
    # degrees rise one at a time and every rung adds something
    assert len(seq) == len({n for n, _ in seq})
    assert lattice_power_set(setup, "graver", 3) <= seq[-1][1]


def test_cost_rungs_nested_and_complete(setup):
    seq = list(cost_ordered_rungs(setup, box_max=3))
    assert seq[0][0] == "Mori degree <= 1" and seq[0][1] == setup["mori_monomials"]
    _check_nested(seq)
    last = seq[-1][1]
    # everything every family offers is searched in the end
    assert setup["graver_monomials"] <= last
    assert lattice_power_set(setup, "graver", 3) <= last
    assert box_monomials(H, 3) <= last
    names = [n for n, _ in seq]
    assert "+ Markov" in names and len(names) == len(set(names))
    # boxes alone: the box |a| <= 2 (6 new monomials on 30) is merged into |a| <= 3
    seq_b = list(cost_ordered_rungs(setup, lattice_powers=(), box_max=3))
    assert [n for n, _ in seq_b] == ["Mori degree <= 1", "+ Markov", "+ box |a| <= 3"]
    assert seq_b[-1][1] == setup["mori_monomials"] | setup["graver_monomials"] | box_monomials(H, 3)


def test_cost_rungs_absorbed_steps_are_dropped(setup):
    """The unit monomials are Graver monomials of this chart, so the box |a| <= D lies in
    graver^D at degree <= D: once that rung is searched the box adds nothing and is dropped
    (no rung is a null space for monomials already searched)."""
    assert box_monomials(H, 1) <= setup["graver_monomials"]
    seq = list(cost_ordered_rungs(setup, box_max=3))
    names = [n for n, _ in seq]
    assert "+ graver^3 deg<=3" in names and not any(n.startswith("+ box") for n in names)
    assert box_monomials(H, 3) <= dict(seq)["+ graver^3 deg<=3"]


def test_cost_rungs_toric_part_first(setup, setup_levels):
    """Mori, Markov and the whole Graver set are searched before any power or box, whatever
    their sizes: the toric part is where 89% of the classes close."""
    for S in (setup, setup_levels):
        seq = list(cost_ordered_rungs(S, box_max=2))
        names = [n for n, _ in seq]
        assert names[:2] == ["Mori degree <= 1", "+ Markov"]
        k = _toric_end(names)
        assert all(n.startswith("+ Graver") for n in names[2:k + 1])
        toric = S["mori_monomials"] | S["markov_monomials"] | S["graver_monomials"]
        assert seq[k][1] == toric
        assert all(n.startswith(("+ box", "+ markov^", "+ graver^")) for n in names[k + 1:])
        assert all(not n.startswith(("+ box", "+ markov^", "+ graver^")) for n in names[:k + 1])


def test_cost_rungs_graver_levels(setup_levels):
    seq = list(cost_ordered_rungs(setup_levels, lattice_powers=(), box_max=0, growth=0.0))
    names = [n for n, _ in seq]
    _check_nested(seq)
    # with growth 0 every degree level is a rung, the last one is the whole set
    assert names[2:-1] and all(n.startswith("+ Graver deg<=") for n in names[2:-1])
    assert names[-1] == "+ Graver"
    degs = [int(n.split("<=")[1]) for n in names[2:-1]]
    assert degs == sorted(degs)
    # anticanonical levels carry the other label
    seq_ac = list(cost_ordered_rungs(setup_levels, lattice_powers=(), box_max=0, growth=0.0,
                                     graver_order="anticanonical"))
    _check_nested(seq_ac)
    assert all(n.startswith("+ Graver ac<=") for n in [m for m, _ in seq_ac][2:-1])
    assert seq_ac[-1][1] == seq[-1][1]
    # with a positive growth factor, levels are merged: fewer rungs, same final set
    seq_g = list(cost_ordered_rungs(setup_levels, lattice_powers=(), box_max=0, growth=0.25))
    assert len(seq_g) <= len(seq) and seq_g[-1][1] == seq[-1][1]
    for (_, z0), (_, z1) in zip(seq_g[2:], seq_g[3:]):
        assert len(z1) >= 1.25 * len(z0) or z1 == seq_g[-1][1]


def test_cost_rungs_growth_and_smallest_first(setup):
    seq = list(cost_ordered_rungs(setup, box_max=5, growth=0.25))
    for (n0, z0), (n1, z1) in zip(seq, seq[1:]):
        assert len(z1) > len(z0)
    names = [n for n, _ in seq]
    k = _toric_end(names)
    # the box |a| <= 5 (126 monomials) is searched before the big lattice rungs: the queue
    # takes the smallest union next, whatever the family
    i_box5 = names.index("+ box |a| <= 5")
    big = next(i for i, (n, z) in enumerate(seq) if n.startswith("+ graver^") and len(z) > 250)
    assert k < i_box5 < big
    # with growth=0 every degree is its own rung, so there are more rungs
    assert len(list(cost_ordered_rungs(setup, box_max=5, growth=0.0, lattice_growth=0.0))) >= len(seq)


def test_cost_rungs_no_near_duplicate_last_step(setup):
    """When what a family has left beyond the threshold step is small, its last step is
    taken at once: no rung is followed by one of the same family adding less than the
    threshold, except a family's genuine last step after a rung of another family."""
    seq = list(cost_ordered_rungs(setup, box_max=0, lattice_growth=0.5))
    fam = lambda n: n.split(" deg<=")[0]       # noqa: E731
    for (n0, z0), (n1, z1) in zip(seq, seq[1:]):
        if n0.startswith("+ graver^") and fam(n0) == fam(n1):
            assert len(z1) >= 1.5 * len(z0), f"{n0} -> {n1}: near-duplicate rung"


def test_cost_rungs_lattice_cap(setup):
    msgs = []
    seq = list(cost_ordered_rungs(setup, box_max=0, lattice_max=100, on_cap=msgs.append))
    assert all(len(z) <= 100 for _, z in seq)
    assert msgs and "lattice_max" in msgs[0]


def test_cost_rungs_without_boxes_or_powers(setup):
    seq = list(cost_ordered_rungs(setup, lattice_powers=(), box_max=0))
    assert [n for n, _ in seq] == ["Mori degree <= 1", "+ Markov"]      # Markov = Graver here
    assert seq[-1][1] == setup["mori_monomials"] | setup["graver_monomials"]


def test_bad_arguments(setup):
    with pytest.raises(ValueError):
        list(cost_ordered_rungs(setup, growth=-1))
    with pytest.raises(ValueError):
        list(cost_ordered_rungs(setup, graver_order="size"))


# ---------------------------------------------------------------------- r3.9f: the Graver source
def test_graver_monomials_from_4ti2(monkeypatch):
    """graver_monomials_4ti2 turns 4ti2's Graver basis into {0} + {m+, m-} (here a stand-in for
    4ti2 returning coefficient vectors, one outside the scan's box |m_a| <= 3), and falls back
    to the scan, with a warning, when 4ti2 gives nothing."""
    import toricpf.ideal as pf
    monkeypatch.setattr(pf, "markov_basis_4ti2",
                        lambda Q, kind="markov", exe=None: [(4, 0, 0, 0), (1, -1, 0, 0)])
    assert pf.graver_monomials_4ti2(Q4) == frozenset(
        {(0, 0, 0, 0), (4, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)})
    monkeypatch.setattr(pf, "markov_basis_4ti2", lambda Q, kind="markov", exe=None: None)
    with pytest.warns(UserWarning, match="graver_source='4ti2'"):
        assert pf.graver_monomials_4ti2(Q4) == graver_monomials(Q4)


def test_setup_monomials_follows_the_graver_source(monkeypatch):
    """A setup with graver_source '4ti2' builds the Graver set, and so the lattice powers of
    the ladder, from 4ti2's basis; without the key it is the scan, as before."""
    import toricpf.ideal as pf
    full = [(4, 0, 0, 0), (1, -1, 0, 0)]
    asked = []

    def fake(Q, kind="markov", exe=None):
        asked.append(kind)
        return full if kind == "graver" else None

    monkeypatch.setattr(pf, "markov_basis_4ti2", fake)
    s4 = {"charges": Q4, "mori_monomials": MORI, "markov_monomials": None, "graver_monomials": None,
          "graver_source": "4ti2"}
    G4 = pf.setup_monomials(s4, "graver")
    assert asked == ["graver"] and (4, 0, 0, 0) in G4 and G4 == s4["graver_monomials"]
    assert (8, 0, 0, 0) in lattice_power_set(s4, "graver", 2)
    s3 = {"charges": Q4, "mori_monomials": MORI, "markov_monomials": None, "graver_monomials": None}
    assert pf.setup_monomials(s3, "graver") == graver_monomials(Q4) and asked == ["graver"]


def test_solve_takes_and_records_the_graver_source():
    """solve(graver_source=...) is recorded with the parameters; the OCTIC closes before any
    Graver rung, so the answer is the same either way; an unknown source is refused."""
    from toricpf.driver import solve
    from toricpf.examples import EXAMPLES
    e = EXAMPLES["OCTIC"]
    kw = dict(charges=e["mum_charges"], mori_rays=e["mori_rays"], verbose=False)
    a, b = solve(**kw), solve(graver_source="4ti2", **kw)
    assert a.setup["cz"]["params"]["graver_source"] == "scan"
    assert b.setup["cz"]["params"]["graver_source"] == "4ti2"
    assert a.setup["cz"]["fingerprint"] == b.setup["cz"]["fingerprint"]
    with pytest.raises(ValueError, match="graver_source"):
        solve(graver_source="full", **kw)
