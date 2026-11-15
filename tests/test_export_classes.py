"""scripts/export_classes.py: the per-class file classes.jsonl (schema "toricpf-classes/1").

The tests run against tests/standin/cytools, a stand-in for CYTools with the real geometry of
small polytopes, so they need no CYTools and run the same where it is installed.  The stand-in
computes its numbers from the fan; the tests compare what the script makes of them with the
literature's: the quintic and its Z/5 quotient, the bicubic and its Z/3 quotient (whose points
come in another order than the chart's columns), P(1,1,2,2,2)[8], and a polytope with two phases.
One test runs the script's own self-test against CYTools itself, where it is installed."""
import itertools
import json
import os
import subprocess
import sys
import textwrap
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
STANDIN = Path(__file__).resolve().parent / "standin"
sys.path.insert(0, str(SCRIPTS))

import _common  # noqa: E402
import export_classes as ec  # noqa: E402
import read_pf  # noqa: E402

OPTS = {"export": {"script": "export_classes.py", "toricpf": None, "code": "test", "cytools": None,
                   "topcom": True, "date": "2026-11-15"}}
P_TIMES = {"kappa": True, "c2_J": True, "chi": True}
TOP = ["schema", "glsm_id", "h11", "glsm", "representative", "polytopes", "pf_ideal", "mum_points",
       "provenance"]
MUM_POINT = ["charges", "negative", "chart_choice", "chart_choice_from", "mori_coords", "phase", "polytopes",
             "checks"]
POLYTOPE = ["index", "points", "columns_matched", "found_by", "kappa", "c2_J", "chi", "checks"]
CHECKS = ["integral", "transversality", "chi_expected", "mori_cone_cap_in_orthant", "c2_matches_cytools",
          "riemann_roch_integral", "same_two_faces_as_representative", "two_faces_match_cytools"]
_kept = []                                  # the stand-in, kept between tests for its caches


@pytest.fixture
def cytools(monkeypatch):
    """The stand-in as `cytools`, for the test and for the worker processes it starts; whatever
    was imported under that name before is put back afterwards."""
    def mine(k):
        return k == "cytools" or k.startswith("cytools.")
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if mine(k)}
    monkeypatch.syspath_prepend(str(STANDIN))
    if _kept:
        sys.modules["cytools"] = _kept[0]
    import cytools as standin
    assert standin.STANDIN
    _kept[:] = [standin]
    del standin.CALLS[:]
    monkeypatch.setattr(ec, "_PF", [])
    yield standin
    for k in [k for k in sys.modules if mine(k)]:
        del sys.modules[k]
    sys.modules.update(saved)


def _line(name, record=None, inherit=None, cls=None, **opts):
    """A model's line, as it is written."""
    c, r = ec.model_class(name, **(record or {}))
    c.update(cls or {})
    return json.loads(json.dumps(ec.class_line(c, r, inherit or {}, dict(OPTS, **opts), "records.jsonl")))


def _folder(root, n, entries):
    """root/h11_n with glsm_classes.json and records.jsonl, from (class, its records) pairs."""
    d = root / f"h11_{n}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "glsm_classes.json").write_text(json.dumps({"h11": n, "classes": [c for c, _ in entries]}))
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for _, recs in entries for r in recs))
    return d


def _models(*names):
    """(class, [record]) for models, named aaaaaaaaaaaa, bbbbbbbbbbbb, ... in the order given."""
    out = []
    for k, name in enumerate(names):
        c, r = ec.model_class(name, glsm_id="abcdefgh"[k] * 12)
        out.append((c, [r]))
    return out


def _lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def _nullspace(rows, ncol):
    A = [[Fraction(x) for x in r] for r in rows]
    pivots = []
    for c in range(ncol):
        p = next((r for r in range(len(pivots), len(A)) if A[r][c] != 0), None)
        if p is None:
            continue
        k = len(pivots)
        A[k], A[p] = A[p], A[k]
        A[k] = [x / A[k][c] for x in A[k]]
        for r in range(len(A)):
            if r != k and A[r][c] != 0:
                A[r] = [x - A[r][c] * y for x, y in zip(A[r], A[k])]
        pivots.append(c)
    out = []
    for f in (c for c in range(ncol) if c not in pivots):
        v = [Fraction(0)] * ncol
        v[f] = Fraction(1)
        for i, c in enumerate(pivots):
            v[c] = -A[i][f]
        out.append(v)
    return out


def _c3_and_concise(kappa, h):
    """c3(kappa) = dim Ann(kappa)_3 - dim(theta Ann(kappa)_2), and whether kappa is concise: what
    toricpf.ideal's c3_from_kappa and kappa_is_concise compute, written out again."""
    K = ec.kappa_dict(kappa)

    def k3(*abc):
        return K.get(tuple(sorted(abc)), Fraction(0))
    quads = list(itertools.combinations_with_replacement(range(h), 2))
    cubics = list(itertools.combinations_with_replacement(range(h), 3))
    slices = [[k3(a, b, c) for b, c in quads] for a in range(h)]
    rows = []
    for q in _nullspace(slices, len(quads)):
        for a in range(h):
            row = [Fraction(0)] * len(cubics)
            for (b, c), x in zip(quads, q):
                row[cubics.index(tuple(sorted((a, b, c))))] += x
            rows.append(row)
    ann3 = len(_nullspace([[k3(*abc) for abc in cubics]], len(cubics)))
    return ann3 - (ec._rank(rows) if rows else 0), ec._rank(slices) == h


FAKE_PF = SimpleNamespace(c3_from_kappa=lambda k, h: {"c3(kappa)": _c3_and_concise(k, h)[0]},
                          kappa_is_concise=lambda k, h: _c3_and_concise(k, h)[1])


# ---------------------------------------------------------------- the models and the stand-in

def test_the_models_operators_annihilate_their_periods():
    """The self-test's models: each operator annihilates the fundamental period of its chart
    (exactly, through total degree 10), and c3(kappa) is what the model's record says."""
    for name, m in ec.MODELS.items():
        Q = ec.model_chart(name, [(0, 0, 0, 0)] + list(m["chart"]))
        P = read_pf.Period(Q, [0])
        for op in m["operators"]:
            L = {(tuple(a), tuple(b)): int(c) for a, b, c in op}
            assert read_pf.residual(L, P, 10) == {}, name
        for e in m["expect"]:
            c3, concise = _c3_and_concise(e["kappa"], len(Q))
            assert concise and (len(Q) == 1 or c3 == m["c3_kappa"]), name


def test_the_standin_knows_the_literature(cytools):
    """The five polytopes of h11 = 1 (data/polys1.txt): Hodge numbers, kappa and c2.H."""
    known = [((-5, -2, -1, -1), (1, 145), 1, 34), ((-4, -1, -1, -1), (1, 149), 2, 44),
             ((-2, -1, -1, -1), (1, 103), 3, 42), ((-1, -1, -1, -1), (1, 101), 5, 50)]
    simplex = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    cases = [(simplex + [v], *rest) for v, *rest in known]
    cases.append(([(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 2, 3, 5), (-2, -3, -4, -5)], (1, 21), 1, 10))
    for V, hodge, kappa, c2 in cases:
        p = cytools.Polytope(V)
        cy = p.triangulate().cy()
        assert (p.h11(), p.h21()) == hodge and p.is_favorable("N")
        b = cy.divisor_basis().tolist()
        assert cy.glsm_charge_matrix().tolist()[0][b[0]] == 1                 # the basis divisor is J
        assert cy.intersection_numbers(in_basis=True) == {(0, 0, 0): kappa}
        assert cy.second_chern_class(in_basis=True).tolist() == [c2]
    two = cytools.Polytope([list(v) for v in ec._FLOP.values()])
    assert (two.h11(), two.h21()) == (2, 86) and len(list(two.all_triangulations(only_star=True))) == 2


def test_selftest_without_cytools(monkeypatch):
    monkeypatch.setitem(sys.modules, "cytools", None)             # import cytools: ImportError
    said = []
    assert ec.selftest(said.append) is True
    assert said[-1] == "SELFTEST PASSED (without CYTools)" and not any("FAILED" in x for x in said)


def test_selftest_with_the_standin(cytools):
    said = []
    assert ec.selftest(said.append) is True, "\n".join(said)
    text = "\n".join(said)
    assert said[-1] == "SELFTEST PASSED" and "FAILED" not in text and "note:" not in text
    assert ("bicubic: phase found by default; polytopes #30 by default, #16 by representative "
            "(columns matched)") in text
    assert "flop, diagonal a-b: phase found by heights" in text
    assert "flop, diagonal a-b (without the heights): phase found by search 1" in text


@pytest.mark.cytools
def test_selftest_with_cytools():
    """The script's self-test against CYTools itself: every call the export makes of it."""
    real = pytest.importorskip("cytools")
    if getattr(real, "STANDIN", False):
        pytest.skip("the stand-in is imported as cytools")
    said = []
    assert ec.selftest(said.append) is True, "\n".join(said)


# ---------------------------------------------------------------- a line

def test_a_line_has_the_layout_of_the_schema(cytools):
    line = _line("quintic")
    assert list(line) == TOP and line["schema"] == "toricpf-classes/1" == ec.SCHEMA
    assert (line["h11"], line["representative"], line["glsm"]) == (1, 5, [[-5, 1, 1, 1, 1, 1]])
    assert [list(q) for q in line["polytopes"]] == [["index", "lattice_index", "h21", "vertices"]] * 2
    assert [(q["index"], q["lattice_index"], q["h21"]) for q in line["polytopes"]] == [
        (5, 1, 101), (3, 5, 21)]
    ideal = line["pf_ideal"]
    assert list(ideal) == ["mum_point", "status", "route", "filled", "c3", "fingerprint", "orders",
                           "basis_terms"]
    assert (ideal["mum_point"], ideal["status"], ideal["orders"]) == (0, "proven", [4])
    assert ideal["basis_terms"] == ec.MODELS["quintic"]["operators"]
    (mp,) = line["mum_points"]
    assert list(mp) == MUM_POINT
    assert (mp["charges"], mp["negative"], mp["mori_coords"]) == ([[-5, 1, 1, 1, 1, 1]], [0], [[1]])
    assert (mp["chart_choice"], mp["chart_choice_from"]) == ({"method": "min_degree", "index": 0}, "record")
    phase = mp["phase"]
    assert list(phase) == ["found_by", "simplices", "heights", "two_faces", "mori_cone_cap"]
    assert phase["found_by"] == "default" and phase["mori_cone_cap"] == [[1]]
    assert phase["simplices"] == [[0] + list(s) for s in itertools.combinations(range(1, 6), 4)]
    assert phase["two_faces"] == [list(t) for t in itertools.combinations(range(1, 6), 3)]
    assert len(phase["heights"]) == 6
    cover, quotient = mp["polytopes"]
    for q in (cover, quotient):
        assert list(q) == POLYTOPE and list(q["checks"]) == CHECKS
        assert ec.annihilates(mp["charges"], q["points"]) and q["points"][0] == [0, 0, 0, 0]
        assert q["checks"]["transversality"] == {"checked": 0, "failed": 0, "vacuous": 0}     # order 4
        assert all(q["checks"][k] is True for k in CHECKS if k not in ("transversality", "chi_expected"))
    assert (cover["kappa"], cover["c2_J"], cover["chi"], cover["found_by"]) == (
        [[0, 0, 0, 5]], [50], -200, "default")
    assert (quotient["kappa"], quotient["c2_J"], quotient["chi"]) == ([[0, 0, 0, 1]], [10], -40)
    assert quotient["found_by"] == "representative" and quotient["checks"]["chi_expected"] == -40
    assert list(mp["checks"]) == ["chart_relation_index", "cover_is_p_times", "record_agrees"]
    assert mp["checks"]["chart_relation_index"] == 1 and mp["checks"]["cover_is_p_times"] == P_TIMES
    assert list(mp["checks"]["record_agrees"]) == ["mori_coords", "c3_kappa", "kappa_concise"]
    assert mp["checks"]["record_agrees"]["mori_coords"] is True
    assert line["provenance"] == {
        "record": {"finished_ts": 1.0, "status": "proven", "toricpf": "0",
                   "code": "selftest (no source hash: before r3.7)", "file": "records.jsonl"},
        "export": OPTS["export"]}


def test_a_quotient_whose_points_come_in_another_order(cytools, monkeypatch):
    """The bicubic's Z/3 quotient: CYTools orders its points otherwise than the chart's columns,
    so the columns are matched by a linear map, the points are listed in the columns' order, and
    it is triangulated with the cover's simplices; its numbers are the cover's divided by 3."""
    line = _line("bicubic")
    mp = line["mum_points"][0]
    cover, quotient = mp["polytopes"]
    assert (cover["index"], cover["columns_matched"], quotient["index"], quotient["columns_matched"]) == \
        (30, False, 16, True)
    polytope = cytools.Polytope(line["polytopes"][1]["vertices"])
    own = [tuple(x) for x in polytope.points_not_interior_to_facets().tolist()]
    assert not ec.annihilates(mp["charges"], own)
    assert sorted(own) == sorted(tuple(x) for x in quotient["points"])
    assert ec.annihilates(mp["charges"], quotient["points"])
    assert ec.annihilates(mp["charges"], cover["points"])
    assert quotient["found_by"] == "representative" and cytools.CALLS == ["default", "simplices"]
    assert (cover["kappa"], cover["c2_J"], cover["chi"]) == ([[0, 0, 1, 3], [0, 1, 1, 3]], [36, 36], -162)
    assert (quotient["kappa"], quotient["c2_J"], quotient["chi"]) == (
        [[0, 0, 1, 1], [0, 1, 1, 1]], [12, 12], -54)
    assert [q["h21"] for q in line["polytopes"]] == [83, 29]
    assert mp["checks"]["cover_is_p_times"] == P_TIMES
    assert cover["checks"]["transversality"] == quotient["checks"]["transversality"] == \
        {"checked": 2, "failed": 0, "vacuous": 0}
    assert all(q["checks"]["same_two_faces_as_representative"] is True for q in (cover, quotient))
    # a lattice_index that is not the quotient's: the cover is then not "p times" it
    wrong = _line("bicubic", cls={"polytopes": [dict(q, h21=None, lattice_index=k)
                                               for q, k in zip(ec.MODELS["bicubic"]["polytopes"], (1, 2))]})
    assert wrong["mum_points"][0]["checks"]["cover_is_p_times"] == {
        "kappa": False, "c2_J": False, "chi": False}
    # a CYTools that cannot take simplices: the quotient's own default triangulation, the same phase
    take = cytools.Polytope.triangulate

    def no_simplices(self, **kw):
        if kw.get("simplices") is not None:
            raise TypeError("triangulate() got an unexpected keyword argument 'simplices'")
        return take(self, **kw)
    monkeypatch.setattr(cytools.Polytope, "triangulate", no_simplices)
    q = _line("bicubic")["mum_points"][0]["polytopes"][1]
    assert q["found_by"] == "default" and q["kappa"] == quotient["kappa"]
    assert q["checks"]["same_two_faces_as_representative"] is True
    assert q["checks"]["passed_over"] == [
        ["representative", "TypeError: triangulate() got an unexpected keyword argument 'simplices'"]]


def test_the_phase_of_the_chart_is_found(cytools, monkeypatch):
    """A polytope with two phases, a chart in each.  The default triangulation is one phase's;
    the other chart's phase comes from heights lifted from the chart, or from the search."""
    cd, ab = (_line(f"flop, diagonal {x}")["mum_points"][0] for x in ("c-d", "a-b"))
    assert cd["phase"]["found_by"] == "default" and "passed_over" not in cd["polytopes"][0]["checks"]
    assert ab["phase"]["found_by"] == ab["polytopes"][0]["found_by"] == "heights"
    assert ab["polytopes"][0]["checks"]["passed_over"] == [
        ["default", "1 of 2 operators fail transversality"]]
    assert ab["phase"]["two_faces"] != cd["phase"]["two_faces"] and ab["charges"] != cd["charges"]
    for mp in (cd, ab):                                 # each phase in its own chart: the same numbers
        (q,) = mp["polytopes"]
        assert (q["kappa"], q["c2_J"], q["chi"]) == ([[0, 1, 1, 4], [1, 1, 1, 8]], [24, 56], -168)
        assert mp["phase"]["mori_cone_cap"] in ([[1, 0], [0, 1]], [[0, 1], [1, 0]])
        assert mp["checks"]["record_agrees"]["mori_coords"] is True
        assert mp["checks"]["cover_is_p_times"] is None
        on = ec.facets_through(q["points"], [list(v) for v in ec._FLOP.values()])
        assert ec.heights_give(mp["phase"]["simplices"], mp["phase"]["heights"], q["points"], on)
        assert ec.two_face_triangles(mp["phase"]["simplices"], on) == mp["phase"]["two_faces"]
    other = [cd["phase"]["simplices"], ab["phase"]["simplices"]]
    points = cd["polytopes"][0]["points"]
    on = ec.facets_through(points, [list(v) for v in ec._FLOP.values()])
    assert not ec.heights_give(other[1], cd["phase"]["heights"], points, on)
    searched = _line("flop, diagonal a-b", candidates=("default", "search"))["mum_points"][0]
    assert searched["phase"]["found_by"] == "search 1"
    assert searched["phase"]["simplices"] == ab["phase"]["simplices"]
    # neither heights nor TOPCOM: no phase; the chart, the points and the reasons stay
    for max_tri, more in ((50, [["search", "FileNotFoundError: [Errno 2] No such file or directory: "
                                 "'topcom-points2finetriangs'"]]), (0, [])):
        monkeypatch.setattr(cytools, "TOPCOM", False)
        line = _line("flop, diagonal a-b", candidates=("default", "search"), max_tri=max_tri)
        (mp,), (q,) = line["mum_points"], line["mum_points"][0]["polytopes"]
        assert mp["phase"] is None and mp["charges"] == ab["charges"]
        assert q["points"] == ab["polytopes"][0]["points"]
        assert (q["found_by"], q["kappa"], q["c2_J"], q["chi"]) == (None, None, None, None)
        assert q["checks"] == {"passed_over": [["default", "1 of 2 operators fail transversality"]] + more}
        assert mp["checks"]["record_agrees"] == {"mori_coords": None, "c3_kappa": None, "kappa_concise": None}


def test_a_phase_that_is_not_the_record_s(cytools):
    """mori_coords that are not the cap of any candidate: the first candidate that passes the six
    checks is taken, and record_agrees says so."""
    mp = _line("octic", record={"mori_coords": [[1, 0], [1, 1]]})["mum_points"][0]
    assert mp["phase"]["found_by"] == "default"
    assert mp["phase"]["mori_cone_cap"] in ([[1, 0], [0, 1]], [[0, 1], [1, 0]])
    assert mp["checks"]["record_agrees"]["mori_coords"] is False and mp["mori_coords"] == [[1, 0], [1, 1]]
    assert mp["polytopes"][0]["kappa"] == [[0, 0, 0, 8], [0, 0, 1, 4]]
    assert "passed_over" not in mp["polytopes"][0]["checks"]
    # the same rays in another order and not primitive: the same cone
    mp = _line("octic", record={"mori_coords": [[0, 3], [2, 0]]})["mum_points"][0]
    assert mp["checks"]["record_agrees"]["mori_coords"] is True
    # no mori_coords: nothing to compare
    mp = _line("octic", record={"mori_coords": None})["mum_points"][0]
    assert mp["phase"]["found_by"] == "default" and mp["checks"]["record_agrees"]["mori_coords"] is None


def test_record_agrees(cytools, monkeypatch):
    """c3(kappa) and conciseness of the phase's kappa against the record's, and against the
    default-run record's where the current record has none; null without python-flint."""
    monkeypatch.setattr(_common, "import_pf", lambda: (_ for _ in ()).throw(ModuleNotFoundError("flint")))
    assert _line("octic")["mum_points"][0]["checks"]["record_agrees"] == {
        "mori_coords": True, "c3_kappa": None, "kappa_concise": None}
    monkeypatch.setattr(ec, "_PF", [])
    monkeypatch.setattr(_common, "import_pf", lambda: (FAKE_PF, None, None))

    def agrees(name, **kw):
        return _line(name, **kw)["mum_points"][0]["checks"]["record_agrees"]
    yes = {"mori_coords": True, "c3_kappa": True, "kappa_concise": True}
    for name in ("bicubic", "octic", "flop, diagonal c-d", "flop, diagonal a-b"):
        assert agrees(name) == yes, name
    assert agrees("quintic") == dict(yes, c3_kappa=None)             # h11 = 1: no c3(kappa) recorded
    assert agrees("octic", record={"c3_kappa": 0, "kappa_concise": False}) == dict(
        yes, c3_kappa=False, kappa_concise=False)
    none = {"c3_kappa": None, "kappa_concise": None, "chart_choice": None}
    assert agrees("octic", record=none) == dict(yes, c3_kappa=None, kappa_concise=None)
    assert agrees("octic", record=none, inherit={"c3_kappa": 1, "kappa_concise": True}) == yes
    assert agrees("octic", record=none, inherit={"c3_kappa": 2, "kappa_concise": True}) == dict(
        yes, c3_kappa=False)
    # chart_choice from the default-run record, and marked so
    choice = {"method": "min_degree", "index": 3}
    mp = _line("octic", record=none, inherit={"chart_choice": choice})["mum_points"][0]
    assert (mp["chart_choice"], mp["chart_choice_from"]) == (choice, "default-run record")
    mp = _line("octic", record=none,
               inherit={"chart_choice": choice, "from": {"chart_choice": "earlier record"}})["mum_points"][0]
    assert mp["chart_choice_from"] == "earlier record"
    mp = _line("octic", record=none)["mum_points"][0]
    assert (mp["chart_choice"], mp["chart_choice_from"]) == (None, None)


def test_record_agrees_with_toricpf(cytools):
    """The same with toricpf's own c3_from_kappa and kappa_is_concise."""
    pytest.importorskip("flint")
    for name in ("bicubic", "octic", "flop, diagonal a-b"):
        assert _line(name)["mum_points"][0]["checks"]["record_agrees"] == {
            "mori_coords": True, "c3_kappa": True, "kappa_concise": True}, name
    assert _line("quintic")["mum_points"][0]["checks"]["record_agrees"] == {
        "mori_coords": True, "c3_kappa": None, "kappa_concise": True}


def test_labels_and_an_older_cytools(cytools, monkeypatch):
    """CYTools names points by labels, which need not be their positions, and an older one has no
    simplices(as_indices=): the lines are the same."""
    names = ("bicubic", "flop, diagonal a-b")
    plain = [_line(name) for name in names]
    monkeypatch.setattr(cytools, "LABEL_SHIFT", 10)
    octic = cytools.Polytope(ec.MODELS["octic"]["polytopes"][0]["vertices"])
    assert octic.labels_not_facet == (0, 11, 12, 13, 14, 15, 16)
    assert [_line(name) for name in names] == plain
    monkeypatch.setattr(cytools, "SIMPLICES_AS_INDICES", False)
    assert [_line(name) for name in names] == plain
    monkeypatch.setattr(cytools, "LABEL_SHIFT", 0)
    assert [_line(name) for name in names] == plain


def test_without_a_cap_and_with_wrong_heights(cytools, monkeypatch):
    """What CYTools cannot give is null, with a note; the phase then rests on transversality."""
    monkeypatch.setattr(cytools, "WRONG_HEIGHTS", True)
    mp = _line("octic")["mum_points"][0]
    assert mp["phase"]["heights"] is None and mp["polytopes"][0]["kappa"] == [[0, 0, 0, 8], [0, 0, 1, 4]]
    assert mp["polytopes"][0]["checks"]["notes"] == ["heights: CYTools' heights do not give these simplices"]
    monkeypatch.setattr(cytools, "WRONG_HEIGHTS", False)
    monkeypatch.setattr(cytools, "MORI_CONE_CAP", False)
    mp = _line("octic")["mum_points"][0]
    (q,) = mp["polytopes"]
    assert mp["phase"]["found_by"] == "default" and mp["phase"]["mori_cone_cap"] is None
    assert q["checks"]["mori_cone_cap_in_orthant"] is None and q["kappa"] == [[0, 0, 0, 8], [0, 0, 1, 4]]
    assert q["checks"]["notes"] == [
        "mori_cone_cap: AttributeError: 'CalabiYau' object has no attribute 'mori_cone_cap'"]
    assert mp["checks"]["record_agrees"]["mori_coords"] is None
    wrong = _line("flop, diagonal a-b")["mum_points"][0]            # the other phase fails transversality
    assert wrong["phase"]["found_by"] == "heights"
    mp = _line("quintic")["mum_points"][0]                           # order 4: nothing to tell the phase by
    assert mp["phase"] is None and mp["polytopes"][0]["checks"] == {"passed_over": [
        ["default", "no Mori cone cap, and no operator to check transversality with"],
        ["heights", "the phase of an earlier candidate"]]}


def test_open_classes(cytools):
    cls, rec = ec.model_class("octic")
    line = ec.class_line(cls, None, None, OPTS)                               # no record at all
    assert line["mum_points"] == [] and line["provenance"]["record"] is None
    assert set(line["pf_ideal"].values()) == {None} and line["polytopes"][0]["h21"] == 86
    timeout = {"glsm_id": cls["glsm_id"], "status": "timeout", "finished_ts": 3.0,
               "environment": {"git": "abc"}}
    line = ec.class_line(cls, timeout, {}, OPTS, "records.jsonl")              # a record without a chart
    assert line["mum_points"] == [] and line["pf_ideal"]["mum_point"] is None
    assert line["pf_ideal"]["status"] == "timeout" and line["provenance"]["record"]["finished_ts"] == 3.0
    open_ = _line("octic", record={"status": "not proven", "basis_terms": ec.MODELS["octic"]["operators"][:1],
                                   "orders": [2], "filled": False, "route": None})
    (mp,) = open_["mum_points"]                                               # a chart, and what was found
    assert open_["pf_ideal"]["status"] == "not proven" and mp["polytopes"][0]["chi"] == -168
    assert mp["polytopes"][0]["checks"]["transversality"] == {"checked": 1, "failed": 0, "vacuous": 0}
    bare = _line("octic", record={"status": "timeout", "basis_terms": None})["mum_points"][0]
    assert bare["phase"]["found_by"] == "default"
    assert bare["polytopes"][0]["kappa"] == [[0, 0, 0, 8], [0, 0, 1, 4]]
    Q = rec["charges"]                                                         # columns in another order
    swapped = [row[:1] + row[2:] + row[1:2] for row in Q]
    mp = _line("octic", record={"charges": swapped})["mum_points"][0]
    assert mp["phase"] is None and mp["charges"] == swapped and mp["checks"]["chart_relation_index"] == 1
    assert mp["polytopes"] == [{"index": 1, "points": None, "columns_matched": None, "found_by": None,
                                "kappa": None, "c2_J": None, "chi": None, "checks": {"passed_over": [
                                    ["chart", "the chart's columns are not the representative's points in "
                                              "CYTools' order"]]}}]
    mp = _line("octic", record={"charges": [[2 * x for x in Q[0]], Q[1]]})["mum_points"][0]
    assert mp["checks"]["chart_relation_index"] == 2 and mp["phase"] is None      # not a Z-basis
    assert "not an integer combination" in mp["polytopes"][0]["checks"]["passed_over"][0][1]
    ci = _line("octic", record={"negative": [0, 1]})["mum_points"][0]
    assert ci["phase"] is None
    assert "complete intersection" in ci["polytopes"][0]["checks"]["passed_over"][0][1]
    with pytest.raises(ValueError, match="h21 = 85 in glsm_classes.json, 86 by CYTools"):
        _line("octic", cls={"polytopes": [dict(ec.MODELS["octic"]["polytopes"][0], h21=85)]})
    wrong = json.loads(json.dumps(ec.MODELS["octic"]["operators"]))
    assert wrong[0][0] == [[0, 0], [0, 2], "1"]
    wrong[0][0][1] = [2, 0]                                  # theta_1^2 for theta_2^2 at z = 0
    mp = _line("octic", record={"basis_terms": wrong})["mum_points"][0]
    assert mp["phase"] is None and mp["polytopes"][0]["checks"]["passed_over"] == [
        ["default", "1 of 2 operators fail transversality"], ["heights", "the phase of an earlier candidate"]]


def test_why_names_no_folder():
    e = FileNotFoundError(2, "No such file or directory: '/Users/someone/miniforge3/envs/x/bin/topcom'")
    assert ec._why(e) == "FileNotFoundError: [Errno 2] No such file or directory: 'topcom'"
    assert ec._why(ec.Reject("kappa is 1/2 of it")) == "kappa is 1/2 of it"
    assert len(ec._why(ValueError("x" * 1000))) == 300


# ---------------------------------------------------------------- the ledgers

def test_scan_ledgers(tmp_path):
    """The current record of a class (the latest finished_ts, a later line winning a tie), and
    what an earlier record of generate_pf.py in the same chart hands down."""
    X, Y = [[-5, 1, 1, 1, 1, 1]], [[-10, 2, 2, 2, 2, 2]]
    choice = {"method": "min_degree", "index": 2}

    def rec(g, ts, charges=X, options=None, **kw):
        return dict({"glsm_id": g, "finished_ts": ts, "charges": charges, "status": "proven",
                     "options": options or {"timeout": 7200.0}, "environment": {"git": "abc"}}, **kw)
    outside = {"targeted": {"label": "S"}}
    d = tmp_path / "h11_1"
    d.mkdir()
    main = [rec("a", 1.0, chart_choice=choice, c3_kappa=1, kappa_concise=True, status="not proven"),
            rec("a", 2.0, options=outside),
            rec("b", 1.0, options={"box_max": 4}, chart_choice=choice, c3_kappa=0),
            rec("b", 2.0, options=outside),
            rec("c", 1.0, charges=Y, chart_choice=choice, c3_kappa=1),          # another chart
            rec("c", 2.0, options=outside),
            rec("d", 5.0, status="timeout"), rec("d", 5.0, status="proven"),     # a tie: the later line
            rec("e", 9.0, status="proven"), rec("e", 3.0, status="error"),       # the latest finished_ts
            rec("f", 1.0, options={"box_max": 4}, c3_kappa=5),
            rec("f", 2.0, c3_kappa=1, status="not proven"),                      # the default run's wins
            rec("f", 3.0, options=outside)]
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in main) + "\n{cut")
    (d / "records.shard-0-of-2.jsonl").write_text(json.dumps(rec("g", 1.0)) + "\n")
    cur = ec.scan_ledgers(d)
    assert set(cur) == set("abcdefg")
    got = {g: ec.read_record(c["file"], c["offset"]) for g, c in cur.items()}
    assert [got[g]["finished_ts"] for g in "abcdefg"] == [2.0, 2.0, 2.0, 5.0, 9.0, 3.0, 1.0]
    assert got["d"]["status"] == "proven" and got["e"]["status"] == "proven"
    assert Path(cur["g"]["file"]).name == "records.shard-0-of-2.jsonl" and cur["a"]["finished_ts"] == 2.0
    assert cur["a"]["inherit"] == {"chart_choice": choice, "c3_kappa": 1, "kappa_concise": True, "from": {
        "chart_choice": "default-run record", "c3_kappa": "default-run record",
        "kappa_concise": "default-run record"}}
    assert cur["b"]["inherit"] == {"chart_choice": choice, "c3_kappa": 0, "from": {
        "chart_choice": "earlier record", "c3_kappa": "earlier record"}}
    assert cur["c"]["inherit"] == {"from": {}} and cur["g"]["inherit"] == {"from": {}}
    assert cur["f"]["inherit"] == {"c3_kappa": 1, "from": {"c3_kappa": "default-run record"}}


# ---------------------------------------------------------------- a folder

def _six(tmp_path, n=2):
    """Four models with a chart, a class without a record and one whose record has no chart."""
    entries = _models("flop, diagonal a-b", "bicubic", "octic", "flop, diagonal c-d")
    timeout = {"glsm_id": "f" * 12, "status": "timeout", "finished_ts": 2.0}
    for g, recs in (("e" * 12, []), ("f" * 12, [timeout])):
        entries.append((dict(ec.model_class("octic", glsm_id=g)[0]), recs))
    return _folder(tmp_path, n, entries), entries


def test_export_a_folder(cytools, tmp_path, monkeypatch):
    """classes.jsonl: one line per class, sorted; a second run does nothing; a class whose record
    changed and the classes of --only are computed again; an error leaves the file as it was and
    is retried."""
    d, entries = _six(tmp_path)
    said = []
    assert ec.export(2, tmp_path, opts=OPTS, say=said.append) == 0
    final, partial = d / "classes.jsonl", d / "classes.partial.jsonl"
    lines = _lines(final)
    assert [x["glsm_id"] for x in lines] == [g * 12 for g in "abcdef"] and not partial.exists()
    for (cls, recs), line in zip(entries, lines):
        want = ec.class_line(cls, recs[-1] if recs else None, {"from": {}} if recs else None, OPTS,
                             "records.jsonl" if recs else None)
        assert line == json.loads(json.dumps(want))
    text = "\n".join(said)
    assert "h11 = 2: 6 classes in " in said[0] and "0 have a line, 6 to compute on 1 process " in said[0]
    for row in ("h11 = 2: 6 of 6 classes have a line",
                "  status of the current records: None 1, proven 4, timeout 1; without a record: 1",
                "  with a chart: 4; without (mum_points empty): 2",
                "  phase found by: default 3, heights 1",
                "  polytopes: 5 in 4 classes (1 classes with more than one); found by: default 3, heights 1, "
                "representative 1; columns matched for 1",
                "  cover = p x quotient (kappa, c2.J, chi): 1 of 1 classes",
                "  chart a Z-basis of the relations (index 1): 4 of 4",
                "  c2.J as CYTools' second_chern_class: 5 of 5 polytopes",
                "  triangles on the 2-faces as CYTools' simplices(on_faces_dim=2): 5 of 5 polytopes",
                "  chi(O(J_a)) integral: 5 of 5; a class's polytopes in one phase: 5 of 5",
                "  heights that give the simplices: 4 of 4 phases",
                "  chart_choice from: record 4",
                "  candidates passed over, and why:",
                "    1 x default: 1 of 2 operators fail transversality"):
        assert row in said, row
    assert "  the record agrees: mori_coords 4 of 4; c3_kappa " in text and f"  -> {final}" in said[-1]
    assert "computed in this run: 6 classes" in text and "ERROR" not in text and "another version" not in text
    # nothing to do: the file is not touched
    before = (final.read_bytes(), final.stat().st_mtime_ns)
    said.clear()
    assert ec.export(2, tmp_path, opts=OPTS, say=said.append) == 0
    assert "6 have a line, 0 to compute" in said[0] and "computed in this run" not in "\n".join(said)
    assert (final.read_bytes(), final.stat().st_mtime_ns) == before and not partial.exists()
    # a newer record for one class: that class again
    newer = dict(entries[2][1][0], finished_ts=7.0, fingerprint="newer")
    with open(d / "records.jsonl", "a") as f:
        f.write(json.dumps(newer) + "\n")
    said.clear()
    assert ec.export(2, tmp_path, opts=OPTS, say=said.append) == 0
    assert "5 have a line, 1 to compute" in said[0]
    lines = _lines(final)
    assert [x["pf_ideal"]["fingerprint"] for x in lines] == [
        "selftest", "selftest", "newer", "selftest", None, None]
    assert lines[2]["provenance"]["record"]["finished_ts"] == 7.0 and len(lines) == 6
    # --only, by a prefix; a name that is no class's
    said.clear()
    assert ec.export(2, tmp_path, opts=OPTS, only=["dd", "zz"], say=said.append) == 0
    assert said[0] == "h11 = 2: no class named zz" and "6 have a line, 1 to compute" in said[1]
    assert _lines(final) == lines
    # an error: recorded, the file as it was; the next run takes up that class alone
    whole = ec.class_line

    def fails(cls, *a, **kw):
        if cls["glsm_id"] == "b" * 12:
            raise RuntimeError("no such luck with /Users/someone/toricpf-core/scripts/x.py")
        return whole(cls, *a, **kw)
    monkeypatch.setattr(ec, "class_line", fails)
    before = final.read_bytes()
    said.clear()
    assert ec.export(2, tmp_path, opts=OPTS, rerun=True, say=said.append) == 1
    text = "\n".join(said)
    assert "  ERROR bbbbbbbbbbbb: RuntimeError: no such luck with x.py [_job, line " in text
    assert "someone" not in text
    assert "h11 = 2: 5 of 6 classes have a line; 1 ended in an error" in said
    assert "NOT COMPLETE: 1 classes have no line; what is done is in classes.partial.jsonl" in said[-1]
    assert final.read_bytes() == before and len(partial.read_text().splitlines()) == 6
    error = json.loads(partial.read_text().splitlines()[1])["error"]
    assert error.startswith("RuntimeError: no such luck with x.py [")
    monkeypatch.setattr(ec, "class_line", whole)
    with open(partial, "a") as f:
        f.write('{"schema": "toricpf-classes/1", "glsm_id": "cccc')            # a line cut short by a kill
    said.clear()
    assert ec.export(2, tmp_path, opts=OPTS, say=said.append) == 0
    assert "5 have a line, 1 to compute" in said[0]
    assert _lines(final) == lines and not partial.exists()
    # lines of another version of the script: said, and left to --rerun
    said.clear()
    assert ec.export(2, tmp_path, opts={"export": dict(OPTS["export"], code="other")}, say=said.append) == 0
    assert ("  6 lines were made by another version of this script (test 6; this one is other): "
            "--rerun computes them again") in said
    # a class that left glsm_classes.json: its line goes
    (d / "glsm_classes.json").write_text(json.dumps({"h11": 2, "classes": [c for c, _ in entries[:5]]}))
    assert ec.export(2, tmp_path, opts=OPTS, say=said.append) == 0
    assert [x["glsm_id"] for x in _lines(final)] == [g * 12 for g in "abcde"]
    assert ec.export(3, tmp_path, opts=OPTS, say=said.append) == 2
    assert said[-1].startswith("h11 = 3: no glsm_classes.json")


def test_export_a_cover_that_is_not_p_times_its_quotient(cytools, tmp_path):
    """Exit status 1, and the class named: an error to report, not a line to ship quietly."""
    cls, rec = ec.model_class("bicubic", glsm_id="a" * 12)
    cls["polytopes"][1]["lattice_index"] = 2
    _folder(tmp_path, 2, [(cls, [rec])])
    said = []
    assert ec.export(2, tmp_path, opts=OPTS, say=said.append) == 1
    assert "  COVER NOT p x QUOTIENT: 1: aaaaaaaaaaaa" in said
    assert "  cover = p x quotient (kappa, c2.J, chi): 0 of 1, 1 NOT classes" in said
    assert any("cover_is_p_times {'kappa': False, 'c2_J': False, 'chi': False}" in x for x in said)


def test_export_in_parallel(cytools, tmp_path, monkeypatch):
    """--cores 2: the same file from worker processes.  A worker that dies takes its class (and
    the one running beside it) down as errors, the others are kept, and the next run finishes."""
    _six(tmp_path / "serial")
    d, _ = _six(tmp_path / "parallel")
    assert ec.export(2, tmp_path / "serial", opts=OPTS, say=lambda s: None) == 0
    serial = (tmp_path / "serial" / "h11_2" / "classes.jsonl").read_bytes()
    said = []
    assert ec.export(2, tmp_path / "parallel", cores=2, opts=OPTS, say=said.append) == 0
    assert "6 to compute on 2 processes" in said[0]
    assert (d / "classes.jsonl").read_bytes() == serial
    monkeypatch.setenv("CYTOOLS_STANDIN_EXIT", json.dumps(ec.MODELS["bicubic"]["polytopes"][1]["vertices"]))
    said.clear()
    assert ec.export(2, tmp_path / "parallel", cores=2, rerun=True, opts=OPTS, say=said.append) == 1
    died = [x for x in said if x.startswith("  ERROR ")]
    assert f"  ERROR bbbbbbbbbbbb: {ec.DIED}" in died and 1 <= len(died) <= 2
    assert f"h11 = 2: {6 - len(died)} of 6 classes have a line; {len(died)} ended in an error" in said
    monkeypatch.delenv("CYTOOLS_STANDIN_EXIT")
    said.clear()
    assert ec.export(2, tmp_path / "parallel", cores=2, opts=OPTS, say=said.append) == 0
    assert f"{6 - len(died)} have a line, {len(died)} to compute" in said[0]
    assert (d / "classes.jsonl").read_bytes() == serial


def test_a_worker_leaves_no_process_behind(cytools, tmp_path, monkeypatch):
    """A worker whose library left a process running under it (joblib's stay after the step)
    kills it when it ends: the pool waits for an ending worker, which waits for its children."""
    _six(tmp_path)
    monkeypatch.setenv("CYTOOLS_STANDIN_CHILD", "120")
    t0 = time.time()
    assert ec.export(2, tmp_path, cores=2, opts=OPTS, say=lambda s: None) == 0
    assert time.time() - t0 < 60


def test_a_worker_s_settings(monkeypatch):
    """In a worker: joblib keeps to the process, and Ctrl-C is the parent's, also after a module
    that takes SIGINT back (cysignals, with CYTools) is loaded, and after each class."""
    code = textwrap.dedent(f"""
        import json, multiprocessing, os, signal, sys
        sys.path[:0] = [{str(SCRIPTS)!r}, {str(STANDIN)!r}]
        import export_classes as ec
        ec._worker_init()
        out = {{"joblib_mp": os.environ.get("JOBLIB_MULTIPROCESSING"),
               "ignored": signal.getsignal(signal.SIGINT) == signal.SIG_IGN}}
        signal.signal(signal.SIGINT, signal.default_int_handler)
        out["ran"] = ec._job({{"cls": {{"glsm_id": "x"}}, "opts": {{}}}})[0]
        out["ignored after a class"] = signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        try:
            from joblib import Parallel, delayed
        except ImportError:
            out["joblib"] = None
        else:
            out["joblib"] = [Parallel(n_jobs=2)(delayed(abs)(-k) for k in range(4)),
                             Parallel(n_jobs=2, backend="loky")(delayed(abs)(-k) for k in range(4)),
                             len(multiprocessing.active_children())]
        print(json.dumps(out))
    """)
    env = dict(os.environ, CYTOOLS_STANDIN_SIGINT="1")
    env.pop("JOBLIB_MULTIPROCESSING", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.splitlines()[-1])
    assert out["joblib_mp"] == "0" and out["ignored"] and out["ignored after a class"]
    assert out["ran"] == "x"
    if out["joblib"] is not None:                            # no processes, and no word about it
        assert out["joblib"] == [[0, 1, 2, 3], [0, 1, 2, 3], 0] and "not available" not in r.stderr


def test_main(cytools, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ec, "stop_on_signals", lambda: None)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "JOBLIB_MULTIPROCESSING"):
        monkeypatch.setenv(k, os.environ.get(k, "1"))
    _folder(tmp_path, 1, _models("quintic"))
    _folder(tmp_path, 2, _models("octic", "bicubic"))
    assert ec.main(["1", "2", "--out", str(tmp_path)]) == 0
    assert os.environ["JOBLIB_MULTIPROCESSING"] == "0"
    out = capsys.readouterr().out
    assert out.startswith("export_classes.py at ") and "all_triangulations (TOPCOM) works: True" in out
    assert "h11 = 1: 1 of 1 classes have a line" in out and "h11 = 2: 2 of 2 classes have a line" in out
    (line,) = _lines(tmp_path / "h11_1" / "classes.jsonl")
    export = line["provenance"]["export"]
    assert list(export) == ["script", "toricpf", "code", "cytools", "topcom", "date"]
    assert export["script"] == "export_classes.py" and export["topcom"] is True
    assert ec.main(["3", "--out", str(tmp_path)]) == 2
    assert ec.main(["--selftest"]) == 0 and capsys.readouterr().out.rstrip().endswith("SELFTEST PASSED")
    with pytest.raises(SystemExit):
        ec.main([])
