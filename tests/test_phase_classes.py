"""scripts/phase_classes.py and generate_pf.py's kind "triangulation": every phase of a class as an
entry the scan solves with solve(cy=...), and the comparison of those solves with the class's
record.  Run against tests/standin/cytools (real geometry of small polytopes); the solve itself
is replaced by a stand-in, so no python-flint is needed.  One test runs the script's self-test
against CYTools itself, where it is installed."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
STANDIN = Path(__file__).resolve().parent / "standin"
sys.path.insert(0, str(SCRIPTS))

import export_classes as ec  # noqa: E402
import generate_pf as gp  # noqa: E402
import phase_classes as pc  # noqa: E402

FLOP = "flop, diagonal c-d"


@pytest.fixture
def standin(monkeypatch):
    for name in [m for m in sys.modules if m == "cytools" or m.startswith("cytools.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(STANDIN))
    import cytools
    assert getattr(cytools, "STANDIN", False) or "standin" in cytools.__file__
    return cytools


def _data(tmp_path, names):
    """A records folder with the classes of `names` (h11 = 2) and their records."""
    d = tmp_path / "data" / "h11_2"
    d.mkdir(parents=True)
    classes, recs = [], []
    for k, name in enumerate(names):
        cls, rec = ec.model_class(name, glsm_id=f"{k + 10:012x}", seconds=3.0)
        classes.append(cls)
        recs.append(rec)
    (d / "glsm_classes.json").write_text(json.dumps({"h11": 2, "classes": classes}))
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return tmp_path / "data", classes, recs


def test_phases_of_the_flop_model(standin):
    cls, _ = ec.model_class(FLOP)
    found = pc.phases_of(cls)
    assert found["n_frst"] == 2 and [p["default"] for p in found["phases"]] == [True, False]
    a, b = found["phases"]
    assert a["two_faces"] != b["two_faces"] and a["simplices"] != b["simplices"]
    assert a["points"][0] == [0, 0, 0, 0] and all(s[0] == 0 for s in a["simplices"])
    # the default phase is the default triangulation's
    t = standin.Polytope(cls["polytopes"][0]["vertices"]).triangulate()
    pts = ec._points(t.polytope().points_not_interior_to_facets())
    S, two = ec._shape(t, pts, ec.facets_through(pts, cls["polytopes"][0]["vertices"]))[:2]
    assert S == a["simplices"] and two == a["two_faces"]
    one = pc.phases_of(ec.model_class("octic")[0])
    assert len(one["phases"]) == 1 and one["phases"][0]["default"]


def test_ids_and_entries(standin):
    cls, _ = ec.model_class(FLOP, glsm_id="abcdef012345")
    es = pc.phase_entries(cls, pc.phases_of(cls))
    assert [e["glsm_id"] for e in es] == ["abcdef012345000", "abcdef012345001"]
    assert all(e["class_id"] == "abcdef012345" and e["kind"] == "triangulation" for e in es)
    assert all(int(e["glsm_id"], 16) >= 0 for e in es)              # --shard reads the id as hexadecimal
    assert [e["glsm_id"] for e in pc.phase_entries(cls, pc.phases_of(cls), skip_default=True)] == ["abcdef012345001"]
    with pytest.raises(ValueError):
        pc.phase_id("a", 16 ** pc.ID_DIGITS)


def test_the_worker_solves_the_named_triangulation(standin):
    """generate_pf.py's worker hands solve() the Calabi-Yau of the entry's own triangulation, for
    each phase, and the record says which class and phase it is."""
    cls, _ = ec.model_class(FLOP)
    es = pc.phase_entries(cls, pc.phases_of(cls))
    seen = []

    def fake_solve(**kw):
        seen.append(kw)
        raise RuntimeError("stop here")

    for e in es:
        task = gp._task(e)
        assert task["kind"] == "triangulation" and task["glsm_id"] == e["glsm_id"]
        rec = gp._solve(task, {"box_max": 0, "k_max": 6}, (None, SimpleNamespace(solve=fake_solve), None))
        assert "stop here" in rec["error"]
        kw = seen[-1]
        assert "points" not in kw and "charges" not in kw
        t = kw["cy"].triangulation()
        pts = ec._points(t.polytope().points_not_interior_to_facets())
        S, two = ec._shape(t, pts, ec.facets_through(pts, cls["polytopes"][0]["vertices"]))[:2]
        assert S == e["phase"]["simplices"] and two == e["phase"]["two_faces"]
        base = gp._base(e, 2)
        assert base["class_id"] == cls["glsm_id"] and base["phase"]["index"] == e["phase"]["index"]
        assert base["kind"] == "triangulation" and base["id"] == f"h11=2/{e['glsm_id']}"
    # the two Calabi-Yaus are different phases: their Mori cone caps differ
    caps = [sorted(map(tuple, ec._int_rows(kw["cy"].mori_cone_cap(in_basis=False).rays()))) for kw in seen]
    assert caps[0] != caps[1]


def test_a_wrong_task_is_an_error(standin):
    cls, _ = ec.model_class(FLOP)
    e = pc.phase_entries(cls, pc.phases_of(cls))[1]
    task = gp._task(e)
    bad = dict(task, points=task["points"][:1] + task["points"][:0:-1])     # another order of the points
    with pytest.raises(ValueError, match="order"):
        gp._phase_cy(bad)
    # the other kinds are untouched
    assert gp._task(cls) == {"kind": "points", "vertices": cls["polytopes"][0]["vertices"],
                             "glsm_id": cls["glsm_id"]}
    assert "class_id" not in gp._base(cls, 2)


def test_write_and_compare(standin, tmp_path):
    data, classes, recs = _data(tmp_path, [FLOP, "octic", "bicubic"])
    out = tmp_path / "phases"
    said = []
    assert pc.write_phases(2, data, out, say=said.append) == 0
    F = json.loads((out / "h11_2" / "phase_classes.json").read_text())
    assert F["schema"] == pc.SCHEMA and F["n_classes"] == 3 and F["n_phases"] == 4 and len(F["classes"]) == 4
    text = (out / "h11_2" / "phase_classes.summary.txt").read_text()
    assert "phases per class: {1: 2, 2: 1}" in text and "all_triangulations (ntfe_frsts: AttributeError)" in text and "classes with more than one phase: 1" in text
    assert "worker-hours if every entry costs what its class's record did: 0.0" in text
    # the scan reads the file as its classes: every entry gives a task
    assert [gp._task(e)["kind"] for e in F["classes"]] == ["triangulation"] * 4
    # the same folder as --data is refused, and a missing h11 skipped
    assert pc.write_phases(2, data, data, say=said.append) == 2
    assert pc.write_phases(7, data, out, say=said.append) == 2

    # phase records as the scan would write them: the class's answer at each phase
    flop = next(c for c in classes if c["glsm_id"] == recs[0]["glsm_id"])
    lines = []
    for e in F["classes"]:
        a = next(r for r in recs if r["glsm_id"] == e["class_id"])
        lines.append(dict(a, glsm_id=e["glsm_id"], class_id=e["class_id"], phase=e["phase"], finished_ts=2.0))
    ledger = out / "h11_2" / "records.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in lines))
    assert pc.compare_phases(2, data, out, move=False, say=said.append) == 0
    text = (out / "h11_2" / "phase_compare.txt").read_text()
    assert "same answer: 4" in text and "DIFFERENT" not in text
    assert "classes whose c3 differs between phases (must be none): 0" in text

    # another c3 at the flop's second phase is a different answer; an unproven phase is counted apart
    lines[1] = dict(lines[1], c3=0, orders=[2])
    lines[2] = dict(lines[2], status="not proven", proven=False)
    ledger.write_text("".join(json.dumps(r) + "\n" for r in lines))
    assert pc.compare_phases(2, data, out, move=False, say=said.append) == 1
    text = (out / "h11_2" / "phase_compare.txt").read_text()
    assert "DIFFERENT ANSWER: 1" in text and "open: not proven: 1" in text and "same answer: 2" in text
    assert f"DIFFERENT {flop['glsm_id']}001 (phase 1): ['c3', 'orders']" in text
    assert "classes whose c3 differs between phases (must be none): 1" in text
    J = json.loads((out / "h11_2" / "phase_compare.json").read_text())
    assert len(J["phases"]) == 4 and J["tally"]["DIFFERENT ANSWER"] == 1

    # --skip-default, --only and the command line
    assert pc.main(["2", "--data", str(data), "--out", str(tmp_path / "p2"), "--skip-default",
                    "--only", flop["glsm_id"][:8]]) == 0
    F2 = json.loads((tmp_path / "p2" / "h11_2" / "phase_classes.json").read_text())
    assert [e["glsm_id"] for e in F2["classes"]] == [flop["glsm_id"] + "001"]


def test_parallel_and_command_line(tmp_path):
    """Two worker processes, through the command line, with the stand-in on PYTHONPATH."""
    env = dict(os.environ, PYTHONPATH=str(STANDIN))
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import export_classes as ec\n"
            "from pathlib import Path\n"
            "d = Path(sys.argv[2]) / 'h11_2'; d.mkdir(parents=True)\n"
            "cs = [ec.model_class(n, glsm_id=f'{k + 1:012x}')[0] for k, n in "
            "enumerate(['flop, diagonal c-d', 'octic', 'bicubic'])]\n"
            "(d / 'glsm_classes.json').write_text(json.dumps({'classes': cs}))\n")
    subprocess.run([sys.executable, "-c", code, str(SCRIPTS), str(tmp_path / "data")], check=True, env=env)
    r = subprocess.run([sys.executable, str(SCRIPTS / "phase_classes.py"), "2", "--data", str(tmp_path / "data"),
                        "--out", str(tmp_path / "out"), "--cores", "2"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "3 classes, 4 phases, 4 entries written" in r.stdout


def test_selftest_with_cytools():
    pytest.importorskip("flint")                      # the real environment: CYTools and TOPCOM too
    cytools = pytest.importorskip("cytools")
    if "standin" in (cytools.__file__ or ""):
        pytest.skip("the stand-in, not CYTools")
    assert pc.selftest(say=lambda *a: None)


def test_ntfe_frsts_is_used_when_cytools_has_it(standin, monkeypatch):
    """One FRST per 2-face class from Polytope.ntfe_frsts gives the same phases; --frsts ntfe
    without it is an error, --frsts all does not ask for it."""
    cls, _ = ec.model_class(FLOP)
    want = pc.phases_of(cls, frsts="all")
    assert want["how"] == "all_triangulations"
    with pytest.raises(AttributeError):
        pc.phases_of(cls, frsts="ntfe")
    monkeypatch.setattr(standin.Polytope, "ntfe_frsts", lambda self: self.all_triangulations(only_star=True, as_list=True),
                        raising=False)
    got = pc.phases_of(cls)
    assert got["how"] == "ntfe_frsts" and got["phases"] == want["phases"]


def test_orbits_under_the_automorphisms_of_the_points(standin, tmp_path):
    """The flop model's two phases are exchanged by an automorphism of its points: one orbit, and
    --orbits writes one entry for it.  The quintic's points have the 120 permutations."""
    cls, _ = ec.model_class(FLOP, glsm_id="abcdef012345")
    found = pc.phases_of(cls)
    assert [ph["orbit"] for ph in found["phases"]] == [[0, 1], [0, 1]] and found["n_automorphisms"] > 1
    assert [e["glsm_id"] for e in pc.phase_entries(cls, found, orbits=True)] == ["abcdef012345000"]
    assert len(pc.phase_entries(cls, found)) == 2
    q = ec.model_class("quintic")[0]
    pts = pc.phases_of(q)["phases"][0]["points"]
    perms = pc.point_automorphisms(pts)
    assert len(perms) == 120 and all(g[0] == 0 for g in perms)
    # a phase no automorphism moves is its own orbit
    assert pc.phase_orbits([{"index": 0, "two_faces": [[1, 2, 3]]}, {"index": 1, "two_faces": [[1, 2, 4]]}],
                           [list(range(6))]) == [[0], [1]]
    data, classes, recs = _data(tmp_path, [FLOP, "octic"])
    assert pc.main(["2", "--data", str(data), "--out", str(tmp_path / "o"), "--orbits"]) == 0
    text = (tmp_path / "o" / "h11_2" / "phase_classes.summary.txt").read_text()
    assert "2 classes, 3 phases, 2 entries written (one phase per orbit)" in text
    assert "phases up to automorphisms of the points (orbits): 2; per class: {1: 2}" in text
