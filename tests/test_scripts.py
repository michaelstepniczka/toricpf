"""The reporting scripts (scripts/): pure record handling, no solve.  compare_ledgers (what is
the answer and what is presentation), scan_report (the code-version table, the capped lists, the
setup split of a mixed ledger), _common.code_version, lattice_support's labels, and the helpers
that bench_ladder and solve_one print with."""
import io
import json
import sys
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import _common  # noqa: E402
import compare_ledgers  # noqa: E402
import scan_report  # noqa: E402

OLD_ENV = {"git": "370bcd7"}
NEW_ENV = {"git": "7099a17", "git_dirty": False, "src_sha": "abc123def456"}
CHART = [[-4, 1, 1, 1, 1, 0, 0], [0, 0, 0, 1, 1, -1, -1]]     # h11 = 2 (the records' default)


def _chart(h):
    """A charge matrix with h rows (for the shape: proof_problems checks rows and variables)."""
    return CHART if h == 2 else [[-1] + [int(j == i) for j in range(h)] for i in range(h)]


def _rec(gid, *, status="proven", env=OLD_ENV, seconds=10.0, ts=1.0, **kw):
    """A record as the ledgers hold it: by default a proven h11 = 2 class (the octic's counts)
    with one operator, so that _common.proof_problems has nothing to say about it."""
    h = kw.get("h11", 2)
    r = {"glsm_id": gid, "status": status, "seconds": seconds, "environment": dict(env),
         "finished_ts": ts, "finished": "2026-10-31T12:00:00-0400", "h11": h,
         "charges": _chart(h), "proven": status == "proven", "route": "filtration",
         "filled": True, "dims": {"2": [1, 1], "3": [4, 4]}, "c3": 0, "orders": [2],
         "z_degrees": [1], "n_terms": [4], "fingerprint": "f00d",
         "basis_terms": [[[[0] * h, [2] + [0] * (h - 1), "1"]]]}
    if status != "proven":
        for k in ("route", "filled", "dims", "c3", "orders", "z_degrees", "n_terms", "fingerprint",
                  "basis_terms"):
            r.pop(k)
    r.update(kw)
    return r


def test_code_version():
    assert _common.code_version(_rec("a")) == "370bcd7 (no source hash: before r3.7)"
    assert _common.code_version(_rec("a", env=NEW_ENV)) == "7099a17 src abc123def456"
    dirty = dict(NEW_ENV, git_dirty=True)
    assert _common.code_version(_rec("a", env=dirty)) == "7099a17+dirty src abc123def456"
    assert _common.code_version({}) == "? (no source hash: before r3.7)"


def test_derived_environment(monkeypatch):
    """targeted_solve.py records the code that ran, not the input record's (it copied it until
    4 Nov), and keeps the input record's commit as known_ops_from."""
    monkeypatch.setattr(_common, "environment", lambda mods=None: dict(NEW_ENV, host="here"))
    env = _common.derived_environment(None, "targeted_solve.py", _rec("a"))
    assert env == dict(NEW_ENV, host="here", script="targeted_solve.py", known_ops_from="370bcd7")
    assert _common.derived_environment(None, "x.py", {})["known_ops_from"] is None
    assert _common.code_version({"environment": env}) == "7099a17 src abc123def456"


def test_compare_z_degrees_are_presentation():
    a, b = _rec("a"), _rec("a", z_degrees=[3])
    d = compare_ledgers.compare(a, b)
    assert d["answer"] == [] and "z_degrees" in d["presentation"]


def test_compare_fingerprint_needs_the_same_chart():
    a, b = _rec("a"), _rec("a", fingerprint="beef")
    assert compare_ledgers.compare(a, b)["answer"] == ["fingerprint"]
    c = _rec("a", fingerprint="beef", charges=[[-5, 1, 1, 1, 1, 1], [0, 1, -1, 0, 0, 0]])
    d = compare_ledgers.compare(a, c)
    assert d["answer"] == [] and "chart" in d["presentation"]
    e = _rec("a", fingerprint=None)
    assert compare_ledgers.compare(a, e)["answer"] == []


def test_compare_fingerprint_after_a_chart_hop():
    """A record that hopped (--chart-hop, r3.10j) is in another chart, but carries its basis's
    fingerprint moved back into the chart it started in: that one is compared with a record
    written there, both ways round; a hop from yet another chart compares nothing."""
    other = [[-5, 1, 1, 1, 1, 1], [0, 1, -1, 0, 0, 0]]
    a = _rec("a")

    def hopped(fp, first=CHART):
        return _rec("a", fingerprint="beef", charges=other,
                    chart_choice={"method": "hop", "first_charges": first,
                                  "fingerprint_first_chart": fp})
    for b in (hopped("f00d"), hopped("dead"), hopped("dead", first=other[:1] + [[1, 0]])):
        same = (b["chart_choice"]["fingerprint_first_chart"] == "f00d"
                or b["chart_choice"]["first_charges"] != CHART)
        for x, y in ((a, b), (b, a)):
            d = compare_ledgers.compare(x, y)
            assert d["answer"] == ([] if same else ["fingerprint"]) and "chart" in d["presentation"]


def test_compare_moves_a_basis_into_the_other_chart():
    """1.0.0rc1: two records of one class in different charts compare by fingerprint once B's
    basis is moved into A's chart (moved_fingerprint); a record's own basis gives back its
    own fingerprint; a false operator changes it; without move such a pair goes without one."""
    from toricpf.driver import solve
    from toricpf.examples import EXAMPLES
    from toricpf.ideal import chart_change_matrix
    ex = EXAMPLES["OCTIC"]
    I = solve(charges=ex["mum_charges"], mori_rays=ex["mori_rays"], verbose=False)
    cz = I.setup["cz"]
    Q = [[int(x) for x in r] for r in I.setup["charges"]]

    def terms(ops):
        return [[[list(a), list(b), str(int(c))] for a, P in g.by_z().items() for b, c in P.items()]
                for g in ops]
    A = _rec("a" * 12, charges=Q, basis_terms=terms(cz["basis"]), fingerprint=cz["fingerprint"])
    assert compare_ledgers.moved_fingerprint(A, A) == cz["fingerprint"]
    Q2 = [Q[0], [x + y for x, y in zip(Q[0], Q[1])]]          # another chart, the same lattice
    N = chart_change_matrix(Q, Q2)
    B = _rec("a" * 12, charges=Q2, fingerprint="taken in the other chart",
             basis_terms=terms([g.change_chart(N).strip_content() for g in cz["basis"]]))
    d = compare_ledgers.compare(A, B, compare_ledgers.moved_fingerprint)
    assert d["answer"] == [] and "chart" in d["presentation"]
    assert compare_ledgers.compare(A, B)["answer"] == []      # no move: no fingerprint compared
    bad = json.loads(json.dumps(B["basis_terms"]))
    bad[0][0][2] = str(int(bad[0][0][2]) + 1)
    d = compare_ledgers.compare(A, dict(B, basis_terms=bad), compare_ledgers.moved_fingerprint)
    assert d["answer"] == ["fingerprint"]
    assert compare_ledgers.moved_fingerprint(dict(B, basis_terms=None), A) is None
    promoted = dict(A, fingerprint=None)                       # proven from a checkpoint
    assert compare_ledgers._fingerprints(promoted, A, compare_ledgers.moved_fingerprint) == (
        cz["fingerprint"], cz["fingerprint"])


def test_scripts_import_their_own_checkout():
    pf, pfp, mm = _common.import_pf()
    src = (_common.REPO / "src").resolve()
    for m in (pf, pfp):
        assert Path(m.__file__).resolve().is_relative_to(src), m.__file__


def test_every_script_puts_its_checkout_first():
    """Every script that imports toricpf puts its own checkout's src first on sys.path --
    itself, through _common.import_pf, or through a sibling script it imports at module level
    that does -- so that a worktree's script runs the worktree's code, not the installed package
    of the main checkout.  compare_mathematica.py (and two scripts of the development
    package) did not before 4 Nov (the test environment's PYTHONPATH hid it)."""
    import re
    files = {p.stem: p.read_text() for p in SCRIPTS.glob("*.py")}
    imports = re.compile(r"^(?:from|import)\s+([A-Za-z_]\w*)", re.M)      # module level only

    def sets_path(name, seen):
        text = files[name]
        if '/ "src"' in text or "import_pf" in text:
            return True
        return any(m in files and m not in seen and sets_path(m, seen | {m}) for m in imports.findall(text))

    users = sorted(n for n, t in files.items() if re.search(r"^\s*(?:from|import)\s+toricpf\b", t, re.M))
    assert {"compare_mathematica", "export_kappa"} <= set(users)
    assert [n for n in users if not sets_path(n, {n})] == []


def test_compare_by_chart_split(tmp_path):
    other = [[-5, 1, 1, 1, 1, 1], [0, 1, -1, 0, 0, 0]]
    A = {f"{i:012x}": _rec(f"{i:012x}", seconds=10.0, ladder=[{"rung": "Mori", "seconds": 6.0}])
         for i in range(6)}
    B = {f"{i:012x}": _rec(f"{i:012x}", seconds=12.0, ladder=[{"rung": "Mori", "seconds": 7.0}],
                           **({"charges": other} if i >= 3 else {})) for i in range(6)}
    B[f"{5:012x}"]["charges"] = None                          # a record without its chart
    A[f"{9:012x}"], B[f"{9:012x}"] = _rec(f"{9:012x}", status="timeout"), _rec(f"{9:012x}")
    rows = compare_ledgers.by_chart(A, B, sorted(A))
    assert rows == [("same chart", 3, 30.0, 36.0, 18.0, 21.0),
                    ("chart differs", 2, 20.0, 24.0, 12.0, 14.0),
                    ("chart not recorded", 1, 10.0, 12.0, 6.0, 7.0)]
    oa, ob = _ledger(tmp_path / "a", list(A.values())), _ledger(tmp_path / "b", list(B.values()))
    buf = io.StringIO()
    argv, sys.argv = sys.argv, ["compare_ledgers.py", "1", "--out", str(oa), str(ob)]
    try:
        with redirect_stdout(buf):
            compare_ledgers.main()
    finally:
        sys.argv = argv
    text = buf.getvalue()
    assert "7 classes of h11 = 1 in both a/outputs and b/outputs" in text          # same folder names
    assert "1 DIFFERENT ANSWER" in text                                              # the timeout pair
    assert "A = a/outputs, B = b/outputs" in text
    assert "chart differs: 2 classes, A 20 s, B 24 s (B/A 1.20); ladder A 12 s, B 14 s (B/A 1.17)" in text
    assert "chart not recorded: 1 class, A 10 s" in text
    assert compare_ledgers.folder_labels([oa, oa]) == ["A", "B"]
    assert compare_ledgers.folder_labels(["x/out1", "y/out2"]) == ["out1", "out2"]
    a1 = {g: r for g, r in A.items() if g < f"{3:012x}"}
    assert compare_ledgers.by_chart(a1, B, sorted(a1)) == [("same chart", 3, 30.0, 36.0, 18.0, 21.0)]


def _ledger(tmp_path, recs):
    d = tmp_path / "outputs" / "h11_1"
    d.mkdir(parents=True)
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return tmp_path / "outputs"


def _mixed():
    recs = [_rec(f"{i:012x}", seconds=5.0 + i, ladder=[{"rung": "Mori degree <= 1", "seconds": 2.0 + i}])
            for i in range(30)]
    recs += [_rec(f"{100 + i:012x}", status="timeout", seconds=1200.0, ts=2.0) for i in range(30)]
    recs += [_rec(f"{200 + i:012x}", env=NEW_ENV, seconds=4.0, ts=3.0, setup_seconds=1.0,
                  ladder_seconds=2.5, ladder=[{"rung": "Mori degree <= 1", "seconds": 2.5}])
             for i in range(10)]
    recs += [_rec(f"{300 + i:012x}", status="timeout", env=NEW_ENV, seconds=1200.0, ts=4.0) for i in range(3)]
    return recs


def test_scan_report_versions_and_caps(tmp_path):
    out = _ledger(tmp_path, _mixed())
    text = scan_report.report([1], out, max_rows=25)
    assert "### By code version" in text
    assert "| 370bcd7 (no source hash: before r3.7) | 60 | 30 | 30 (50%)" in text
    assert "| 7099a17 src abc123def456 | 13 | 10 | 3 (23%)" in text
    assert "... and 8 more (`--max-rows 0` lists them all)" in text        # 33 timeouts, 25 shown
    assert "by code version: 370bcd7 (no source hash: before r3.7) 30, 7099a17 src abc123def456 3" in text
    assert "of these, the 10 records with setup timing" in text
    full = scan_report.report([1], out, max_rows=0)
    assert "more (`--max-rows 0`" not in full


def test_scan_report_one_version_has_no_version_table(tmp_path):
    out = _ledger(tmp_path, [_rec(f"{i:012x}") for i in range(5)])
    assert "### By code version" not in scan_report.report([1], out)


def test_lattice_support_markov_source(monkeypatch):
    pytest.importorskip("flint")
    import lattice_support as ls
    G = frozenset({(0,), (1,)})

    def fake_pf(exe, fails=False):
        def markov(Q, bound):
            if fails:
                raise RuntimeError("4ti2 aborted")
            return G if exe is None else frozenset({(0,), (1,)})
        return SimpleNamespace(graver_monomials=lambda Q, b: G, markov_monomials=markov,
                               four_ti_2_available=lambda: {"markov_exe": exe, "graver_exe": exe})
    r = {"charges": [[-2, 1, 1]], "mori_coords": [[1]]}
    assert ls._setup(r, fake_pf(None), 3)["markov_source"] == "Graver set (no 4ti2)"
    assert ls._setup(r, fake_pf("/bin/markov"), 3)["markov_source"] == "4ti2"
    s = ls._setup(r, fake_pf("/bin/markov", fails=True), 3)
    assert s["markov_source"] == "Graver set (4ti2 failed)" and s["markov_monomials"] == G


def test_lattice_support_graver_source():
    """--graver 4ti2 (r3.9f): the lengths are taken against 4ti2's whole Graver set."""
    pytest.importorskip("flint")
    import lattice_support as ls
    G3, G4 = frozenset({(0,), (1,)}), frozenset({(0,), (1,), (4,)})
    fake = SimpleNamespace(graver_monomials=lambda Q, b: G3, graver_monomials_4ti2=lambda Q, b: G4,
                           markov_monomials=lambda Q, b: G3,
                           four_ti_2_available=lambda: {"markov_exe": "/bin/markov", "graver_exe": "/bin/graver"})
    r = {"charges": [[-2, 1, 1]], "mori_coords": [[1]]}
    assert ls._setup(r, fake, 3)["graver_monomials"] == G3
    s = ls._setup(r, fake, 3, "4ti2")
    assert s["graver_monomials"] == G4 and s["graver_source"] == "4ti2"


def test_generate_pf_confirm_and_graver_source():
    """--confirm reaches the workers' backend, --graver-source reaches solve() (r3.9f)."""
    import generate_pf as gp
    calls = []
    mm = SimpleNamespace(enable=lambda **kw: calls.append(kw), set_geometry=lambda g: None)
    gp._enable_backend(mm, {"rows": "identity", "geometry": "fm", "confirm": None})
    gp._enable_backend(mm, {"rows": "identity", "geometry": "fm", "confirm": "product"})
    gp._enable_backend(mm, {"rows": "identity", "geometry": "fm", "confirm": "canonical"})
    assert calls == [{"rows": "identity", "workers": 0},
                     {"rows": "identity", "workers": 0, "confirm": "product"},
                     {"rows": "identity", "workers": 0, "confirm": "canonical"}]
    seen = {}

    def fake_solve(**kw):
        seen.update(kw)
        raise RuntimeError("stop here")

    opts = {"box_max": 0, "k_max": 6, "graver_source": "4ti2"}
    task = {"kind": "charges", "charges": [[-2, 1, 1]], "mori_rays": [[-2, 1, 1]]}
    rec = gp._solve(task, opts, (None, SimpleNamespace(solve=fake_solve), None))
    assert rec["status"] == "error" and "stop here" in rec["error"]
    assert seen["graver_source"] == "4ti2"


def test_generate_pf_r310k_options():
    """r3.10k: --graver-source 4ti2-box, --graver-radius, --graver-whole, --lattice-base and
    --graver-whole-order3 reach solve(); the record carries cz's graver_whole."""
    import generate_pf as gp
    seen = {}

    def fake_solve(**kw):
        seen.update(kw)
        raise RuntimeError("stop here")

    opts = {"box_max": 0, "k_max": 6, "graver_source": "4ti2-box",
            "graver_radius": 4, "graver_whole": "cut", "lattice_base": "whole",
            "graver_whole_order3": True}
    task = {"kind": "charges", "charges": [[-2, 1, 1]], "mori_rays": [[-2, 1, 1]]}
    rec = gp._solve(task, opts, (None, SimpleNamespace(solve=fake_solve), None))
    assert rec["status"] == "error" and "stop here" in rec["error"]
    assert (seen["graver_source"], seen["graver_radius"], seen["graver_whole"],
            seen["lattice_base"], seen["graver_whole_order3"]) == ("4ti2-box", 4, "cut", "whole", True)
    src = Path(gp.__file__).read_text(encoding="utf-8")
    assert '"graver_whole": _jsonable(cz.get("graver_whole"))' in src


def test_generate_pf_incremental():
    """Incremental elimination and its two settings reach the workers' backend: by default
    (None) the backend's own default, on since r3.10f, with the settings given;
    --incremental passes True, --no-incremental False and no settings."""
    import generate_pf as gp
    calls = []
    mm = SimpleNamespace(enable=lambda **kw: calls.append(kw), set_geometry=lambda g: None)
    base = {"rows": "identity", "geometry": "fm", "confirm": None}
    gp._enable_backend(mm, base | {"incremental": True})
    gp._enable_backend(mm, base | {"incremental": True, "incremental_step": 0.6,
                                   "incremental_mb": 8000})
    gp._enable_backend(mm, base | {"incremental": None, "incremental_step": 0.6})
    gp._enable_backend(mm, base | {"incremental": False, "incremental_step": 0.6})
    assert calls == [{"rows": "identity", "workers": 0, "incremental": True},
                     {"rows": "identity", "workers": 0, "incremental": True,
                      "incremental_step": 0.6, "incremental_mb": 8000},
                     {"rows": "identity", "workers": 0, "incremental_step": 0.6},
                     {"rows": "identity", "workers": 0, "incremental": False}]


def test_progress_logs_are_the_default(tmp_path):
    """r3.10f: a scan keeps progress logs unless told --no-progress-logs."""
    import generate_pf as gp
    assert gp._progress_dir({}, tmp_path / "a") == tmp_path / "a" / "progress"
    assert (tmp_path / "a" / "progress").is_dir()
    assert gp._progress_dir({"progress_logs": None}, tmp_path / "b") == tmp_path / "b" / "progress"
    assert gp._progress_dir({"progress_logs": True}, tmp_path / "c") == tmp_path / "c" / "progress"
    assert gp._progress_dir({"progress_logs": False}, tmp_path / "d") is None
    assert not (tmp_path / "d").exists()


def _rung_line(name, monomials, dims, seconds, c3=None):
    """A rung line as solve(verbose=True) prints it (driver.py), for read_progress."""
    sk, extra = "searched order [2]", (f", c_3 = {c3}" if c3 is not None else "")
    return (f"  ansatz {name:18s} ({monomials:3d} monomials): {sk:22s} {dims}{extra}"
            f"   [{seconds:.1f}s]")


def test_progress_log_of_a_killed_solve(tmp_path):
    """--progress-logs (r3.10e): the solve runs verbosely into progress/ID.log, and the parent
    reads from it the last rung finished into a timeout's record; a proven class's log goes,
    and without the flag nothing changes."""
    import generate_pf as gp
    seen = {}

    def fake_solve(**kw):
        seen.update(kw)
        print("seeded 7 GKZ box operators of orders [2, 4, 3, 2, 2, 4, 3]")
        print(_rung_line("Mori degree <= 1", 8, "S_2 6/10, S_3 34/44", 0.2))
        print(f"  ansatz {'+ Graver, 22':18s} ( 22 monomials): adds nothing, skipped")
        print(_rung_line("+ Graver (transported)", 83, "S_2 9/10, S_3 44/44", 12.5))
        print("  proven on '+ Graver (transported)' by the rank bound (12 = 2h+2); "
              "the ladder goes on for the filtered basis")
        print(_rung_line("+ graver^2 deg<=7", 358, "S_2 9/10, S_3 44/44", 414.4, c3=0))
        raise RuntimeError("stop here")

    opts = {"box_max": 0, "k_max": 6, "progress_dir": str(tmp_path)}
    task = {"kind": "charges", "charges": [[-2, 1, 1]], "mori_rays": [[-2, 1, 1]],
            "glsm_id": "0123456789ab"}
    out, err = sys.stdout, sys.stderr
    rec = gp._solve(task, opts, (None, SimpleNamespace(solve=fake_solve), None))
    assert (sys.stdout, sys.stderr) == (out, err)
    assert rec["status"] == "error" and "stop here" in rec["error"] and seen["verbose"] is True
    log = tmp_path / "0123456789ab.log"
    assert log.read_text().startswith("0123456789ab  started ")
    p = gp._with_progress({"status": "timeout", "seconds": 3600.0}, log)["progress"]
    assert p == {"log": "progress/0123456789ab.log", "rungs": 3, "rungs_seconds": 427.1,
                 "last_rung": "+ graver^2 deg<=7", "monomials": 358,
                 "dims": {"2": [9, 10], "3": [44, 44]}, "last_rung_seconds": 414.4,
                 "proven_rung": "+ Graver (transported)"}
    assert gp._with_progress({"status": "not proven"}, log) == {"status": "not proven"}
    assert log.exists()
    assert gp._with_progress({"status": "proven"}, log) == {"status": "proven"}
    assert not log.exists()
    assert gp._with_progress({"status": "timeout"}, log) == {"status": "timeout"}
    seen.clear()
    gp._solve(task, opts | {"progress_dir": None}, (None, SimpleNamespace(solve=fake_solve), None))
    assert seen["verbose"] is False and not log.exists()
    assert gp._task({"glsm_id": "0123456789ab", "kind": "charges", "charges": [[-2, 1, 1]],
                     "mori_rays": [[-2, 1, 1]]})["glsm_id"] == "0123456789ab"


def test_partial_records(tmp_path):
    """--partial-records (r3.11.37; on by default since r3.11.79): the worker passes
    solve(checkpoint=) a writer of progress/ID.ckpt.json; a timeout, crash or error record takes
    the operators from it (`partial`), a checkpoint with a proof makes the record proven (filled
    only with the filtration), records that have operators are left alone, and the file goes in
    every case.
    The worker records its peak memory."""
    import generate_pf as gp
    from toricpf.ideal import PFOperator
    g1 = PFOperator({((0,), (2,)): 1, ((1,), (2,)): -4, ((1,), (1,)): -2}, h=1)
    g2 = PFOperator({((0,), (3,)): 1, ((1,), (0,)): -6}, h=1)
    st = {"rung": "Mori degree <= 1", "route": None, "proven_rung": None, "rank_bound": None,
          "c3": None, "dims": {2: (1, 3), 3: (5, 10)}, "ops": [g1], "seeds_needed": [],
          "charges": [[-2, 1, 1]], "negative": [0], "mori_coords": [[1]],
          "ladder": [{"rung": "Mori degree <= 1", "monomials": 2, "searched_orders": [2],
                      "seconds": 0.5, "dims": {2: (1, 3)}, "basis": 1}], "seconds": 0.7}
    seen = {}

    def fake_solve(**kw):
        seen.update(kw)
        kw["checkpoint"](st)
        kw["checkpoint"](st | {"rung": "+ Markov", "ops": [g1, g2], "dims": {2: (2, 3), 3: (8, 10)}})
        raise RuntimeError("stop here")

    task = {"kind": "charges", "charges": [[-2, 1, 1]], "mori_rays": [[-2, 1, 1]],
            "glsm_id": "0123456789ab"}
    mods = (None, SimpleNamespace(solve=fake_solve), None)
    opts = {"box_max": 0, "k_max": 6, "progress_dir": str(tmp_path),
            "partial_records": True}
    rec = gp._solve(task, opts, mods)
    assert rec["status"] == "error" and rec["peak_rss"] in ("exact", "upper bound")
    assert rec["peak_rss_mb"] > 0
    ck = tmp_path / "0123456789ab.ckpt.json"
    saved = json.loads(ck.read_text())
    assert saved["rung"] == "+ Markov" and saved["dims"] == {"2": [2, 3], "3": [8, 10]}
    assert saved["n_basis"] == 2 and saved["orders"] == [2, 3] and saved["filled"] is False
    out = gp._with_checkpoint(rec, ck)
    assert out["status"] == "error" and len(out["basis_terms"]) == 2 and out["proven"] is False
    assert out["partial"]["killed"] == "error" and out["partial"]["rung"] == "+ Markov"
    assert out["charges"] == [[-2, 1, 1]] and not ck.exists()
    write = gp._checkpoint_writer(ck)
    write(st | {"route": "rank", "proven_rung": "Mori degree <= 1", "rank_bound": 4})
    out = gp._with_checkpoint({"status": "timeout", "seconds": 3600.0}, ck)
    assert (out["status"], out["proven"], out["route"], out["filled"]) == ("proven", True, "rank", False)
    assert out["partial"]["killed"] == "timeout" and out["proven_rung"] == "Mori degree <= 1"
    assert out["partial"]["promoted"] is True                  # audit_proofs.py lists these
    write(st | {"route": "filtration", "dims": {2: (3, 3), 3: (10, 10)}})
    out = gp._with_checkpoint({"status": "crashed", "exitcode": -9}, ck)
    assert (out["status"], out["filled"]) == ("proven", True) and out["exitcode"] == -9
    # r3.11.76: an error is never made proven by its checkpoint
    # -- the exception can be the one withdrawing the proof (Theorem 'cz': hypotheses fail) --
    # but it keeps the operators; nor is a checkpoint whose basis awaits certificates
    write(st | {"route": "rank", "proven_rung": "Mori degree <= 1", "rank_bound": 4})
    out = gp._with_checkpoint({"status": "error", "error": "RuntimeError: ... hypotheses fail"}, ck)
    assert (out["status"], out["proven"], out["route"]) == ("error", False, None)
    assert out["partial"]["killed"] == "error" and len(out["basis_terms"]) == 1
    assert "promoted" not in out["partial"]
    write(st | {"route": "rank", "proven_rung": "Mori degree <= 1", "uncertified_in_basis": 1})
    out = gp._with_checkpoint({"status": "timeout", "seconds": 3600.0}, ck)
    assert (out["status"], out["proven"], out["route"]) == ("timeout", False, None)
    write(st)
    assert gp._with_checkpoint({"status": "not proven"}, ck) == {"status": "not proven"}
    write(st)
    assert gp._with_checkpoint({"status": "timeout", "basis_terms": [1]}, ck) == {
        "status": "timeout", "basis_terms": [1]}
    assert not ck.exists() and gp._with_checkpoint({"status": "timeout"}, ck) == {"status": "timeout"}
    seen.clear()
    gp._solve(task, opts | {"partial_records": None},
              (None, SimpleNamespace(solve=lambda **kw: seen.update(kw)), None))
    assert seen and "checkpoint" not in seen


def test_progress_log_takes_c_level_output(tmp_path):
    """Output written to file descriptor 1 (FLINT, C extensions) lands in the class's log too,
    and the descriptors are restored afterwards."""
    import os
    import generate_pf as gp
    path = tmp_path / "c.log"
    before = os.fstat(1)
    with gp._progress_log(path) as on:
        os.write(1, b"from C\n")
        print("from Python")
    assert on is True and os.fstat(1).st_ino == before.st_ino
    assert path.read_text() == "from C\nfrom Python\n"
    with gp._progress_log(None) as on:
        pass
    assert on is False


def test_scan_report_timeouts_with_progress(tmp_path):
    """A timeout recorded with --progress-logs shows where it stopped in the report."""
    p2 = {"rungs": 12, "last_rung": "+ graver^2 deg<=7", "dims": {"2": [9, 10], "3": [42, 44]}}
    p3 = {"rungs": 5, "last_rung": "+ Graver", "dims": {"2": [10, 10], "3": [43, 44]}}
    p4 = {"rungs": 7, "last_rung": "+ graver^2 deg<=6", "dims": {"2": [9, 10], "3": [44, 44]},
          "proven_rung": "+ Graver"}
    recs = [_rec("a" * 12), _rec("b" * 12, status="timeout", seconds=3600.0, progress=p2),
            _rec("c" * 12, status="timeout", seconds=3600.0, progress=p3),
            _rec("d" * 12, status="timeout", seconds=3600.0),
            _rec("e" * 12, status="timeout", seconds=3600.0, progress=p4)]
    text = scan_report.report([1], _ledger(tmp_path, recs))
    assert "| seconds | rungs finished | last rung finished | dims after it | version |" in text
    assert "| 3600 | 12 | + graver^2 deg<=7 | S_2 9/10 S_3 42/44 |" in text
    assert "| 3600 | - | - | - |" in text
    assert ("with a progress log: 3 of 4 finished a rung; order 2 still short after the last "
            "one in 2, only order 3 or higher in 1; order 3 filled while order 2 is short in 1 "
            "(proven by the rank bound since r3.10g: rerun them with --goal proof); proven on "
            "the way, then killed: 1") in text
    plain = scan_report.report([1], _ledger(tmp_path / "plain", recs[:1] + [recs[3]]))
    assert "rungs finished" not in plain


def test_scan_report_memory_and_partial_records(tmp_path):
    """r3.11.37: the peak memory per record, and the timeouts that kept operators."""
    recs = [_rec("a" * 12, peak_rss_mb=812.0, peak_rss="exact"),
            _rec("b" * 12, peak_rss_mb=2400.5, peak_rss="exact", seconds=99.0),
            _rec("c" * 12, peak_rss_mb=900.0, peak_rss="upper bound"),
            _rec("d" * 12, status="timeout", seconds=3600.0, n_basis=15, basis_terms=[[]] * 15,
                 partial={"killed": "timeout", "rung": "+ Graver"}),
            _rec("e" * 12)]
    text = scan_report.report([1], _ledger(tmp_path, recs))
    assert "### Memory (peak resident memory of the worker process)" in text
    assert ("3 records with a peak; the class's own peak (`exact`: the worker's first class, or "
            "one that raised its peak; `--max-tasks 1` makes them all so) in 2: median") in text
    assert "max 2400 MB" in text and "| bbbbbbbbbbbb |" in text
    assert "with --partial-records: 1 of them kept the operators found (15 in all)" in text
    assert "### Memory" not in scan_report.report([1], _ledger(tmp_path / "x", recs[4:]))


def test_merge_ledgers(tmp_path, capsys):
    """merge_ledgers.py (r3.11.38): the best source record of each class is appended to the main
    ledger when it beats the class's current record over every records*.jsonl of the folder
    (shards included), with finished_ts = now and `merged`; --dry-run writes nothing; a second
    run appends nothing."""
    import merge_ledgers as ml
    d = tmp_path / "h11_7"
    d.mkdir()
    D = lambda a, b=21: {"2": [a, b], "3": [104 if a == b else 90, 104]}        # noqa: E731
    main = [_rec("a" * 12, status="not proven", dims=D(12), basis_terms=[[]] * 12, finished_ts=5.0, h11=7),
            _rec("b" * 12, finished_ts=5.0, h11=7, dims=D(21)),
            _rec("c" * 12, filled=False, dims=D(20), finished_ts=5.0, h11=7, route="rank",
                 rank_bound=16)]
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in main))
    (d / "records.shard-0-of-2.jsonl").write_text(json.dumps(_rec("d" * 12, status="timeout",
                                                                  finished_ts=6.0, h11=7)) + "\n")
    src = tmp_path / "tail" / "records_merged.jsonl"
    src.parent.mkdir()
    recs = [_rec("a" * 12, status="not proven", dims=D(15), basis_terms=[[]] * 15, finished_ts=1.0, h11=7),
            _rec("a" * 12, dims=D(21), finished_ts=2.0, h11=7),
            _rec("b" * 12, status="not proven", dims=D(18), finished_ts=9.0, h11=7),
            _rec("c" * 12, dims=D(21), finished_ts=3.0, h11=7),
            _rec("d" * 12, status="timeout", dims=D(5), basis_terms=[[]] * 5, finished_ts=4.0, h11=7),
            _rec("e" * 12, status="not proven", dims=D(7), finished_ts=4.0, h11=7)]
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert ml.merge([src.parent], d, dry_run=True, verbose=False)["appended"] == 3
    assert (d / "records.jsonl").read_text().count("\n") == 3
    t = ml.merge([src.parent], d / "records.jsonl")
    out = capsys.readouterr().out
    assert t == {"classes in the sources": 5, "appended": 3, "not better": 1, "refused": 1}
    assert "eeeeeeeeeeee: REFUSED not proven S_2 7/21 S_3 90/104: a class the target has no " in out
    assert "aaaaaaaaaaaa: not proven S_2 12/21 S_3 90/104 -> proven S_2 21/21 S_3 104/104" in out
    assert "dddddddddddd: timeout -> timeout S_2 5/21 S_3 90/104" in out
    cur = _common.last_records(sorted(d.glob("records*.jsonl")))
    assert cur["a" * 12]["status"] == "proven" and cur["a" * 12]["merged"]["finished_ts"] == 2.0
    assert cur["a" * 12]["merged"]["from"] == "records_merged.jsonl"       # a name, not a path
    assert cur["b" * 12]["status"] == "proven" and "merged" not in cur["b" * 12]
    assert cur["c" * 12]["filled"] is True and cur["d" * 12]["dims"]["2"] == [5, 21]
    assert "e" * 12 not in cur
    assert ml.merge([src], d, verbose=False)["appended"] == 0
    assert ml.merge([src], d, verbose=False, new=True)["appended"] == 1
    cur = _common.last_records(sorted(d.glob("records*.jsonl")))
    assert cur["e" * 12]["status"] == "not proven"


def test_merge_ledgers_refusals(tmp_path, capsys):
    """r3.11.76: no record of another h11 (a wrong --into had put h11 = 7 records into
    h11 = 6), no class the target's glsm_classes.json does not list, and no proof that cannot
    be trusted (_common.proof_problems) is merged; each is reported with its reason."""
    import merge_ledgers as ml
    d = tmp_path / "h11_6"
    d.mkdir()
    D6 = {"2": [15, 15], "3": [70, 70]}
    (d / "records.jsonl").write_text(json.dumps(_rec("a" * 12, status="not proven", h11=6)) + "\n")
    (d / "glsm_classes.json").write_text(json.dumps(
        {"h11": 6, "classes": [{"glsm_id": g * 12} for g in "abc"]}))
    recs = [_rec("a" * 12, h11=6, dims=D6, rank_bound=14),                  # merged
            _rec("b" * 12, h11=6, dims=D6),                                 # listed: merged
            _rec("c" * 12, h11=7, dims={"2": [21, 21], "3": [104, 104]}),  # another h11
            _rec("f" * 12, h11=6, dims=D6),                                 # not listed
            _rec("a" * 12, h11=6, dims=D6, rank_bound=12, ts=9.0),         # bound < 2h+2
            _rec("b" * 12, h11=6, dims=D6, ts=9.0, partial={"killed": "error"})]   # an error
    src = tmp_path / "src.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    t = ml.merge([src], d)
    out = capsys.readouterr().out
    assert t == {"classes in the sources": 4, "appended": 2, "not better": 0, "refused": 2}
    assert "cccccccccccc: REFUSED proven S_2 21/21 S_3 104/104: h11 = 7, the target's is 6" in out
    assert "ffffffffffff: REFUSED proven S_2 15/15 S_3 70/70: not a class of the target's " in out
    cur = _common.last_records(sorted(d.glob("records*.jsonl")))
    assert cur["a" * 12]["rank_bound"] == 14 and "partial" not in cur["b" * 12]
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps(r) + "\n" for r in recs[4:]))
    assert ml.merge([bad], d, verbose=False)["refused"] == 2
    assert _common.proof_problems(recs[4]) == ["rank bound 12 < 2h+2 = 14"]
    assert _common.proof_problems(recs[5]) == ["proven from a checkpoint after an error"]
    assert _common.proof_problems(_rec("x", h11=6, dims={"2": [16, 15]})) == [
        "S_2 16/15, Theorem 'cz' says 15",
        "route 'filtration' but the filtration is not filled: S_3 ?/70"]
    assert _common.proof_problems(recs[0]) == []
    assert _common.proof_problems(_rec("x", status="timeout")) == []


def test_proof_problems_a_record_without_its_proof():
    """1.0.0rc1 (a review of the release): a record that says "proven" must carry its proof --
    operators, charges of its h11, a known route, a filled filtration or the bound 2h+2.  Each
    of these went through merge_ledgers, audit_proofs and scan_report before."""
    pp = _common.proof_problems
    D6 = {"2": [15, 15], "3": [70, 70]}
    good = _rec("a" * 12, h11=6, dims=D6, rank_bound=14)
    assert pp(good) == []
    no_ops = dict(good)
    no_ops.pop("basis_terms")
    assert pp(no_ops) == ["no operators (basis_terms)"]
    assert pp(dict(good, charges=None)) == ["no charges"]
    assert pp(dict(good, route="made-up route")) == ["route 'made-up route', neither 'filtration' nor 'rank'"]
    assert pp(dict(good, route="rank", rank_bound=None, filled=False)) == [
        "route 'rank' without the bound 2h+2 = 14 (rank bound None)"]
    assert pp(dict(good, route="rank", rank_bound=14, filled=False,
                   dims={"2": [12, 15], "3": [60, 70]})) == []
    assert pp(dict(good, dims={"2": [12, 15], "3": [70, 70]})) == [
        "route 'filtration' but the filtration is not filled: S_2 12/15"]
    assert pp(dict(good, filled=False)) == ["route 'filtration' but filled is false"]
    assert pp(dict(good, proven=False, route=None)) == [
        "its status is proven but proven is not true", "route None, neither 'filtration' nor 'rank'"]
    assert pp(dict(good, h11="6")) == ["h11 '6' is not a positive integer"]
    assert pp(dict(good, charges=_chart(5))) == ["5 rows of charges for h11 = 6"]
    assert pp(dict(good, glsm=[[1, 0, 0]])) == ["charges with 7 columns for a class with 3"]
    other = _rec("b" * 12)                                      # an h11 = 2 class's operators
    assert pp(dict(good, basis_terms=other["basis_terms"])) == ["operators in other than 6 variables"]
    no_h = dict(good)
    no_h.pop("h11")
    assert pp(no_h) == []                                       # h11 read off the charges
    one = _rec("c" * 12, h11=1, dims={"2": [0, 0], "3": [0, 0], "4": [1, 1]})
    assert pp(one) == []
    assert pp(dict(one, dims={"2": [0, 0], "3": [0, 0]})) == [
        "route 'filtration' but the filtration is not filled: S_4 ?/1"]


def test_merge_refuses_another_class_and_an_h11_that_is_not_one(tmp_path, capsys):
    """1.0.0rc1: another class's record under this class's glsm_id (its GLSM charge matrix is
    not the target's), a record without h11 and a string h11 are refused, with their reasons."""
    import merge_ledgers as ml
    d = tmp_path / "h11_2"
    d.mkdir()
    A = [[1, 0, -1, 0, 0, 0, 0], [0, 1, -1, 0, 0, 0, 0]]          # 7 columns, as the charges
    B = [[2, 0, -2, 0, 0, 0, 0], [0, 1, -1, 0, 0, 0, 0]]
    (d / "records.jsonl").write_text(json.dumps(_rec("a" * 12, status="not proven", glsm=A)) + "\n")
    (d / "glsm_classes.json").write_text(json.dumps(
        {"h11": 2, "classes": [{"glsm_id": "a" * 12, "glsm": A}, {"glsm_id": "b" * 12, "glsm": A}]}))
    current = _common.last_records([d / "records.jsonl"])
    h_t, ids = ml.target_classes(d / "records.jsonl", current)
    assert h_t == 2 and ids == {"a" * 12: A, "b" * 12: A}
    ref = lambda r: ml.refusal(r, current, h_t, ids)        # noqa: E731
    assert ref(_rec("a" * 12, glsm=None)) is None
    assert ref(_rec("a" * 12, glsm=A)) is None
    assert ref(_rec("a" * 12, glsm=B)) == "its GLSM charge matrix is not the target's class aaaaaaaaaaaa"
    assert ref(_rec("b" * 12, glsm=B)) == "its GLSM charge matrix is not the target's class bbbbbbbbbbbb"
    assert ref(_rec("b" * 12, glsm=A)) is None
    no_h = _rec("a" * 12)
    no_h.pop("h11")
    assert ref(no_h) == "the record has no h11"
    assert ref(dict(_rec("a" * 12), h11="2")).startswith("h11 '2' is not a positive")


def test_audit_proofs_lists_proofs_from_a_checkpoint(tmp_path, capsys):
    """1.0.0rc1: a proof from a checkpoint after a timeout or a crash is sound but missed the
    checks after the ladder; audit_proofs lists it (not a flag) for verify_records.py."""
    import audit_proofs as ap
    d = tmp_path / "h11_6"
    d.mkdir()
    D6 = {"2": [15, 15], "3": [70, 70]}
    recs = [_rec("a" * 12, h11=6, dims=D6),
            _rec("b" * 12, h11=6, dims=D6, partial={"killed": "timeout", "promoted": True})]
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    t = ap.audit(tmp_path)
    out = capsys.readouterr().out
    assert t["flagged"] == [] and [p[1] for p in t["promoted"]] == ["b" * 12]
    assert "1 proven from a checkpoint after a timeout or a crash" in out
    assert "bbbbbbbbbbbb (h11 = 6, after a timeout)" in out


def test_merge_ledgers_reads_an_interrupted_tail(tmp_path, capsys):
    """r3.11.76: a run_tail.py out-dir is read from its out_<id>.jsonl -- an interrupted run
    has no records_merged.jsonl (or one from an earlier run), and its records_<id>.jsonl are
    the copies of its input, so a merge from it appended nothing."""
    import merge_ledgers as ml
    d = tmp_path / "h11_6"
    d.mkdir()
    D = {"2": [14, 15], "3": [70, 70]}
    (d / "records.jsonl").write_text(json.dumps(_rec("a" * 12, status="not proven", dims=D,
                                                      h11=6)) + "\n")
    out_dir = tmp_path / "tail"
    out_dir.mkdir()
    (out_dir / "records_aaaaaaaaaaaa.jsonl").write_text(
        json.dumps(_rec("a" * 12, status="not proven", dims=D, h11=6)) + "\n")
    (out_dir / "out_aaaaaaaaaaaa.jsonl").write_text(
        json.dumps(_rec("a" * 12, dims={"2": [15, 15], "3": [70, 70]}, ts=5.0, h11=6)) + "\n")
    assert ml.source_files([out_dir]) == [out_dir / "out_aaaaaaaaaaaa.jsonl"]
    (out_dir / "records_merged.jsonl").write_text("")                # from an earlier run
    assert ml.source_files([out_dir]) == [out_dir / "out_aaaaaaaaaaaa.jsonl"]
    assert ml.merge([out_dir], d, verbose=False)["appended"] == 1
    cur = _common.last_records([d / "records.jsonl"])
    assert cur["a" * 12]["status"] == "proven"
    h = tmp_path / "h11_5"
    h.mkdir()
    (h / "records.jsonl").write_text("")
    (h / "records.shard-0-of-2.jsonl").write_text("")
    assert ml.source_files([h]) == [h / "records.jsonl", h / "records.shard-0-of-2.jsonl"]


def test_scan_report_flags_proofs_that_cannot_be_trusted(tmp_path):
    """r3.11.76: the report lists the proven records _common.proof_problems rejects."""
    recs = [_rec("a" * 12), _rec("b" * 12, partial={"killed": "error"})]
    text = scan_report.report([1], _ledger(tmp_path, recs))
    assert "**1 proven records that cannot be trusted**" in text
    assert "| bbbbbbbbbbbb | ? | proven from a checkpoint after an error | S_2 1/1 S_3 4/4 |" in text
    assert "cannot be trusted" not in scan_report.report([1], _ledger(tmp_path / "ok", recs[:1]))


def _verify_case(tmp_path):
    from toricpf.driver import solve
    from toricpf.examples import EXAMPLES
    ex = EXAMPLES["OCTIC"]
    I = solve(charges=ex["mum_charges"], mori_rays=ex["mori_rays"], verbose=False)
    terms = [[[list(a), list(b), str(int(c))] for a, P in g.by_z().items() for b, c in P.items()]
             for g in I.setup["cz"]["basis"]]
    good = _rec("a" * 12, h11=2, dims={"2": [1, 1], "3": [4, 4]}, rank_bound=6, negative=[0],
                charges=[[int(x) for x in r] for r in I.setup["charges"]], basis_terms=terms)
    wrong = json.loads(json.dumps(terms))
    wrong[0][0][2] = str(int(wrong[0][0][2]) + 1)
    recs = [good, dict(good, glsm_id="b" * 12, basis_terms=wrong),
            dict(good, glsm_id="c" * 12, basis_terms=terms[1:]), _rec("e" * 12, status="timeout")]
    d = tmp_path / "h11_2"
    d.mkdir()
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return d


def test_verify_records(tmp_path, capsys):
    """scripts/verify_records.py (r3.11.77): each proven record
    re-proven from its own lines -- certificates with Fourier-Motzkin, the dims and the rank
    bound by the script's own algebra at fresh points.  A changed coefficient fails its
    certificate; a dropped operator leaves the filtration short and the bound open; a second
    run takes up only what is not done yet."""
    import verify_records as vr
    d = _verify_case(tmp_path)
    assert vr.main([str(d)]) == 1
    out = capsys.readouterr().out
    res = {r["glsm_id"]: r for r in map(json.loads, (d / "verify_records.jsonl").read_text().splitlines())}
    assert set(res) == {"a" * 12, "b" * 12, "c" * 12}
    a, b, c = res["a" * 12], res["b" * 12], res["c" * 12]
    assert (a["verdict"], a["agrees"], a["rank_bound"], a["certified"]) == ("proven", True, 6, 2)
    assert a["dims"] == {"2": [1, 1], "3": [4, 4]} and a["problems"] == []
    assert b["problems"] == ["1 operators fail their certificate"] and not b["agrees"]
    assert c["verdict"] == "not proven" and c["problems"] == [] and c["dims"]["2"] == [0, 1]
    assert "3 records verified: 1 proven again, 2 failing or disagreeing" in out
    assert "FAIL bbbbbbbbbbbb: not proven; 1 operators fail their certificate" in out
    assert vr.main([str(d), "--only", "a" * 12]) == 0
    assert "1 proven records selected; 1 already in" in capsys.readouterr().out
    bare = json.loads((d / "records.jsonl").read_text().splitlines()[0])   # 1.0.0rc1: proven
    bare = dict(bare, glsm_id="f" * 12)                                    # but no operators
    bare.pop("basis_terms")
    with open(d / "records.jsonl", "a") as fh:
        fh.write(json.dumps(bare) + "\n")
    assert vr.main([str(d), "--only", "f" * 12]) == 1
    out = capsys.readouterr().out
    assert "1 proven records selected" in out
    assert "FAIL ffffffffffff: not proven; the record holds no operators or no charges" in out
    ops = [{((0,), (2,)): 1, ((1,), (0,)): -2}]                   # theta^2 - 2z (h = 1)
    dims, bound = vr.dims_and_bound(ops, 1, 3, 6, [5], (1 << 89) - 1)
    assert dims == {2: 1, 3: 2} and bound == 2
    # 1.0.0rc3: a line names the record it verified; a newer record of the class (merged in
    # from a retry or another tool) is verified again, once
    newer = dict(json.loads((d / "records.jsonl").read_text().splitlines()[0]), finished_ts=2.0)
    with open(d / "records.jsonl", "a") as fh:
        fh.write(json.dumps(newer) + "\n")
    assert vr.main([str(d), "--only", "a" * 12]) == 0
    assert "1 proven records selected; 0 already in" in capsys.readouterr().out
    last = json.loads((d / "verify_records.jsonl").read_text().splitlines()[-1])
    assert (last["glsm_id"], last["record_finished_ts"], last["verdict"]) == ("a" * 12, 2.0, "proven")
    assert vr.main([str(d), "--only", "a" * 12]) == 0
    assert "1 proven records selected; 1 already in" in capsys.readouterr().out


@pytest.mark.slow
def test_verify_records_in_parallel(tmp_path, capsys):
    """verify_records.py --cores 2: the same results from worker processes."""
    import verify_records as vr
    d = _verify_case(tmp_path)
    assert vr.main([str(d), "--cores", "2"]) == 1
    assert "3 to verify on 2 processes" in capsys.readouterr().out
    res = {r["glsm_id"]: r["verdict"] for r in map(json.loads, (d / "verify_records.jsonl").read_text().splitlines())}
    assert res == {"a" * 12: "proven", "b" * 12: "not proven", "c" * 12: "not proven"}


def test_audit_proofs(tmp_path, capsys):
    """scripts/audit_proofs.py (r3.11.76): every proven line below a folder, flagged with the
    reasons it cannot be trusted; exit status 1 if any is."""
    import audit_proofs as ap
    d = tmp_path / "outputs" / "h11_6"
    d.mkdir(parents=True)
    D6 = {"2": [15, 15], "3": [70, 70]}
    recs = [_rec("a" * 12, h11=6, dims=D6, rank_bound=14), _rec("b" * 12, status="timeout"),
            _rec("c" * 12, h11=6, dims=D6, partial={"killed": "error"}),
            _rec("d" * 12, h11=6, dims=D6, confirm_mismatch=16)]
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs) + "{cut")
    t = ap.audit(tmp_path)
    out = capsys.readouterr().out
    assert (t["files"], t["records"], t["proven"], len(t["flagged"])) == (1, 4, 3, 2)
    assert "FLAG cccccccccccc (h11 = 6)" in out and "proven from a checkpoint after an error" in out
    assert "rank certificate 16 on the filled filtration" in out
    assert out.rstrip().endswith("2 proven records flagged")


def test_bench_ladder_columns():
    import bench_ladder as bl
    assert bl._cert({"certified": 9, "uncertified": 3}) == "cert 9/12"
    assert bl._cert({}) == "cert -"
    m = bl._mm({"mm": {"t eliminate": 12.34, "t reconstruct": 5.0, "max primes": 3}})
    assert m == "elim 12.3s recon 5.0s primes 3"
    m = bl._mm({"mm": {"t eliminate": 2.0, "t reconstruct": 1.0, "max primes": 2,
                       "t extend": 0.25, "incremental continued": 4}})
    assert m == "elim 2.0s recon 1.0s primes 2 ext 0.2s cont 4"
    assert bl._mm({}) == ""


def test_solve_one_coef_sizes():
    import solve_one as so
    g1 = SimpleNamespace(_t={((0,), (2,)): 3, ((1,), (0,)): -(2 ** 40)})
    g2 = SimpleNamespace(_t={((0,), (1,)): Fraction(1, 2 ** 70)})
    g3 = SimpleNamespace(_t={((0,), (0,)): 1})
    assert so._bits(g1) == 41 and so._bits(g2) == 71 and so._bits(g3) == 1
    I = SimpleNamespace(_gens=[g1, g2, g3], setup={"cz": {"unreduced_basis": [g1, g3]}},
                        mm=SimpleNamespace(history=[{"primes": 2}, {"primes": 5}]))
    buf = io.StringIO()
    with redirect_stdout(buf):
        so.coef_sizes(I)
    out = buf.getvalue()
    assert "primes per null space (2): [2, 5]" in out
    assert "the 2 basis operators: [1, 41]" in out and "the 1 other generators" in out
    assert "basis max 41, others max 71" in out


@pytest.mark.slow
def test_export_kappa_selftest():
    """export_kappa.py --selftest: kappa against the stored models' operators (Griffiths
    transversality at the MUM point), a wrong kappa caught, the quintic's chi check."""
    import export_kappa
    with redirect_stdout(io.StringIO()) as out:
        assert export_kappa.selftest() is not False
    assert "SELFTEST PASSED" in out.getvalue()


def test_results_table(tmp_path):
    """results_table.py (1.0.0rc3): the results from the newest record of each class, split by
    the run that proved it and counted as re-proven only by a line of verify_records.jsonl that
    names that record; the default run from each class's newest record made with the default
    options; the README block rewritten in place and the LaTeX tables for pf_note.tex."""
    import results_table as rt
    d = tmp_path / "h11_2"
    d.mkdir()
    T7, T21 = {"timeout": 7200.0}, {"timeout": 21600.0}
    targeted = {"targeted": {"label": "axis box", "monomials": 16}, "goal": "proof"}
    recs = [_rec("a", seconds=4.0, ts=1.0, options=T7, peak_rss_mb=812.4),
            _rec("b", status="timeout", ts=1.0, options=T7),
            _rec("b", seconds=8.0, ts=2.0, route="rank", rank_bound=6, filled=False, c3=1,
                 orders=[2, 3], options=T21),
            _rec("c", status="not proven", ts=1.0, options=T7, peak_rss_mb=1500.2,
                 capped={"rung": "graver^2 deg<=7", "order": 2, "unknowns": 12264}),
            _rec("c", seconds=1.6, ts=2.0, options=T7 | targeted,
                 env=dict(NEW_ENV, script="targeted_solve.py")),
            _rec("d", status="not proven", ts=1.0, options=T7),
            _rec("d", seconds=30.0, ts=2.0, options=T7 | {"max_unknowns": 20000}),
            _rec("e", status="error", ts=1.0, options=T7),
            _rec("g", ts=1.0, options=T7, rank_bound=3)]           # proven, but the bound < 2h+2
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "glsm_classes.json").write_text(json.dumps({"classes": [{"glsm_id": g} for g in "abcdefg"]}))
    ok = {"verdict": "proven", "agrees": True, "problems": []}
    lines = [{"glsm_id": "a", "record_finished_ts": 1.0} | ok,
             {"glsm_id": "b", "record_finished_ts": 1.0} | ok,          # an earlier record of b
             {"glsm_id": "c", "record_finished_ts": 2.0} | ok,
             {"glsm_id": "d", "record_finished_ts": 2.0, "verdict": "not proven", "agrees": False,
              "problems": ["1 operators fail their certificate"]}]
    (d / "verify_records.jsonl").write_text("".join(json.dumps(v) + "\n" for v in lines))
    r = rt.results_row(2, tmp_path)
    assert ([r[c] for c in rt.RESULTS] == [2, 7, 4, 2, 1, 1, 2, 3, 1, 1, 2, 3])
    assert (r["open ids"], r["untrusted ids"], r["failed ids"], r["outside ids"],
            r["unverified outside ids"], r["options ids"]) == (list("efg"), ["g"], ["d"], ["c"], [], ["d"])
    q = rt.default_row(2, tmp_path)
    assert [q[c] for c in rt.DEFAULT_RUN] == [2, 6, 2, 1, 1, 0, 2, 1, 6.0, 8.0, 8.0, 8.0, 1500]
    assert rt.default_row(2, tmp_path, limit=30000.0)["longer limit"] == 0
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{rt.BEGIN}\nold\n{rt.END}\nend\n")
    rt.rewrite_readme(readme, rt.markdown([r], [q]))
    text = readme.read_text()
    assert "old" not in text and text.endswith(f"{rt.END}\nend\n")
    assert "| 2 | 7 | 4 | 2 | 1 | 1 | 2 | 3 | 1 | 1 | 2 | 3 |" in text
    assert "| 2 | 6 | 2 | 1 | 1 | 0 | 2 | 1 | 6.0 | 8.0 | 8.0 | 8.0 | 1500 |" in text
    assert "Open, h11 = 2: `e`, `f`, `g`" in text and "Re-proof failed, h11 = 2: `d`" in text
    assert "Proven with operators found by other tools, h11 = 2: `c`" in text
    tex = rt.latex([r], [q])
    assert tex.count(r"\toprule") == 2 and "2 & 7 & 4 & 2 & 1 & 1 & 2 & 3 & 1 & 1" in tex
    assert r"Open, $h^{1,1}=2$: \texttt{e}, \texttt{f}, \texttt{g}" in tex
    (d / "verify_records.jsonl").unlink()                     # not verified: no count, no list
    r = rt.results_row(2, tmp_path)
    assert r["re-proven"] is None and r["unverified outside ids"] == [] and r["failed ids"] == []


def test_provenance():
    """_common.provenance (1.0.0rc3): default options with any time limit; another option; a
    record written by a tool outside the package (its options, its script, its checkout)."""
    pv = _common.provenance
    assert pv(_rec("a")) == "default"
    assert pv(_rec("a", options={"timeout": 21600.0, "progress_logs": False, "max_unknowns": None,
                                 "geometry": "fm", "box_max": 0, "partial_records": True})) == "default"
    assert pv(_rec("a", options={"max_unknowns": 20000})) == "options"
    assert pv(_rec("a", options={"geometry": "auto"})) == "options"           # before r3.11.77
    assert pv(_rec("a", options={"handover": "mymodule:hook"})) == "options"
    assert pv(_rec("a", options={"targeted": {"label": "S"}, "goal": "proof"})) == "outside"
    assert pv(_rec("a", options={"lookahead": {}})) == "outside"
    assert pv(_rec("a", env=dict(NEW_ENV, script="targeted_solve.py"))) == "outside"
    assert pv(_rec("a", env=dict(NEW_ENV, script="generate_pf.py"))) == "default"
    assert pv(_rec("a", env=dict(NEW_ENV, dev_git="0123abc"))) == "outside"


def test_provenance_knows_generate_pf_s_defaults(monkeypatch):
    """The options generate_pf.py records with no flags are "default", and so with only
    --timeout, --no-progress-logs or --no-partial-records; DEFAULT_OPTIONS are exactly its
    values other than None; any other flag is "options"."""
    import generate_pf as gp
    seen = {}
    monkeypatch.setattr(gp, "run", lambda n, **kw: seen.update(kw))
    monkeypatch.setattr(_common, "stop_on_signals", lambda: None)

    def recorded(*flags):
        seen.clear()
        monkeypatch.setattr(sys, "argv", ["generate_pf.py", "5", *flags])
        gp.main()
        return seen["opts"] | {"timeout": seen["timeout"]}          # as run() records them
    plain = recorded()
    assert ({k: v for k, v in plain.items() if v is not None and k not in _common.BOOKKEEPING_OPTIONS}
            == _common.DEFAULT_OPTIONS)
    for flags in ((), ("--timeout", "21600"), ("--no-progress-logs",), ("--no-partial-records",)):
        assert _common.provenance({"options": recorded(*flags)}) == "default", flags
    for flags in (("--max-unknowns", "20000"), ("--box-max", "2"), ("--geometry", "auto"),
                  ("--macaulay", "off"), ("--goal", "proof"), ("--chart", "mum"), ("--ladder", "cost"),
                  ("--graver-source", "4ti2"), ("--no-incremental",), ("--lattice", "graver:3")):
        assert _common.provenance({"options": recorded(*flags)}) == "options", flags


def test_pf_outputs_names_the_provenance(tmp_path):
    """The text view marks a class proven with other options or by another tool."""
    import pf_outputs as po
    d = tmp_path / "h11_2"
    d.mkdir()
    recs = [_rec("a", ts=1.0, options={"timeout": 7200.0}), _rec("b", ts=1.0, options={"box_max": 2}),
            _rec("c", ts=1.0, options={"targeted": {}})]
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    heads = [line for line in po.text(2, tmp_path).splitlines() if line.startswith("GLSM")]
    assert heads[0].endswith("10.0 s")
    assert heads[1].endswith("10.0 s  (other options)")
    assert heads[2].endswith("10.0 s  (found by a tool outside toricpf)")


# ---- 1.0.0rc1: what a record says about its environment, and h = 1 in
# verify_records.py

def test_environment_names_versions_not_paths():
    pytest.importorskip("flint")
    mods = _common.import_pf()
    env = _common.environment(mods)
    assert "host" not in env and "pf_ideal" not in env
    for k in ("python", "platform", "flint", "numpy", "sympy", "cytools", "toricpf", "src_sha"):
        assert k in env, k
    flat = json.dumps(env)
    assert str(Path.home()) not in flat and "/Users/" not in flat


def test_stale_version(monkeypatch):
    """hatch-vcs writes the version at install time: under an editable install it goes stale."""
    def case(version, head="1234abc", tag=None, desc="v1.0.0-rc1-3-g1234abc"):
        answers = {("rev-parse", "--short=7", "HEAD"): head,
                   ("describe", "--tags", "--exact-match", "HEAD"): tag,
                   ("describe", "--tags", "--always"): desc}
        monkeypatch.setattr(_common, "_git", lambda *a: answers.get(a))
        monkeypatch.setitem(sys.modules, "fakepf", SimpleNamespace(__version__=version))
        return _common.stale_version([SimpleNamespace(__name__="fakepf.ideal")])
    assert case("1.0.0rc2.dev3+g1234abc") is None
    assert case("1.0.0rc2.dev3+g1234abc.d20261112") is None
    assert "is installed, but the checkout is at" in case("0.1.1.dev4+g13ce04c11")
    assert "not installed from this checkout" in case("0+unknown")
    assert case("1.0.0rc1", tag="v1.0.0-rc1") is None
    assert case("1.0.0rc1+d20261112", tag="v1.0.0-rc1") is None
    assert "pip install -e . --no-deps" in case("1.0.0rc1", tag=None)
    assert case("1.0.0rc1", head=None) is None                        # not a git checkout


def test_four_ti_2_info(tmp_path, monkeypatch):
    """Which 4ti2 decided the Markov rung, without a path: this environment's programs and the
    version of its conda package."""
    pf = pytest.importorskip("toricpf.ideal")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert pf.four_ti_2_info() == {"markov": False, "graver": False, "version": None}
    (tmp_path / "bin").mkdir()
    for name in ("markov", "graver"):
        exe = tmp_path / "bin" / name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
    (tmp_path / "conda-meta").mkdir()
    (tmp_path / "conda-meta" / "4ti2-1.6.10-h1234_0.json").write_text('{"version": "1.6.10"}')
    if sys.platform != "win32":
        assert pf.four_ti_2_info() == {"markov": True, "graver": True, "version": "1.6.10"}


def test_pf_outputs_markov_column():
    import pf_outputs as po
    assert po._markov({"4ti2": {"markov": True, "graver": True, "version": "1.6.10"}}) == "4ti2 1.6.10"
    assert po._markov({"4ti2": {"markov": True, "graver": True, "version": None}}) == "4ti2"
    assert po._markov({"4ti2": {"markov_exe": "/opt/x/bin/markov"}}) == "4ti2"      # before rc1
    assert po._markov({"4ti2": {"markov": False, "graver": False}}) is None
    assert po._markov({"4ti2": {"py4ti2": True}}) == "py4ti2"
    assert po._markov({}) is None


QUINTIC = [(-5, 1, 1, 1, 1, 1)]
L_QUINTIC = [[[0], [4], "1"]] + [[[1], [k], str(-c)] for k, c in enumerate((120, 1250, 4375, 6250, 3125))]
THETA_L = [[[0], [5], "1"]] + [[[1], [k], str(-c)]
                               for k, c in enumerate((120, 1370, 5625, 10625, 9375, 3125))]


def test_verify_records_at_h11_1():
    """The filtration at h = 1 is filled at order 4: a record holding only theta L (order 5) is
    not confirmed, whatever it says (with order 3 as the last order counted, it was)."""
    import verify_records as vr
    rec = {"glsm_id": "q" * 12, "h11": 1, "status": "proven", "charges": QUINTIC, "negative": [0]}
    good = vr.verify(dict(rec, basis_terms=[L_QUINTIC]), certify=False)
    assert (good["verdict"], good["dims"]["4"], good["filled"]) == ("proven", [1, 1], True)
    bad = vr.verify(dict(rec, basis_terms=[THETA_L]), certify=False)
    assert bad["verdict"] == "not proven" and not bad["agrees"] and bad["dims"]["4"] == [0, 1]
