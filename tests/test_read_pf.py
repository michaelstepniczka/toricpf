"""scripts/read_pf.py: the records without the package (the standard library only).  The period
against the package's GLSMPeriod, the operators' convention (z to the left of theta), a solved
basis read back from its record and checked against the period, the newest record of a class
over plain and gzipped ledgers, and the command line."""
import gzip
import io
import json
import sys
from contextlib import redirect_stdout
from math import factorial
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import read_pf  # noqa: E402

QUINTIC = [[-5, 1, 1, 1, 1, 1]]


def _quintic_operator():
    """theta^4 - 5 z (5 theta + 1)(5 theta + 2)(5 theta + 3)(5 theta + 4), as {(a, b): c}."""
    L = {((0,), (4,)): 1}
    poly = [24, 250, 875, 1250, 625]                  # (5t+1)(5t+2)(5t+3)(5t+4), by powers of t
    for k, c in enumerate(poly):
        L[((1,), (k,))] = -5 * c
    return L


def _record(gid, L_list, charges=QUINTIC, ts=1.0, **kw):
    terms = [[[list(a), list(b), str(c)] for (a, b), c in L.items()] for L in L_list]
    r = {"glsm_id": gid, "h11": len(charges), "status": "proven", "route": "filtration",
         "filled": True, "c3": 0, "charges": charges, "negative": [0], "glsm": charges,
         "basis_terms": terms, "finished_ts": ts}
    r.update(kw)
    return r


def test_period_quintic():
    P = read_pf.Period(QUINTIC)
    assert [P.coeff((n,)) for n in range(6)] == [factorial(5 * n) // factorial(n) ** 5 for n in range(6)]
    assert P.coeff((-1,)) == 0
    assert P.series(2) == {(0,): 1, (1,): 120, (2,): 113400}
    with pytest.raises(ValueError):
        read_pf.Period([[-4, 1, 1, 1, 1, 1]])        # the rows must sum to zero


def test_period_against_the_package():
    """The same coefficients as toricpf's GLSMPeriod, in the octic's MUM chart and in a chart
    with negative entries away from the origin column."""
    from toricpf.examples import EXAMPLES
    from toricpf.ideal import GLSMPeriod
    Q = EXAMPLES["OCTIC"]["mum_charges"]
    Q2 = [Q[0], [x + y for x, y in zip(Q[0], Q[1])]]
    for charges in (Q, Q2):
        G = GLSMPeriod(charges)
        P = read_pf.Period(G.charges)
        for n in read_pf.monomials(2, 8):
            assert P.coeff(n) == int(G.coeff(n)), (charges, n)


def test_operator_convention():
    """z to the left of theta: (z theta) z^n = n z^(n+1), not (n + 1) z^(n+1)."""
    P = read_pf.Period(QUINTIC)
    res = read_pf.residual({((1,), (1,)): 1}, P, 3)
    assert res == {(2,): 1 * P.coeff((1,)), (3,): 2 * P.coeff((2,))}


def test_quintic_operator_annihilates():
    L = _quintic_operator()
    P = read_pf.Period(QUINTIC)
    assert read_pf.residual(L, P, 12) == {}
    assert (read_pf.order(L), read_pf.z_degree(L)) == (4, 1)
    bad = dict(L)
    bad[((1,), (0,))] += 1
    res = read_pf.residual(bad, P, 4)
    assert min(res) == (1,) and res[(1,)] == P.coeff((0,))
    assert read_pf.to_str({((0,), (2,)): 1, ((1,), (2,)): -3, ((1,), (1,)): -1}) == "θ0^2 - z0*(3*θ0^2 + θ0)"
    assert read_pf.to_str({((0, 1), (1, 0)): 2, ((0, 0), (0, 0)): -1}, theta="t") == "-1 + 2*z1*t0"


def test_a_solved_basis_read_back():
    """The octic: solve, write the basis as generate_pf.py writes basis_terms, read it back:
    the same operators, and each annihilates the period through degree 10; one changed
    coefficient does not."""
    from toricpf.driver import solve
    from toricpf.examples import EXAMPLES
    ex = EXAMPLES["OCTIC"]
    I = solve(charges=ex["mum_charges"], mori_rays=ex["mori_rays"], verbose=False)
    B = I.setup["cz"]["basis"]
    Q = [[int(x) for x in r] for r in I.setup["charges"]]
    terms = [[[[int(x) for x in a], [int(x) for x in b], str(int(c))] for a, P in g.by_z().items()
              for b, c in P.items()] for g in B]
    r = {"glsm_id": "0c7c0c7c0c7c", "h11": 2, "status": "proven", "charges": Q,
         "negative": [int(e) for e in I.negative], "basis_terms": terms, "finished_ts": 1.0}
    ops = read_pf.operators(r)
    assert ops == [{(tuple(a), tuple(b)): int(c) for a, P in g.by_z().items() for b, c in P.items()}
                   for g in B]
    assert [read_pf.order(L) for L in ops] == [g.order for g in B]
    assert read_pf.check(r, 10) == []
    bad = json.loads(json.dumps(r))
    bad["basis_terms"][0][0][2] = str(int(bad["basis_terms"][0][0][2]) + 1)
    assert [i for i, _, _ in read_pf.check(bad, 10)] == [1]


def test_newest_record_over_ledgers(tmp_path):
    """The latest finished_ts wins across files, plain and gzipped; within a file a later line
    wins; a line cut short is skipped; a folder of output folders is read whole."""
    L = _quintic_operator()
    d = tmp_path / "outputs" / "h11_1"
    d.mkdir(parents=True)
    old = _record("aaaa11112222", [L], ts=1.0, status="not proven")
    new = _record("aaaa11112222", [L], ts=2.0)
    other = _record("bbbb33334444", [L], ts=1.0)
    (d / "records.jsonl").write_text(json.dumps(new) + "\n" + '{"glsm_id": "cut sh' + "\n",
                                     encoding="utf-8")
    with gzip.open(d / "records.shard-0-of-2.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps(old) + "\n" + json.dumps(other) + "\n")
    for where in (d, tmp_path / "outputs", d / "records.jsonl"):
        recs = read_pf.load(where)
        assert recs["aaaa11112222"]["status"] == "proven"
    assert set(read_pf.load(d)) == {"aaaa11112222", "bbbb33334444"}
    recs = read_pf.load(d)
    assert read_pf.find(recs, "bbbb")["glsm_id"] == "bbbb33334444"
    with pytest.raises(KeyError):
        read_pf.find(recs, "")
    with pytest.raises(FileNotFoundError):
        read_pf.load(tmp_path / "nowhere.jsonl")


def test_command_line(tmp_path):
    L = _quintic_operator()
    bad = dict(L)
    bad[((1,), (4,))] -= 1
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(_record("aaaa11112222", [L])) + "\n"
                    + json.dumps(_record("bbbb33334444", [bad], status="not proven")) + "\n",
                    encoding="utf-8")

    def run(*args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = read_pf.main([str(path), *args])
        return code, out.getvalue()
    code, out = run()
    assert code == 0 and "h11 = 1: 2 classes: 1 proven, 1 not proven; c3: 0 in 2" in out
    code, out = run("--class", "aaaa")
    assert code == 0 and "GLSM aaaa11112222  h11=1  proven (filtration)  1 operators" in out
    assert "θ0^4 - z0*(3125*θ0^4 + 6250*θ0^3 + 4375*θ0^2 + 1250*θ0 + 120)" in out
    code, out = run("--check", "6", "--class", "aaaa")
    assert code == 0 and "1 operators annihilate the period through degree 6" in out
    code, out = run("--check", "6")
    assert code == 1 and "bbbb33334444: operator 1 does not annihilate" in out and "1 classes FAIL" in out
