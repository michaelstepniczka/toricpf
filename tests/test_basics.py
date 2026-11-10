"""Unit tests: the period, operator algebra, parsing, charts, certificates, the package surface."""
import json
import os
import random
import subprocess
import sys
import warnings
from math import factorial
from pathlib import Path

import pytest

import toricpf
import toricpf.ideal as pf
from toricpf import GLSMPeriod, PFOperator, certify_annihilation, gkz_operators
from toricpf.examples import EXAMPLES, operators

ROOT = Path(__file__).resolve().parents[1]
QUINTIC = [[-5, 1, 1, 1, 1, 1]]
OCTIC = [[-4, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, -2]]


def random_operator(h, rng, terms=5, order=2, zdeg=1):
    t = {}
    for _ in range(terms):
        a = tuple(rng.randrange(zdeg + 1) for _ in range(h))
        b = tuple(rng.randrange(order + 1) for _ in range(h))
        t[(a, b)] = rng.randrange(-9, 10)
    return PFOperator(t, h=h)


def test_version_and_public_names():
    assert isinstance(toricpf.__version__, str) and toricpf.__version__
    assert all(hasattr(toricpf, n) for n in toricpf.__all__)
    assert all(hasattr(pf, n) for n in pf.__all__)


def test_quintic_coefficients():
    P = GLSMPeriod(QUINTIC)
    for n in range(8):
        assert P.coeff((n,)) == factorial(5 * n) // factorial(n) ** 5


def test_origin_column_is_prepended():
    with_origin, without = GLSMPeriod(OCTIC), GLSMPeriod([r[1:] for r in OCTIC])
    for n in [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2)]:
        assert with_origin.coeff(n) == without.coeff(n)


def test_theta_z_commutation():
    h = 2
    th, z = PFOperator.theta(0, h), PFOperator.z(0, h)
    assert th * z == z * th + z                     # theta z = z (theta + 1)
    assert (PFOperator.theta(1, h) * z) == z * PFOperator.theta(1, h)


def test_composition_is_associative_and_theta_mul_agrees():
    rng = random.Random(3)
    for _ in range(5):
        A, B, C = (random_operator(2, rng) for _ in range(3))
        assert (A * B) * C == A * (B * C)
        assert A.theta_mul(1) == PFOperator.theta(1, 2) * A
        assert A.theta_power_mul((1, 2)) == PFOperator.monomial((0, 0), (1, 2)) * A


def test_parse_print_round_trip():
    rng = random.Random(5)
    ops = list(operators("OCTIC")) + [random_operator(3, rng, terms=7) for _ in range(5)]
    for op in ops:
        assert PFOperator.from_string(op.to_str(factor=False), op.h, index_base=0) == op
        assert PFOperator.from_string(op.to_mathematica(factor=False), op.h) == op


def test_change_chart_round_trip():
    N, Ninv = [[1, 0], [1, 1]], [[1, 0], [-1, 1]]
    for op in operators("OCTIC"):
        back = op.change_chart(N).change_chart(Ninv)
        assert back.strip_content().normalized() == op.strip_content().normalized()


def test_box_operators_are_certified_and_a_wrong_one_is_not():
    for g in gkz_operators(OCTIC):
        assert certify_annihilation(g, OCTIC).ok
        terms = dict(g.terms)
        k = sorted(terms)[0]
        terms[k] += 1
        assert not certify_annihilation(PFOperator(terms, h=2), OCTIC).ok


def test_stored_examples_parse():
    assert {"FIVE_RAY", "X30", "OCTIC", "H5", "THIN5"} <= set(EXAMPLES)
    assert sorted(g.order for g in operators("X30")) == [2] * 6 + [3] * 5


def test_notebooks_are_valid_and_compile():
    for path in sorted((ROOT / "examples").glob("*.ipynb")):
        nb = json.loads(path.read_text())
        assert nb["nbformat"] == 4 and nb["cells"], path.name
        for c in nb["cells"]:
            assert "id" in c, path.name
            if c["cell_type"] == "code":
                compile("".join(c["source"]), f"{path.name}:{c['id']}", "exec")


def _fresh(code):
    """Run code in a fresh interpreter (the backend must not be installed by other tests)."""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ), timeout=600)
    assert r.returncode == 0, r.stderr


def test_multimodular_is_not_installed_on_import():
    _fresh("import toricpf, toricpf.ideal as pf, toricpf.multimodular as mm\n"
           "assert not getattr(pf.PFIdeal.__init__, '_mm', False)\n"
           "I = pf.PFIdeal(pf.GLSMPeriod([[-5, 1, 1, 1, 1, 1]]))\n"
           "assert I.method == 'modular' and not hasattr(I, 'mm')\n"
           "try:\n    pf.PFIdeal(pf.GLSMPeriod([[-5, 1, 1, 1, 1, 1]]), rows='identity')\n"
           "except TypeError:\n    pass\nelse:\n    raise AssertionError('backend option accepted')\n")


def test_multimodular_loads_on_first_use():
    _fresh("import toricpf, toricpf.ideal as pf\n"
           "I = pf.PFIdeal(pf.GLSMPeriod([[-5, 1, 1, 1, 1, 1]]), method='multimodular', rows='identity')\n"
           "assert getattr(pf.PFIdeal.__init__, '_mm', False) and I.method == 'multimodular'\n"
           "I.build(4, 1)\n"
           "assert [g.order for g in I] == [4] and I.rank_certificate()['complete']\n")


def _stand_in_markov(directory, body):
    directory.mkdir(parents=True, exist_ok=True)
    fake = directory / "markov"
    fake.write_text("#!/bin/sh\n" + body + "\n")
    fake.chmod(0o755)
    return fake


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for 4ti2 is a shell script")
@pytest.mark.parametrize("ending, status", [("exit 134", "exit status 134 (SIGABRT"),
                                            ("kill -ABRT $$", "killed by SIGABRT")])
def test_a_broken_4ti2_falls_back_to_the_graver_set(tmp_path, monkeypatch, ending, status):
    """A 4ti2 in the environment that crashes (as a Homebrew 4ti2 did on macOS) is reported
    once, quoting what it printed, and replaced by toricpf's own Graver set, exactly as when
    4ti2 is missing."""
    fake = _stand_in_markov(tmp_path / "bin", f"echo 'dyld: Library not loaded: libgmp.10.dylib' >&2\n{ending}")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert pf.four_ti_2_available()["markov_exe"] == str(fake)
    Q = EXAMPLES["FIVE_RAY"]["charges"]
    with pytest.warns(RuntimeWarning, match="Library not loaded") as rec:
        assert pf.markov_monomials(Q) == pf.graver_monomials(Q)
    assert status in str(rec[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # reported once per program
        assert pf.markov_monomials(Q) == pf.graver_monomials(Q)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for 4ti2 is a shell script")
def test_4ti2_outside_the_environment_is_ignored(tmp_path, monkeypatch):
    """A markov program elsewhere on the PATH (a Homebrew 4ti2, say) is never run."""
    _stand_in_markov(tmp_path / "elsewhere", "exit 134")
    monkeypatch.setenv("PATH", f"{tmp_path / 'elsewhere'}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "env"))
    assert pf.four_ti_2_available() == {"markov_exe": None, "graver_exe": None}
    Q = EXAMPLES["FIVE_RAY"]["charges"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pf.markov_monomials(Q) == pf.graver_monomials(Q)


def test_a_search_is_gauged_by_its_own_products():
    """r3.11.4: a search on V has as unknowns V's monomials minus the leading monomials of the
    products inside V, whatever was searched before.  The quintic's operator L (support {0, 1}):
    after a search on {0, 1, 2, 3}, a search on {1, 3} -- which holds no product z^c L -- gauges
    nothing and leaves the order's table as it was (until r3.11.4 it took the union's pivots,
    among them a leading monomial of z L or z^2 L); a set containing the earlier ones keeps the
    order's table."""
    I = pf.PFIdeal(pf.GLSMPeriod([[-5, 1, 1, 1, 1, 1]]))
    found = I.search(4, frozenset({(0,), (1,), (2,), (3,)}))
    assert [g.order for g in found] == [4] and not I.steps[-1].own_gauge
    T = I._table(4)
    rows, piv = len(T.rows), dict(T.piv)
    assert any(a in ((1,), (3,)) for a, _ in piv)        # what the union would have gauged
    assert I.search(4, frozenset({(1,), (3,)})) == []
    st = I.steps[-1]
    assert st.own_gauge and st.n_gauged == 0 and st.n_columns == st.n_monomials
    assert I._table(4) is T and len(T.rows) == rows and dict(T.piv) == piv
    assert I.search(4, frozenset({(0,), (1,), (2,), (3,), (4,)})) == []
    assert not I.steps[-1].own_gauge and len(I._table(4).rows) > rows


def test_auto_chart_with_identity_rows_skips_the_dense_chart(monkeypatch):
    """r3.11.5: chart='auto' with identity rows always stays in the MUM chart, so the dense
    chart (a Fourier-Motzkin elimination over Q, most of a solve's setup at h11 = 7) is not
    computed; with series rows it still is."""
    import toricpf.driver as drv
    Q = [[-4, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, -2]]      # the octic
    calls = []
    real = drv.dense_chart
    monkeypatch.setattr(drv, "dense_chart", lambda *a, **k: calls.append(a) or real(*a, **k))
    Q_run, dense, why = drv.choose_chart(Q, chart="auto", series_rows=False)
    assert Q_run == Q and dense is None and why.startswith("MUM chart") and not calls
    drv.choose_chart(Q, chart="auto", series_rows=True)
    assert len(calls) == 1
    with pytest.raises(ValueError):
        drv.choose_chart(Q, chart="nonsense", series_rows=False)
