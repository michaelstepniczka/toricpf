"""scripts/wall_groups.py: the phases grouped by Wall data, and c3 on the groups.  Against
tests/standin/cytools; the records are written by hand."""
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
STANDIN = Path(__file__).resolve().parent / "standin"
sys.path.insert(0, str(SCRIPTS))

import export_classes as ec  # noqa: E402
import phase_classes as pc  # noqa: E402
import wall_groups as wg  # noqa: E402


@pytest.fixture
def standin(monkeypatch):
    for name in [m for m in sys.modules if m == "cytools" or m.startswith("cytools.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(STANDIN))
    import cytools
    return cytools


def test_selftest(standin):
    assert wg.selftest(say=lambda *a: None)


def test_groups_and_c3(standin, tmp_path):
    """The octic and the flop model's two phases share their Wall data (the published numbers:
    kappa 8, 4, c2 56, 24, chi -168), the bicubic does not.  c3 constant on the groups passes; a
    group with two values of c3 is reported and fails."""
    d = tmp_path / "data" / "h11_2"
    d.mkdir(parents=True)
    classes = [ec.model_class(n, glsm_id=f"{k + 1:012x}")[0] for k, n in
               enumerate(["flop, diagonal c-d", "octic", "bicubic"])]
    (d / "glsm_classes.json").write_text(json.dumps({"classes": classes}))
    out = tmp_path / "out"
    assert pc.write_phases(2, tmp_path / "data", out, say=lambda *a: None) == 0
    assert wg.analyse(2, out, wall_only=True, say=lambda *a: None) == 0
    J = json.loads((out / "h11_2" / "wall_groups.json").read_text())
    assert J["n_groups"] == 2 and J["n_buckets"] == 2 and J["undecided"] == []
    assert sorted(len(g["phases"]) for g in J["groups"]) == [1, 3]
    W = [json.loads(x) for x in (out / "h11_2" / "wall_data.jsonl").read_text().splitlines()]
    assert len(W) == 4 and {w["h21"] for w in W} == {86, 83}
    entries = json.loads((out / "h11_2" / "phase_classes.json").read_text())["classes"]
    recs = [{"glsm_id": e["glsm_id"], "status": "proven", "c3": 1, "c3_kappa": 1, "finished_ts": 1.0}
            for e in entries]
    ledger = out / "h11_2" / "records.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert wg.analyse(2, out, say=lambda *a: None) == 0
    text = (out / "h11_2" / "wall_groups.txt").read_text()
    assert "c3 is constant on every group" in text and "groups holding phases of more than one GLSM class: 1" in text
    recs[1]["c3"] = 0                                   # the flop model's second phase
    ledger.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert wg.analyse(2, out, say=lambda *a: None) == 1
    assert "DIFFERENT c3" in (out / "h11_2" / "wall_groups.txt").read_text()
    assert wg.main(["9", "--out", str(out)]) == 2


def test_inequivalent_data_are_not_matched():
    k1, k2 = [[0, 0, 0, 8], [0, 0, 1, 4]], [[0, 0, 0, 8], [0, 0, 1, 2]]
    assert wg.find_map(k1, [56, 24], k2, [56, 24], 2, radius=4) is None
    assert wg.invariants(k1, [56, 24], 2, 86) != wg.invariants(k2, [56, 24], 2, 86)
    assert wg.find_map(k1, [56, 24], k1, [56, 24], 2) == [(1, 0), (0, 1)]


def test_larger_maps_and_orbit_mates():
    """The octic's Wall data in a basis changed by A (entries up to 4): not matched with maps of
    entries up to 3, matched with 4; phases of one orbit are joined without a search."""
    import itertools
    k1, c1, h = [[0, 0, 0, 8], [0, 0, 1, 4]], [56, 24], 2
    A = [[1, 3], [1, 4]]
    T = wg.tensor(k1, h)
    k2 = [[a, b, c, int(wg._form(T, A[a], A[b], A[c]))]
          for a, b, c in itertools.combinations_with_replacement(range(h), 3)]
    c2 = [sum(A[a][i] * c1[i] for i in range(h)) for a in range(h)]
    items = [("x", k1, c1, h, 86), ("y", k2, c2, h, 86)]
    of, nb, und = wg.group(items, radius=2, max_radius=3)
    assert nb == 1 and of["x"] != of["y"] and und == [("x", "y")]
    of, nb, und = wg.group(items, radius=2, max_radius=4)
    assert of["x"] == of["y"] and und == []
    of, nb, und = wg.group(items, radius=2, max_radius=3, same={"x": ("c", 0), "y": ("c", 0)})
    assert of["x"] == of["y"] and und == []
