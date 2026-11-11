"""The MUM chart census searched depth first (r3.10l): the same charts in the same order as the
numpy-screened walk of r3.7-r3.10j, the census's size before it is built, the cones chart, and
the bounds with their fallback.

The search may skip a run of h-subsets only when none of them is a chart, so its list must be
the walk's: checked on every stored hypersurface model (all charts, input scrambled), and on
h11 = 5 classes whose candidate lists are shuffled so that the first chart lies deep in the
order (fixed seeds). The h11 = 6 classes are those of a 200-class h11 = 6 sample whose chart
setup stopped (3 GB or 900 s): their CYTools charge matrices and Mori rays."""
import json
import random
from pathlib import Path

import pytest

import toricpf.ideal as I
from toricpf.examples import EXAMPLES
from toricpf.ideal import (ChartSearchTooLarge, check_mum_basis, cone_mum_chart, mum_bases,
                           mum_setup)

CASES = json.loads((Path(__file__).parent / "chart_search_cases.json").read_text())
HYPERSURFACES = [n for n, ex in EXAMPLES.items() if len(tuple(ex.get("negative") or (0,))) == 1]


def _scramble(Q, seed):
    rng = random.Random(seed)
    h = len(Q)
    U = [[int(i == j) for j in range(h)] for i in range(h)]
    for _ in range(3 * h):
        if h < 2:
            break
        i, j = rng.sample(range(h), 2)
        k = rng.choice([-1, 1])
        U[i] = [a + k * b for a, b in zip(U[i], U[j])]
    return [[sum(U[i][b] * Q[b][c] for b in range(h)) for c in range(len(Q[0]))] for i in range(h)]


def _prepared(Q, rays):
    """(Q with the origin column, the Mori rays' coordinates, the Kahler rays), as mum_bases."""
    Q = [tuple(int(x) for x in r) for r in Q]
    if any(sum(r) for r in Q):
        Q = [(-sum(r),) + r for r in Q]
    ys = []
    for r in rays:
        r = tuple(int(x) for x in r)
        if len(r) == len(Q[0]) - 1:
            r = (-sum(r),) + r
        ys.append(I._lattice_coordinates(Q, r))
    return Q, ys, I._extreme_rays(ys, len(Q))


def _walk(cands, Q, limit):
    """mum_bases' walk on a given candidate list: the screened combinations, the exact test."""
    h, ncol = len(Q), len(Q[0])
    out, seen = [], set()
    for X in I._screened_combinations(cands, h, Q, (0,), True):
        if abs(int(I._det_frac(X))) != 1:
            continue
        inv = I._inv_frac([list(x) for x in X])
        L = [tuple(int(sum(inv[b][a] * Q[b][j] for b in range(h))) for j in range(ncol))
             for a in range(h)]
        if any(l[0] > 0 for l in L) or I.support_dimension(L, (0,)) != h:
            continue
        if tuple(L) not in seen:
            seen.add(tuple(L))
            out.append((tuple(X), L))
            if len(out) >= limit:
                break
    return out


@pytest.mark.parametrize("name", HYPERSURFACES)
@pytest.mark.parametrize("seed", [None, 1, 2])
def test_search_lists_the_walks_charts(name, seed):
    ex = EXAMPLES[name]
    Q = ex.get("mum_charges") or ex["charges"]
    if seed is not None:
        Q = _scramble(Q, seed)
    walk = mum_bases(Q, ex["mori_rays"], search="walk", limit=50)
    dfs = mum_bases(Q, ex["mori_rays"], search="dfs", limit=50)
    assert [X for X, _ in dfs] == [X for X, _ in walk]
    assert [L for _, L in dfs] == [L for _, L in walk]


@pytest.mark.parametrize("gid", sorted(CASES["h5"]))
@pytest.mark.parametrize("seed", [3, 4])
def test_shuffled_candidates_h11_5(gid, seed):
    """The first chart deep in the order: the same first three charts as the walk."""
    case = CASES["h5"][gid]
    Q, ys, K = _prepared(case["charges"], case["mori_rays"])
    cands = I._census_candidates(K, len(Q))
    random.Random(seed).shuffle(cands)
    st = {}
    dfs = I._lex_mum_bases(cands, Q, ys, limit=3, stats=st)
    assert [X for X, _ in dfs] == [X for X, _ in _walk(cands, Q, 3)]
    assert st["nodes"] > 0


def test_candidate_list_is_the_old_list():
    case = CASES["h5"]["513baaf0d2bc"]
    Q, ys, K = _prepared(case["charges"], case["mori_rays"])
    h = len(Q)
    old = list(K)
    for sub in __import__("itertools").combinations(K, h):
        if I._rank_frac(sub) < h:
            continue
        for v in I.parallelepiped_points(sub):
            if v not in old:
                old.append(v)
    assert I._census_candidates(K, h) == old
    size = I.census_size(K, h)
    assert size["rays"] == len(K) and len(old) <= len(K) + size["points"]


@pytest.mark.parametrize("gid", ["6c274a42cfd6", "77c21b612a2a"])
def test_stopped_h11_6_classes(gid):
    """The sample's export stopped these in the chart search (900 s; 3.3 GB within 5 s): chart 0
    now in a handful of nodes, and the same chart as a prototype of the search found."""
    case = CASES["h6"][gid]
    st = {}
    (X, L), = mum_bases(case["charges"], case["mori_rays"], limit=1, stats=st)
    check_mum_basis(L, case["mori_rays"])
    assert st["search"] == "dfs" and st["nodes"] <= 20
    Q, ys, K = _prepared(case["charges"], case["mori_rays"])
    cands = I._census_candidates(K, len(Q))
    assert [cands.index(x) for x in X] == case["chart0_candidate_indices"]


@pytest.mark.slow
@pytest.mark.parametrize("gid", ["6253c08aaa88", "eb5dcc7944ec"])
def test_stopped_h11_6_classes_slow(gid):
    case = CASES["h6"][gid]
    (X, L), = mum_bases(case["charges"], case["mori_rays"], limit=1)
    check_mum_basis(L, case["mori_rays"])
    Q, ys, K = _prepared(case["charges"], case["mori_rays"])
    cands = I._census_candidates(K, len(Q))
    assert [cands.index(x) for x in X] == case["chart0_candidate_indices"]


@pytest.mark.parametrize("name", HYPERSURFACES)
def test_cones_chart_is_a_mum_chart(name):
    ex = EXAMPLES[name]
    Q = ex.get("mum_charges") or ex["charges"]
    st = {}
    X, L = cone_mum_chart(Q, ex["mori_rays"], stats=st)
    check_mum_basis(L, ex["mori_rays"])
    assert all(row[0] <= 0 for row in L) and abs(int(I._det_frac([list(x) for x in X]))) == 1


@pytest.mark.parametrize("gid", sorted(CASES["h6"]))
def test_cones_chart_h11_6(gid):
    case = CASES["h6"][gid]
    X, L = cone_mum_chart(case["charges"], case["mori_rays"])
    check_mum_basis(L, case["mori_rays"])


def test_bounds_and_fallback():
    case = CASES["h6"]["3c062b3c7a58"]                # 1889814 parallelepiped points
    with pytest.raises(ChartSearchTooLarge) as exc:
        mum_bases(case["charges"], case["mori_rays"], limit=1, max_points=200_000)
    assert exc.value.size == 1889814
    s = mum_setup(case["charges"], case["mori_rays"], lazy=True, census_max_points=200_000,
                  chart_fallback="cones")
    assert s["chart_choice"]["method"] == "cones"
    assert s["chart_choice"]["fallback_from"] == "census"
    check_mum_basis(s["charges"], case["mori_rays"])
    ex = EXAMPLES["OCTIC"] if "OCTIC" in EXAMPLES else EXAMPLES[HYPERSURFACES[0]]
    Q = ex.get("mum_charges") or ex["charges"]
    s0 = mum_setup(Q, ex["mori_rays"], lazy=True, census_max_points=10 ** 9,
                   chart_fallback="cones")
    assert s0["chart_choice"] is None and s0["chart_search"]["search"] == "dfs"


def test_node_bound():
    case = CASES["h5"]["513baaf0d2bc"]
    Q, ys, K = _prepared(case["charges"], case["mori_rays"])
    cands = I._census_candidates(K, len(Q))
    random.Random(3).shuffle(cands)
    with pytest.raises(ChartSearchTooLarge):
        I._lex_mum_bases(cands, Q, ys, limit=1, max_nodes=3)
