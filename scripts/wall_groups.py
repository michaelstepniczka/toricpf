"""wall_groups.py -- the phases grouped by Wall data: is c3 the same for diffeomorphic Calabi-Yaus?

    python wall_groups.py 3 5 --out ../phases --cores 8        # after phase_classes.py and the solves
    python wall_groups.py 3 5 --out ../phases --wall-only      # 1. only: no records needed
    python wall_groups.py --selftest                           # needs CYTools

By Wall's theorem a simply connected Calabi-Yau threefold with torsion-free cohomology is fixed
up to diffeomorphism by its Hodge numbers, its triple intersection form kappa and c2, the last
two up to a change of basis of H^2(X, Z).  The number of order-2 generators of the Picard-Fuchs
ideal is C(h, 2) whatever the Calabi-Yau.  The number of order-3 generators, c3, is that of the
generic (instanton-corrected) Yukawa cubic, which Wall data bound (c3 <= c3(kappa)) but do not
contain.  This script asks whether c3 is constant on the phases with equivalent Wall data.

  1. For every entry of OUT/h11_N/phase_classes.json (phase_classes.py), from CYTools: h21, and
     kappa and c2 in CYTools' own basis of the phase's triangulation, kept in
     OUT/h11_N/wall_data.jsonl (resumable).
  2. Buckets by invariants of (kappa, c2) under GL(h, Z): h21, the gcd of kappa's entries and of
     c2's, and for the small primes p (p^h <= 20000) the number of x in F_p^h with each value of (kappa(x, x, x),
     c2 . x, det kappa(x, ., .)) mod p.  Different invariants prove inequivalence.
  3. Inside a bucket, a search for A in GL(h, Z) carrying one (kappa, c2) to the other, in both
     directions: the images of the basis vectors among the vectors with entries up to --radius
     (2, then up to --max-radius, 8) that have the right kappa(v, v, v) and c2 . v, by
     backtracking (at most --max-nodes steps a try).  Phases of one class in one orbit
     (phase_classes.py's "orbit": exchanged by an automorphism of the points) are joined without
     a search.  A map found proves equivalence (it is checked exactly).  A pair with equal
     invariants and no map found is undecided and reported; so
         number of buckets  <=  number of Wall classes  <=  number of groups by maps found,
     and the count is exact when the two agree.
  4. With the phases' records (OUT/h11_N/records*.jsonl, generate_pf.py --classes): c3 and
     c3(kappa) on every group.  A group of proven phases with two values of c3 is listed: two
     diffeomorphic Calabi-Yaus told apart by their periods.

Phases whose polytope has lattice_index > 1 (a free quotient: pi_1 != 0, where Wall's theorem
does not apply as stated) are grouped the same way and marked.  Writes wall_data.jsonl,
wall_groups.json and wall_groups.txt in OUT/h11_N.  Needs numpy; step 1 needs CYTools.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import Counter
from math import gcd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402
from _common import last_records, write_json  # noqa: E402

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23)       # those with p^h <= POINTS are used
POINTS = 20000


# ---------------------------------------------------------------- step 1: Wall data from CYTools

def wall_data(entry: dict) -> dict:
    """{"h21", "kappa": [[a, b, c, v], ...], "c2": [...]} of a phase entry, in CYTools' basis."""
    import export_classes as xc
    import generate_pf as gp
    cy = gp._phase_cy(gp._task(entry))
    h = len(entry["phase"]["points"]) - 5
    kappa = xc.kappa_from_any(cy.intersection_numbers(in_basis=True), h)
    c2 = [xc._frac_of(x) for x in xc._tolist(cy.second_chern_class(in_basis=True))]
    if any(v.denominator != 1 for v in list(kappa.values()) + c2) or len(c2) != h:
        raise ValueError("kappa or c2 from CYTools is not integral in its basis")
    try:
        h21 = int(cy.h21())
    except AttributeError:
        h21 = int(cy.h12())
    return {"h21": h21, "kappa": [[a, b, c, int(v)] for (a, b, c), v in sorted(kappa.items())],
            "c2": [int(v) for v in c2]}


def _job(entry):
    try:
        return entry["glsm_id"], wall_data(entry), None
    except Exception as e:                                   # noqa: BLE001 -- listed, exit 1
        return entry["glsm_id"], None, f"{type(e).__name__}: {e}"


def collect(d: Path, entries, cores=1, say=print) -> tuple:
    """({phase id: wall data}, errors), reading and extending d/wall_data.jsonl."""
    import export_classes as xc
    path = d / "wall_data.jsonl"
    have = {r["glsm_id"]: r for r in _common.read_jsonl(path)} if path.exists() else {}
    todo = [e for e in entries if e["glsm_id"] not in have]
    errors, t0 = [], time.monotonic()
    if todo:
        say(f"  Wall data from CYTools for {len(todo)} phases ({len(have)} kept)")
        with open(path, "a") as f:
            def keep(r):
                pid, data, err = r
                if err:
                    errors.append((pid, err))
                    return
                have[pid] = dict(data, glsm_id=pid)
                f.write(json.dumps(have[pid], separators=(",", ":")) + "\n")
                f.flush()

            if cores <= 1 or len(todo) <= 1:
                for e in todo:
                    keep(_job(e))
            else:
                ex = xc._pool(cores, len(todo))
                try:
                    for r in ex.map(_job, todo, chunksize=8):
                        keep(r)
                except KeyboardInterrupt:
                    xc._stop(ex)
                    raise
                ex.shutdown(wait=True)
        say(f"  done in {time.monotonic() - t0:.0f} s")
    return have, errors


# ---------------------------------------------------------------- steps 2 and 3: equivalence

def tensor(kappa, h):
    """The full symmetric h x h x h integer array of kappa (rows [a, b, c, v], a <= b <= c)."""
    import numpy as np
    T = np.zeros((h, h, h), dtype=object)
    for a, b, c, v in kappa:
        for i, j, k in set(itertools.permutations((a, b, c))):
            T[i][j][k] = int(v)
    return T


def _cubic(T, V):
    """kappa(v, v, v) for the rows v of V (exact: Python integers)."""
    import numpy as np
    h = T.shape[0]
    out = np.zeros(len(V), dtype=object)
    for a in range(h):
        for b in range(h):
            for c in range(h):
                if T[a][b][c]:
                    out = out + T[a][b][c] * V[:, a] * V[:, b] * V[:, c]
    return out


def _box(h, r):
    import numpy as np
    return np.array(list(itertools.product(range(-r, r + 1), repeat=h)), dtype=object)


def invariants(kappa, c2, h, h21) -> tuple:
    """A tuple that equivalent Wall data share."""
    import numpy as np
    T = tensor(kappa, h)
    out = [h, h21, gcd(*[int(r[3]) for r in kappa]) if kappa else 0, gcd(*[int(x) for x in c2]) if c2 else 0]
    for p in PRIMES:
        if p ** h > POINTS:
            break
        V = np.array(list(itertools.product(range(p), repeat=h)), dtype=object)
        cub = _cubic(T, V) % p
        lin = (V @ np.array([int(x) for x in c2], dtype=object)) % p
        # det of the matrix kappa(x, ., .) mod p: entries reduced first, so the float determinant is exact
        Tp = (T % p).astype(np.int64)
        M = np.einsum("abc,na->nbc", Tp, V.astype(np.int64)) % p
        det = np.rint(np.linalg.det(M.astype(float))).astype(np.int64) % p
        out.append(tuple(sorted(Counter(zip(cub.tolist(), lin.tolist(), det.tolist())).items())))
    return tuple(out)


def _form(T, u, v, w):
    h = len(u)
    return sum(T[a][b][c] * u[a] * v[b] * w[c] for a in range(h) for b in range(h) for c in range(h)
               if T[a][b][c] and u[a] and v[b] and w[c])


def _det(M):
    from fractions import Fraction
    A = [[Fraction(x) for x in r] for r in M]
    n, d = len(A), Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return 0
        if p != c:
            A[c], A[p] = A[p], A[c]
            d = -d
        d *= A[c][c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            if f:
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return int(d)


_BOX = {}                                               # (target, radius) -> box values, the last few
_BOX_KEEP = 4


def _box_values(key, T2, c2, h, radius):
    """(the box's vectors, kappa2(v, v, v), c2_2 . v) in machine integers, kept for the last few targets."""
    import numpy as np
    k = (key, radius)
    if k not in _BOX:
        V = np.array(list(itertools.product(range(-radius, radius + 1), repeat=h)), dtype=np.int64)
        T = T2.astype(np.int64)
        cub = np.einsum("nbc,nb,nc->n", np.einsum("na,abc->nbc", V, T), V, V)
        while len(_BOX) >= _BOX_KEEP:
            del _BOX[next(iter(_BOX))]
        _BOX[k] = (V, cub, V @ np.array([int(x) for x in c2], dtype=np.int64))
    return _BOX[k]


MAX_NODES = 2_000_000


def find_map(k1, c1, k2, c2, h, radius=2, max_nodes=MAX_NODES, key=None):
    """Vectors v_0, ..., v_(h-1) (a matrix of determinant +-1) with kappa2(v_a, v_b, v_c) =
    kappa1(a, b, c) and c2_2 . v_a = c2_1[a]: the change of basis carrying the first Wall data to
    the second.  None if there is none with entries up to `radius` (or the search was cut)."""
    T1, T2 = tensor(k1, h), tensor(k2, h)
    V, cub, lin = _box_values(key if key is not None else repr((k2, c2)), T2, c2, h, radius)
    cands = []
    for a in range(h):
        ok = (cub == int(T1[a][a][a])) & (lin == int(c1[a]))
        cands.append([tuple(int(x) for x in v) for v in V[ok] if any(v)])
        if not cands[-1]:
            return None
    order = sorted(range(h), key=lambda a: len(cands[a]))
    chosen, nodes = {}, [0]

    def fits(a, v):
        for b, w in chosen.items():
            if _form(T2, v, v, w) != T1[a][a][b] or _form(T2, v, w, w) != T1[a][b][b]:
                return False
        for (b, w), (c, x) in itertools.combinations(chosen.items(), 2):
            if _form(T2, v, w, x) != T1[a][b][c]:
                return False
        return True

    def go(i):
        if i == h:
            M = [chosen[a] for a in range(h)]
            return M if abs(_det(M)) == 1 else None
        a = order[i]
        for v in cands[a]:
            nodes[0] += 1
            if nodes[0] > max_nodes:
                return None
            if fits(a, v):
                chosen[a] = v
                M = go(i + 1)
                if M is not None:
                    return M
                del chosen[a]
        return None

    return go(0)


def _maps(x, y, r, max_nodes) -> bool:
    """Is there a change of basis with entries up to r carrying x's Wall data to y's, or y's to x's?"""
    return (find_map(x[1], x[2], y[1], y[2], y[3], radius=r, max_nodes=max_nodes, key=y[0]) is not None
            or find_map(y[1], y[2], x[1], x[2], x[3], radius=r, max_nodes=max_nodes, key=x[0]) is not None)


def group(items, radius=2, max_radius=8, max_nodes=MAX_NODES, same=None, say=print) -> tuple:
    """items: [(id, kappa, c2, h, h21)]; same: {id: key}, items with one key known to be
    equivalent (phases exchanged by an automorphism of the points), joined without a search.
    ({id: group number}, number of buckets, undecided pairs): groups by maps found inside the
    buckets of equal invariants."""
    same = same or {}
    buckets = {}
    for it in items:
        buckets.setdefault(invariants(it[1], it[2], it[3], it[4]), []).append(it)
    of, undecided, n = {}, [], 0
    for members in buckets.values():
        reps, by_key = [], {}                               # (group number, item); same-key -> group
        for it in members:
            k = same.get(it[0])
            if k is not None and k in by_key:
                of[it[0]] = by_key[k]
                continue
            found = None
            for r in range(radius, max_radius + 1):          # small maps first, over every group
                for g, rep in reps:
                    if _maps(rep, it, r, max_nodes):
                        found = g
                        break
                if found is not None or not reps:
                    break
            if found is None:
                undecided += [(rep[0], it[0]) for _, rep in reps]
                reps.append((n, it))
                found, n = n, n + 1
            of[it[0]] = found
            if k is not None:
                by_key[k] = found
    return of, len(buckets), undecided


# ---------------------------------------------------------------- step 4: c3 on the groups

def analyse(n, out_dir, cores=1, wall_only=False, radius=2, max_radius=8, max_nodes=MAX_NODES,
            say=print) -> int:
    d = Path(out_dir) / f"h11_{n}"
    pfile = d / "phase_classes.json"
    if not pfile.exists():
        say(f"h11 = {n}: no {pfile}; skipped")
        return 2
    entries = json.loads(pfile.read_text())["classes"]
    say(f"h11 = {n}: {len(entries)} phases of {pfile}")
    W, errors = collect(d, entries, cores, say)
    recs = {} if wall_only else last_records(sorted(d.glob("records*.jsonl")))
    items, info, same = [], {}, {}
    for e in entries:
        w = W.get(e["glsm_id"])
        if w is None:
            continue
        items.append((e["glsm_id"], w["kappa"], w["c2"], n, w["h21"]))
        if e["phase"].get("orbit"):
            same[e["glsm_id"]] = (e["class_id"], min(e["phase"]["orbit"]))
        r = recs.get(e["glsm_id"]) or {}
        info[e["glsm_id"]] = {"class_id": e["class_id"], "phase": e["phase"]["index"], "h21": w["h21"],
                              "quotient": (e["polytopes"][0].get("lattice_index") or 1) > 1,
                              "status": r.get("status"), "c3": r.get("c3"), "c3_kappa": r.get("c3_kappa")}
    t0 = time.monotonic()
    of, n_buckets, undecided = group(items, radius, max_radius, max_nodes, same, say)
    groups = {}
    for pid, g in of.items():
        groups.setdefault(g, []).append(pid)
    simply = [g for g, ms in groups.items() if not any(info[m]["quotient"] for m in ms)]
    sizes = Counter(len(ms) for ms in groups.values())
    mixed, kmixed, shared = [], [], 0
    for g, ms in sorted(groups.items()):
        proven = [m for m in ms if info[m]["status"] == "proven"]
        if len({info[m]["class_id"] for m in ms}) > 1:
            shared += 1
        if len({info[m]["c3"] for m in proven}) > 1:
            mixed.append(ms)
        if len({info[m]["c3_kappa"] for m in proven if info[m]["c3_kappa"] is not None}) > 1:
            kmixed.append(ms)
    L = [f"h11 = {n}: {len(items)} phases with Wall data",
         f"buckets of equal invariants (h21, gcds, point counts mod small primes): {n_buckets}",
         f"groups by changes of basis found: {len(groups)}"
         + (" -- equal to the buckets: this is the number of classes of Wall data" if len(groups) == n_buckets
            else f" -- {len(undecided)} pairs with equal invariants and no map found (undecided)"),
         f"groups without a quotient polytope (pi_1 = 0): {len(simply)}",
         f"phases per group: {dict(sorted(sizes.items()))}",
         f"groups holding phases of more than one GLSM class: {shared}"]
    if not wall_only:
        n_rec = sum(1 for v in info.values() if v["status"] is not None)
        L.append(f"phases with a record: {n_rec}; proven: {sum(1 for v in info.values() if v['status'] == 'proven')}")
        L.append(f"groups whose proven phases have two values of c3: {len(mixed)}"
                 + ("" if mixed else "  (c3 is constant on every group)"))
        for ms in mixed[:30]:
            L.append("  DIFFERENT c3: " + ", ".join(f"{m} c3={info[m]['c3']} c3(kappa)={info[m]['c3_kappa']}"
                                                   for m in ms))
        L.append(f"groups whose phases have two values of c3(kappa) (must be none): {len(kmixed)}")
        pairs = Counter((info[ms[0]]["c3"], info[ms[0]]["c3_kappa"]) for ms in groups.values()
                        if info[ms[0]]["status"] == "proven")
        L.append("groups by (c3, c3(kappa)) of their first phase: "
                 + ", ".join(f"{k}: {v}" for k, v in sorted(pairs.items(), key=str)))
    for a, b in undecided[:20]:
        L.append(f"  undecided: {a} ~? {b}")
    for pid, err in errors[:20]:
        L.append(f"ERROR {pid}: {err}")
    L.append(f"[grouping {time.monotonic() - t0:.0f} s]")
    text = "\n".join(L)
    (d / "wall_groups.txt").write_text(text + "\n")
    write_json(d / "wall_groups.json", {
        "h11": n, "n_buckets": n_buckets, "n_groups": len(groups), "undecided": undecided,
        "groups": [{"group": g, "phases": [dict(info[m], phase_id=m) for m in ms]}
                   for g, ms in sorted(groups.items())]})
    say(text)
    return 1 if errors or mixed or kmixed else 0


# ---------------------------------------------------------------- self-test (CYTools)

def selftest(say=print) -> bool:
    """With CYTools: P(1,1,2,2,2)[8] and both phases of the flop model have the same Wall data
    (three phases, one group, the map found), the bicubic another; and a scrambled basis is undone."""
    import export_classes as xc
    import phase_classes as pc
    items, ok = [], True
    for name in ("octic", "flop, diagonal c-d", "bicubic"):
        q = xc.MODELS[name]["polytopes"][0]
        entry = {"glsm_id": name, "representative": q["index"], "polytopes": [q]}
        for e in pc.phase_entries(entry, pc.phases_of(entry)):
            w = wall_data(e)
            items.append((e["glsm_id"], w["kappa"], w["c2"], 2, w["h21"]))
    of, n_buckets, undecided = group(items, say=say)
    by = {}
    for pid, g in of.items():
        by.setdefault(g, []).append(pid)
    sizes = sorted(len(v) for v in by.values())
    good = sizes == [1, 3] and n_buckets == 2 and not undecided
    say(f"octic, the flop model's two phases, the bicubic: groups of sizes {sizes}, {n_buckets} buckets: "
        f"{'PASS' if good else 'FAIL'}")
    ok &= good
    _, k, c, h, h21 = items[0]
    A = [[1, 2], [1, 3]]
    T = tensor(k, h)
    Ai = [[3, -2], [-1, 1]]                                  # e_a = sum_b Ai[a][b] f_b in the new basis f
    k2 = [[a, b, cc, int(_form(T, A[a], A[b], A[cc]))] for a, b, cc in
          itertools.combinations_with_replacement(range(h), 3)]
    c2 = [sum(A[a][i] * c[i] for i in range(h)) for a in range(h)]
    M = find_map(k, c, k2, c2, h, radius=3)
    good = M is not None and invariants(k, c, h, h21) == invariants(k2, c2, h, h21) and \
        (M == Ai or abs(_det(M)) == 1)
    say(f"a scrambled basis is undone: {M}: {'PASS' if good else 'FAIL'}")
    ok &= good
    say("SELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("n", type=int, nargs="?", help="h11 (or the smallest, with m)")
    ap.add_argument("m", type=int, nargs="?", help="the largest h11 (default n)")
    ap.add_argument("--out", default=None, help="the folder of the phases (h11_N/phase_classes.json)")
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--wall-only", action="store_true", help="group the phases without their records")
    ap.add_argument("--radius", type=int, default=2, help="the largest entry of a change of basis, first try")
    ap.add_argument("--max-radius", type=int, default=8, help="... and the last")
    ap.add_argument("--max-nodes", type=int, default=MAX_NODES, help="backtracking steps of one try")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.n is None or a.out is None:
        ap.error("give h11 and --out (or --selftest)")
    _common.stop_on_signals()
    worst = 0
    try:
        for n in range(a.n, (a.m or a.n) + 1):
            worst = max(worst, analyse(n, a.out, cores=a.cores, wall_only=a.wall_only, radius=a.radius,
                                       max_radius=a.max_radius, max_nodes=a.max_nodes))
    except KeyboardInterrupt:
        print("\ninterrupted; the Wall data collected so far are kept", flush=True)
        return 130
    return worst


if __name__ == "__main__":
    sys.exit(main())
