"""phase_classes.py -- every phase of every GLSM class, as classes generate_pf.py can solve, and the
comparison of those solves with the classes' records.

    python phase_classes.py 3 5 --data ../outputs --out ../phases --cores 8     # 1. the phases
    python generate_pf.py 5 --classes ../phases/h11_5/phase_classes.json --out ../phases --cores 8
                                                                                # 2. solve them
    python phase_classes.py 3 5 --data ../outputs --out ../phases --compare     # 3. compare
    python phase_classes.py --selftest                                          # needs CYTools

A PHASE of a class is a class of fine regular star triangulations (FRSTs) of its representative
under 2-face equivalence: the triangulations with the same triangles on the 2-faces of the
polytope give the same Calabi-Yau, so each phase is one Calabi-Yau, one Mori cone cap and one
large complex structure point of the mirror family.  generate_pf.py solves every class at one of
them: solve(points=...) takes CYTools' default triangulation and builds its MUM chart from that
triangulation's cap.  The Picard-Fuchs ideal over C(z) does not depend on the phase (a monomial
change of chart is an automorphism of C(z)<theta> that keeps the order filtration), so a solve
at another phase must return the same ideal.  This script sets up that test with the scan's own
code:

  1. (default) for each class of DATA/h11_N/glsm_classes.json: one FRST per phase of the
     representative from CYTools' NTFE algorithm (Polytope.ntfe_frsts), or, with --frsts all or
     a CYTools without it, all FRSTs (Polytope.all_triangulations, TOPCOM); either way they are
     grouped here by their triangles on the 2-faces, computed from the vertices; one
     entry per phase in OUT/h11_N/phase_classes.json, of kind "triangulation", carrying one
     triangulation of the phase.  CYTools' default triangulation represents its own phase,
     which comes first (phase 0, "default": true); --skip-default leaves that phase out, since
     the class's record is already a solve there; --orbits keeps one phase of each orbit
     under the linear automorphisms of the points (the "FRST classes" of Gendler et al.,
     arXiv:2310.06820: phases an automorphism exchanges are one computation with the columns
     relabelled).  The id of a phase is its class's glsm_id
     followed by three hexadecimal digits, the phase's number.
  2. generate_pf.py --classes solves each entry with solve(cy=...), the Calabi-Yau of that
     triangulation: the same options, ladder, certificates and records as for a class.
  3. --compare: each phase's record against its class's record in DATA (compare_ledgers.py's
     compare: status, route, filled, dims, c3, the orders of the basis, and the fingerprint of
     the phase's basis moved into the class record's chart -- equal fingerprints are the same
     ideal over C(z)).  A phase that the search did not close (not proven, timeout, ...) is
     counted apart: it says the ladder ran out in that chart, not that the ideal differs.
     c3(kappa), which does depend on the phase, is tabulated against c3.

Writes OUT/h11_N/phase_classes.json and phase_classes.summary.txt (step 1), and
OUT/h11_N/phase_compare.txt and phase_compare.json (step 3).  DATA is only read.  Step 1 needs
CYTools with TOPCOM; step 3 needs toricpf (python-flint) for the fingerprints, and --no-move
compares without them.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402
from _common import OUTPUTS, h11_dir, last_records, write_json  # noqa: E402

SCHEMA = "toricpf-phase-classes/1"
ID_DIGITS = 3                    # hexadecimal digits of a phase's number in its id
OPEN = ("not proven", "error", "timeout", "crashed")


def phase_id(class_id: str, k: int) -> str:
    if not 0 <= k < 16 ** ID_DIGITS:
        raise ValueError(f"phase {k} of {class_id}: more than {16 ** ID_DIGITS} phases")
    return f"{class_id}{k:0{ID_DIGITS}x}"


# ---------------------------------------------------------------- the phases of one class

def point_automorphisms(pts) -> list:
    """The permutations of the points (origin first) induced by linear maps: perm[j] = the position
    of the image of point j.  A lattice automorphism of the polytope is one of them (for a polytope
    whose points do not span the lattice, a map of the lattice they span); each maps the relation
    lattice to itself with its columns relabelled, 2-faces to 2-faces, and so phases to phases."""
    import export_classes as xc
    pts = [tuple(int(x) for x in q) for q in pts]
    d, where = len(pts[0]), {q: j for j, q in enumerate(pts)}
    basis = []
    for j, q in enumerate(pts):
        if xc._rank([pts[i] for i in basis] + [q]) > len(basis):
            basis.append(j)
        if len(basis) == d:
            break
    Binv = xc._inverse([[pts[j][i] for j in basis] for i in range(d)])     # columns: the basis points
    out = []
    for T in itertools.permutations(range(1, len(pts)), d):
        A = [[sum(pts[T[k]][i] * Binv[k][j] for k in range(d)) for j in range(d)] for i in range(d)]
        perm = [where.get(tuple(sum(A[i][k] * q[k] for k in range(d)) for i in range(d))) for q in pts]
        if None not in perm and len(set(perm)) == len(pts):
            out.append(perm)
    return out


def phase_orbits(phases, perms) -> list:
    """The orbits of the phases under the point automorphisms, each as the sorted list of its
    phases' numbers."""
    key = {tuple(sorted(tuple(t) for t in ph["two_faces"])): ph["index"] for ph in phases}
    orbit = {}
    for two, i in key.items():
        if i in orbit:
            continue
        members = {key[img] for g in perms
                   if (img := tuple(sorted(tuple(sorted(g[j] for j in t)) for t in two))) in key} | {i}
        for m in members:
            orbit[m] = sorted(members)
    return [orbit[ph["index"]] for ph in phases]


def phases_of(entry: dict, max_frsts: int = 100000, frsts: str = "auto") -> dict:
    """{"phases": [...], "n_frst": ...} for a class of glsm_classes.json (kind "points"): its
    phases, CYTools' default triangulation's first, each with one triangulation as simplices on
    the polytope's points not interior to facets (CYTools' order, origin first)."""
    import export_classes as xc
    from cytools import Polytope
    rep = next(p for p in entry["polytopes"] if p["index"] == entry["representative"])
    p = Polytope([[int(x) for x in v] for v in rep["vertices"]])
    pts = xc._points(p.points_not_interior_to_facets())
    if not pts or any(pts[0]):
        raise ValueError("the origin is not the first of the polytope's points")
    on = xc.facets_through(pts, rep["vertices"])

    def shape(t):
        S, two, _, _ = xc._shape(t, pts, on)
        return S, tuple(tuple(x) for x in two)

    S0, two0 = shape(p.triangulate())
    capped = False
    how = "all_triangulations"

    def collect(found):
        nonlocal capped
        got = {two0: [S0]}
        for k, t in enumerate(found):
            if k >= max_frsts:
                capped = True
                break
            S, two = shape(t)
            if S not in got.setdefault(two, []):
                got[two].append(S)
        return got

    groups = None
    if frsts in ("auto", "ntfe"):                 # CYTools' NTFE algorithm: one FRST per 2-face class
        try:                                      # (all of them: N is not set)
            groups, how = collect(p.ntfe_frsts()), "ntfe_frsts"
        except Exception as e:                               # noqa: BLE001 -- an older CYTools, or a
            if frsts == "ntfe":                              # triangulation that is not an FRST of
                raise                                        # these points: list them all instead
            how = f"all_triangulations (ntfe_frsts: {type(e).__name__})"
    if groups is None:
        groups = collect(p.all_triangulations(only_fine=True, only_regular=True, only_star=True,
                                              as_list=False))
    order = [two0] + sorted(k for k in groups if k != two0)
    out = _phases(order, groups, two0, pts)
    perms = point_automorphisms(pts)
    for ph, orb in zip(out, phase_orbits(out, perms)):
        ph["orbit"] = orb                         # the phases an automorphism of the points maps it to
    return {"n_frst": sum(len(v) for v in groups.values()), "capped": capped, "how": how,
            "n_automorphisms": len(perms), "phases": out}


def _phases(order, groups, two0, pts) -> list:
    return [{"index": i, "of": len(order), "default": two == two0, "n_frst": len(groups[two]),
             "points": [list(q) for q in pts], "simplices": groups[two][0],
             "two_faces": [list(x) for x in two]} for i, two in enumerate(order)]


def phase_entries(entry: dict, found: dict, skip_default: bool = False, orbits: bool = False) -> list:
    """The entries of phase_classes.json for one class; with orbits, one phase (the first) of
    each orbit under the automorphisms of the points."""
    out = []
    for ph in found["phases"]:
        if skip_default and ph["default"]:
            continue
        if orbits and ph["index"] != min(ph.get("orbit") or [ph["index"]]):
            continue
        out.append({"glsm_id": phase_id(entry["glsm_id"], ph["index"]), "class_id": entry["glsm_id"],
                    "h11": entry.get("h11"), "kind": "triangulation", "glsm": entry.get("glsm"),
                    "n_points": entry.get("n_points", len(ph["points"])),
                    "representative": entry["representative"],
                    "polytopes": [q for q in entry["polytopes"] if q["index"] == entry["representative"]],
                    "phase": ph})
    return out


def _job(args):
    entry, max_frsts, frsts = args
    t0 = time.perf_counter()
    try:
        return entry["glsm_id"], phases_of(entry, max_frsts, frsts), None, time.perf_counter() - t0
    except Exception as e:                                   # noqa: BLE001 -- listed, exit 1
        return entry["glsm_id"], None, f"{type(e).__name__}: {e}", time.perf_counter() - t0


def _class_file_two_faces(d: Path) -> dict:
    """{glsm_id: the record phase's triangles on the 2-faces} from DATA/h11_N/classes.jsonl
    (export_classes.py), when it is there: a check that the default triangulation's phase is the
    record's."""
    out = {}
    path = d / "classes.jsonl"
    if not path.exists():
        return out
    for line in _common.read_jsonl(path):
        mp0 = (line.get("mum_points") or [None])[0] or {}
        two = (mp0.get("phase") or {}).get("two_faces")
        if two is not None:
            out[line["glsm_id"]] = sorted(tuple(sorted(int(x) for x in t)) for t in two)
    return out


def write_phases(n, data_dir, out_dir, cores=1, skip_default=False, orbits=False, only=None, limit=None,
                 max_frsts=100000, frsts="auto", say=print) -> int:
    import export_classes as xc
    src = Path(data_dir) / f"h11_{n}"
    cfile = src / "glsm_classes.json"
    if not cfile.exists():
        say(f"h11 = {n}: no {cfile}; skipped")
        return 2
    if Path(out_dir).resolve() == Path(data_dir).resolve():
        say("--out must not be the folder of the classes' own records (--data)")
        return 2
    C = json.loads(cfile.read_text())
    classes = [e for e in C["classes"] if e.get("kind", "points") == "points"]
    if only:
        classes = [e for e in classes if any(e["glsm_id"].startswith(p) for p in only)]
    if limit:
        classes = classes[:limit]
    recs = last_records(sorted(src.glob("records*.jsonl")))
    known = _class_file_two_faces(src)
    say(f"h11 = {n}: {len(classes)} classes of {cfile}, on {cores} process{'es' if cores > 1 else ''}")
    results, t0 = {}, time.monotonic()
    tasks = [(e, max_frsts, frsts) for e in classes]

    def keep(r):
        results[r[0]] = r
        if len(results) % 200 == 0 or len(results) == len(tasks):
            say(f"  {len(results)}/{len(tasks)}  [{time.monotonic() - t0:.0f} s]")

    if cores <= 1 or len(tasks) <= 1:
        for t in tasks:
            keep(_job(t))
    else:
        ex = xc._pool(cores, len(tasks))
        try:
            for r in ex.map(_job, tasks, chunksize=4):
                keep(r)
        except KeyboardInterrupt:
            xc._stop(ex)
            raise
        ex.shutdown(wait=True)
    entries, errors, lines = [], [], []
    n_frst, n_ph, other_seconds, all_seconds, disagree, capped = Counter(), Counter(), 0.0, 0.0, [], []
    hows, n_orb = Counter(), Counter()
    for e in classes:
        gid, found, err, _ = results[e["glsm_id"]]
        if err:
            errors.append((gid, err))
            continue
        e = dict(e, h11=n)
        new = phase_entries(e, found, skip_default, orbits)
        n_orb[len({tuple(ph['orbit']) for ph in found['phases']})] += 1
        entries += new
        n_frst[found["n_frst"]] += 1
        hows[found["how"]] += 1
        n_ph[len(found["phases"])] += 1
        if found["capped"]:
            capped.append(gid)
        sec = float((recs.get(gid) or {}).get("seconds") or 0)
        all_seconds += sec * len(new)
        other_seconds += sec * sum(1 for x in new if not x["phase"]["default"])
        if gid in known and known[gid] != sorted(tuple(t) for t in found["phases"][0]["two_faces"]):
            disagree.append(gid)
    d = h11_dir(n, out_dir)
    total = sum(k * v for k, v in n_ph.items())
    write_json(d / "phase_classes.json", {
        "schema": SCHEMA, "h11": n, "created": _common.now(),
        "source": {"classes": str(cfile.name), "skip_default": bool(skip_default), "orbits": bool(orbits)},
        "n_classes": len(classes) - len(errors), "n_phases": total, "classes": entries})
    lines.append(f"h11 = {n}: {len(classes) - len(errors)} classes, {total} phases, "
                 f"{len(entries)} entries written{' (default phases left out)' if skip_default else ''}"
                 f"{' (one phase per orbit)' if orbits else ''}")
    lines.append(f"triangulations from: {dict(hows)}")
    lines.append(f"triangulations looked at per class: {dict(sorted(n_frst.items()))}")
    lines.append(f"phases per class: {dict(sorted(n_ph.items()))}")
    lines.append(f"classes with more than one phase: {sum(v for k, v in n_ph.items() if k > 1)}")
    lines.append(f"phases up to automorphisms of the points (orbits): {sum(k * v for k, v in n_orb.items())}; "
                 f"per class: {dict(sorted(n_orb.items()))}")
    if recs:
        lines.append(f"worker-hours if every entry costs what its class's record did: {all_seconds / 3600:.1f} "
                     f"({other_seconds / 3600:.1f} of them for the phases other than the default)")
    if known:
        lines.append("default triangulation's phase = the class file's phase: "
                     + ("all" if not disagree else f"NOT for {len(disagree)}: {disagree[:10]}"))
    if capped:
        lines.append(f"FRST enumeration stopped at --max-frsts for {len(capped)}: {capped[:10]}")
    for gid, err in errors:
        lines.append(f"ERROR {gid}: {err}")
    text = "\n".join(lines)
    (d / "phase_classes.summary.txt").write_text(text + "\n")
    say(text)
    say(f"  -> {d / 'phase_classes.json'}")
    return 1 if errors or disagree else 0


# ---------------------------------------------------------------- the comparison

def compare_phases(n, data_dir, out_dir, move=True, say=print) -> int:
    from compare_ledgers import compare, moved_fingerprint
    d = Path(out_dir) / f"h11_{n}"
    pfile = d / "phase_classes.json"
    if not pfile.exists():
        say(f"h11 = {n}: no {pfile}; skipped")
        return 2
    entries = json.loads(pfile.read_text())["classes"]
    A = last_records(sorted((Path(data_dir) / f"h11_{n}").glob("records*.jsonl")))
    B = last_records(sorted(d.glob("records*.jsonl")))
    mover = moved_fingerprint if move else None
    tally, differ, open_, pairs, rows, checked = Counter(), [], [], Counter(), [], 0
    by_class = {}
    for e in entries:
        gid, pid, ph = e["class_id"], e["glsm_id"], e["phase"]
        a, b = A.get(gid), B.get(pid)
        row = {"class_id": gid, "phase_id": pid, "phase": ph["index"], "default": ph["default"],
               "status": (b or {}).get("status"), "class_status": (a or {}).get("status")}
        rows.append(row)
        if b is None:
            tally["not run yet"] += 1
            continue
        if b.get("status") in OPEN:
            tally[f"open: {b.get('status')}"] += 1
            open_.append(f"{pid} (phase {ph['index']}): {b.get('status')}"
                         + (f", S_k {b.get('dims')}" if b.get("dims") else "")
                         + (f", {b.get('error')}" if b.get("error") else ""))
            continue
        row.update(c3=b.get("c3"), c3_kappa=b.get("c3_kappa"), seconds=b.get("seconds"))
        pairs[(b.get("c3"), b.get("c3_kappa"))] += 1
        by_class.setdefault(gid, []).append(b)
        if a is None or a.get("status") != "proven":
            tally["proven, the class's record is not"] += 1
            continue
        res = compare(a, b, mover)
        fp = None
        if mover is not None:
            fa = a.get("fingerprint") or moved_fingerprint(a, a)
            fb = moved_fingerprint(b, a)
            fp = None if fa is None or fb is None else fa == fb
            checked += fp is not None
        row.update(differs=res["answer"], same_ideal=fp)
        if res["answer"] or fp is False:
            tally["DIFFERENT ANSWER"] += 1
            differ.append(f"{pid} (phase {ph['index']}{', default' if ph['default'] else ''}): "
                          f"{res['answer'] or ['fingerprint']}")
        else:
            tally["same answer" + ("" if fp or mover is None else " (ideal not compared)")] += 1
    varies = sum(1 for bs in by_class.values() if len({b.get("c3_kappa") for b in bs}) > 1)
    c3_differs = [g for g, bs in by_class.items() if len({b.get("c3") for b in bs}) > 1]
    bound = [g for g, bs in by_class.items()
             if any(b.get("c3") is not None and b.get("c3_kappa") is not None and b["c3"] > b["c3_kappa"]
                    for b in bs)]
    attained = sum(1 for bs in by_class.values()
                   if any(b.get("c3") is not None and b.get("c3") == b.get("c3_kappa") for b in bs))
    L = [f"h11 = {n}: {len(entries)} phases of {len({e['class_id'] for e in entries})} classes; "
         f"{len(B)} phase records"]
    for k, v in sorted(tally.items()):
        L.append(f"  {k}: {v}")
    L.append("the ideal compared by fingerprint in the class record's chart: "
             + (f"{checked} phases" if mover is not None else "not done (--no-move)"))
    L.append("phases by (c3 of the solve, c3(kappa) of the phase): "
             + ", ".join(f"{k}: {v}" for k, v in sorted(pairs.items(), key=str)))
    L.append(f"classes whose c3 differs between phases (must be none): {len(c3_differs)} {c3_differs[:10]}")
    L.append(f"classes with c3 > c3(kappa) at some phase (must be none): {len(bound)} {bound[:10]}")
    L.append(f"classes whose c3(kappa) differs between their solved phases: {varies}")
    L.append(f"classes with c3 = c3(kappa) at one of their solved phases: {attained} of {len(by_class)}")
    secs = sum(float(b.get("seconds") or 0) for b in B.values())
    L.append(f"worker-hours of the phase records: {secs / 3600:.1f}")
    for x in differ[:50]:
        L.append("DIFFERENT " + x)
    for x in open_[:50]:
        L.append("open " + x)
    text = "\n".join(L)
    (d / "phase_compare.txt").write_text(text + "\n")
    write_json(d / "phase_compare.json", {"h11": n, "tally": dict(tally), "phases": rows})
    say(text)
    return 1 if differ or c3_differs or bound else 0


# ---------------------------------------------------------------- self-test (CYTools)

def selftest(say=print) -> bool:
    """With CYTools (and TOPCOM): the phases of three small models, and each phase's
    triangulation rebuilt as generate_pf.py's worker rebuilds it (_phase_cy)."""
    import export_classes as xc
    import generate_pf as gp
    ok = True
    for name, want in (("quintic", 1), ("octic", 1), ("flop, diagonal c-d", 2)):
        m = xc.MODELS.get(name)
        if m is None:
            continue
        q = m["polytopes"][0]
        entry = {"glsm_id": "0" * 12, "representative": q["index"], "polytopes": [q], "h11": None}
        found = phases_of(entry)
        good = len(found["phases"]) == want and found["phases"][0]["default"]
        for e in phase_entries(entry, found):
            cy = gp._phase_cy(gp._task(e))
            t = cy.triangulation()
            S, two = xc._shape(t, xc._points(t.polytope().points_not_interior_to_facets()),
                               xc.facets_through([tuple(x) for x in e["phase"]["points"]], q["vertices"]))[:2]
            good &= S == e["phase"]["simplices"] and two == e["phase"]["two_faces"]
            base = gp._base(e, 0)
            good &= base["class_id"] == entry["glsm_id"] and base["phase"]["index"] == e["phase"]["index"]
        say(f"{name}: {found['n_frst']} FRSTs, {len(found['phases'])} phase(s) "
            f"{[p['n_frst'] for p in found['phases']]}: {'PASS' if good else 'FAIL'}")
        ok &= good
    say("SELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("n", type=int, nargs="?", help="h11 (or the smallest, with m)")
    ap.add_argument("m", type=int, nargs="?", help="the largest h11 (default n)")
    ap.add_argument("--data", default=str(OUTPUTS), help="the folder of the classes' records (h11_N/)")
    ap.add_argument("--out", default=None, help="the folder of the phases (h11_N/phase_classes.json)")
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--skip-default", action="store_true",
                    help="leave out the default triangulation's phase (the class's record is a solve there)")
    ap.add_argument("--orbits", action="store_true",
                    help="one phase of each orbit under the automorphisms of the points: phases an "
                         "automorphism exchanges are one computation with the columns relabelled")
    ap.add_argument("--only", help="a comma list of glsm_id prefixes")
    ap.add_argument("--limit", type=int, help="at most this many classes per h11 (a trial)")
    ap.add_argument("--max-frsts", type=int, default=100000)
    ap.add_argument("--frsts", choices=("auto", "ntfe", "all"), default="auto",
                    help="where the triangulations come from: CYTools' Polytope.ntfe_frsts (one per "
                         "2-face class), all_triangulations (TOPCOM: every FRST), or the first where "
                         "CYTools has it, else the second (auto)")
    ap.add_argument("--compare", action="store_true", help="step 3: the phases' records against the classes'")
    ap.add_argument("--no-move", action="store_true", help="with --compare: no fingerprints (no toricpf)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.n is None or a.out is None:
        ap.error("give h11 and --out (or --selftest)")
    _common.stop_on_signals()
    only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
    worst = 0
    try:
        for n in range(a.n, (a.m or a.n) + 1):
            if a.compare:
                worst = max(worst, compare_phases(n, a.data, a.out, move=not a.no_move))
            else:
                worst = max(worst, write_phases(n, a.data, a.out, cores=a.cores, skip_default=a.skip_default,
                                                orbits=a.orbits,
                                                only=only, limit=a.limit, max_frsts=a.max_frsts,
                                                frsts=a.frsts))
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
        return 130
    return worst


if __name__ == "__main__":
    sys.exit(main())
