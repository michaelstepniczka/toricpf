"""glsm_classes.py -- the favorable polytopes of data/polys{n}, grouped by their GLSM.

    python glsm_classes.py 4                      # -> ../outputs/h11_4/glsm_classes.json
    python glsm_classes.py 1 5 --cores 8          # h11 = 1..5
    python glsm_classes.py 4 --force              # recompute (else the cache is reused while
                                                  # data/polys4 is unchanged)

    from glsm_classes import glsm_dictionary
    D = glsm_dictionary(4)    # {GLSM (tuple of tuples): [vertices of each favorable polytope]}

WHAT "THE SAME GLSM" MEANS.  The period, the GKZ system, the secondary fan and so the
Picard-Fuchs ideal depend only on the lattice of linear relations among the points not
interior to facets (origin included), up to relabelling those points and changing the
basis of charges.  Two polytopes have the same relation lattice iff their configurations
of such points are related by a linear map defined over Q -- not necessarily a lattice
isomorphism.  The quintic and its Z/5 quotient (vertices e1, e2, e3, (1,2,3,5),
(-2,-3,-4,-5)) are different Kreuzer-Skarke polytopes with the one GLSM (-5; 1,1,1,1,1).
Writing the points in a basis of the lattice they span turns the rational equivalence into
a lattice one, so the key is computed in three steps:

  1. the points not interior to facets (CYTools), in a Z-basis of the lattice they span
     (flint HNF; the index of that lattice in N is recorded as lattice_index);
  2. the normal form of their convex hull in that lattice (CYTools' normal_form), and the
     points of the normal form not interior to facets, sorted, origin first;
  3. the relations among those points: the Hermite normal form (flint) of an integral
     kernel basis -- rows are charge vectors, columns the origin and then the sorted points.

The result is a canonical h11 x (h11 + 5) integer matrix: the dictionary key, also named by
a 12-digit hash (glsm_id).  It names the class; it is not a chart -- generate_pf.py records
the MUM chart its operators are written in.  Every polytope of a class is listed with its
vertices; the representative that generate_pf.py solves is the one of smallest
lattice_index (then smallest index in the file).

For h11 = 1 the five Kreuzer-Skarke polytopes give four classes: the quintic and its Z/5
quotient share one.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

from _common import (DATA, OUTPUTS, environment, file_fingerprint, glsm_id, h11_dir,
                     ignore_signals, now, polys_file, read_polys, stop_on_signals, write_json)


# ---------------------------------------------------------------- the canonical GLSM

def lattice_coordinates(points):
    """(coords, index): integer points (rows) in a Z-basis of the lattice they span, and the
    index of that lattice in Z^d.  flint: HNF for the basis, solve for the coordinates."""
    from flint import fmpz_mat
    M = fmpz_mat([[int(x) for x in v] for v in points])
    d = M.ncols()
    H = M.hnf()
    B = fmpz_mat([[int(H[i, j]) for j in range(d)] for i in range(d)])
    index = abs(int(B.det()))
    if index == 0:
        raise ValueError("the points do not span the lattice")
    X = B.transpose().solve(M.transpose())          # B^T X = M^T, i.e. M = X^T B
    coords = []
    for i in range(M.nrows()):
        row = []
        for j in range(d):
            x = X[j, i]
            if int(x.q) != 1:
                raise ArithmeticError("a point is not in the lattice spanned by the points")
            row.append(int(x.p))
        coords.append(row)
    return coords, index


def relation_lattice(points) -> list:
    """The canonical basis (row Hermite normal form) of the integer relations
    {l in Z^k : sum_j l_j (1, p_j) = 0}, columns = the origin, then `points` in the given
    order.  The integral kernel comes from the unimodular transform of an HNF (flint)."""
    from flint import fmpz_mat
    d = len(points[0])
    A = fmpz_mat([[1] + [0] * d] + [[1] + [int(x) for x in p] for p in points])
    k = A.nrows()
    _, T = A.hnf(transform=True)                    # H = T A, zero rows of H at the bottom
    r = A.rank()
    K = fmpz_mat([[int(T[i, j]) for j in range(k)] for i in range(r, k)])
    G = K.hnf()
    return [[int(G[i, j]) for j in range(k)] for i in range(G.nrows())]


def _nonzero(points):
    return [tuple(int(x) for x in v) for v in points if any(int(x) for x in v)]


def classify(vertices, favorable=None):
    """(glsm, info) for one polytope given by its vertices (N lattice, as CYTools reads
    them); glsm is None when the polytope is not favorable.  favorable=None asks CYTools."""
    from cytools import Polytope
    p = Polytope([[int(x) for x in v] for v in vertices])
    if favorable is None:
        favorable = bool(p.is_favorable(lattice="N"))
    info = {"favorable": bool(favorable)}
    if not favorable:
        return None, info
    pts = _nonzero(p.points_not_interior_to_facets())
    coords, index = lattice_coordinates(pts)
    nf = Polytope(coords).normal_form()
    cfg = sorted(_nonzero(Polytope([[int(x) for x in v] for v in nf])
                          .points_not_interior_to_facets()))
    if len(cfg) != len(pts):
        raise RuntimeError(f"normal form has {len(cfg)} points not interior to facets, "
                           f"the polytope {len(pts)}")
    glsm = relation_lattice(cfg)
    info.update(lattice_index=index, n_points=len(pts) + 1, h11=len(glsm))
    return glsm, info


def _classify_job(job):
    meta, verts, fav = job
    try:
        glsm, info = classify(verts, fav)
        return glsm, info, None
    except Exception as e:                                  # noqa: BLE001 -- recorded
        return None, {}, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- one h11

def build(n: int, data_dir=DATA, out_dir=OUTPUTS, cores: int = 1,
          recheck_favorable: bool = False, verbose: bool = True) -> dict:
    """Classify every polytope of data/polys{n}, write outputs/h11_{n}/glsm_classes.json and
    return its content.  The favorable flag of the list's header lines is trusted unless
    recheck_favorable (files without it are checked with CYTools)."""
    t0 = time.perf_counter()
    src = polys_file(n, data_dir)
    blocks = list(read_polys(src))
    jobs = [(meta, verts, None if recheck_favorable else meta.get("favorable"))
            for meta, verts in blocks]
    if cores > 1 and len(jobs) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(cores, len(jobs)), initializer=ignore_signals) as pool:
            results = list(pool.imap(_classify_job, jobs,
                                     chunksize=max(1, len(jobs) // (8 * cores))))
    else:
        results = [_classify_job(j) for j in jobs]
    classes, nonfav, errors = {}, [], []
    for (meta, verts), (glsm, info, err) in zip(blocks, results):
        if err:
            errors.append({"index": meta["index"], "error": err})
            continue
        if glsm is None:
            nonfav.append(meta["index"])
            continue
        gid = glsm_id(glsm)
        e = classes.setdefault(gid, {"glsm_id": gid, "h11": len(glsm), "kind": "points",
                                     "n_points": info["n_points"], "glsm": glsm,
                                     "polytopes": []})
        e["polytopes"].append({"index": meta["index"], "vertices": [list(v) for v in verts],
                               "lattice_index": info["lattice_index"],
                               "h21": meta.get("h21")})
    wrong_h11 = sorted(gid for gid, e in classes.items() if e["h11"] != n)
    for e in classes.values():
        e["polytopes"].sort(key=lambda q: (q["lattice_index"], q["index"]))
        e["representative"] = e["polytopes"][0]["index"]
    out = {"h11": n, "source": file_fingerprint(src), "created": now(),
           "environment": environment(),
           "n_polytopes": len(blocks), "n_favorable": len(blocks) - len(nonfav) - len(errors),
           "n_classes": len(classes), "nonfavorable": nonfav, "errors": errors,
           "wrong_h11": wrong_h11,
           "classes": sorted(classes.values(), key=lambda e: (e["n_points"], e["glsm_id"]))}
    path = write_json(h11_dir(n, out_dir) / "glsm_classes.json", out)
    if verbose:
        shared = [len(e["polytopes"]) for e in classes.values() if len(e["polytopes"]) > 1]
        flagged = sum(fav is not None for _, _, fav in jobs)
        how = ("from the file" if flagged == len(jobs) else "checked with CYTools" if not flagged
               else f"{flagged} from the file, {len(jobs) - flagged} checked with CYTools")
        print(f"h11 = {n}: {len(blocks)} polytopes in {src.name}, {out['n_favorable']} favorable "
              f"({how}), "
              f"{len(classes)} GLSM classes ({len(shared)} shared by 2+ polytopes"
              + (f", largest {max(shared)}" if shared else "") + f"), {len(errors)} errors"
              f" -> {path}  [{time.perf_counter() - t0:.1f}s]")
        for e in errors[:5]:
            print(f"   polytope #{e['index']}: {e['error']}")
        if wrong_h11:
            print(f"   WARNING: {len(wrong_h11)} classes have h11 != {n} (wrong file, or a "
                  f"favorable flag that is not right)")
    return out


def load_classes(n: int, data_dir=DATA, out_dir=OUTPUTS, cores: int = 1, force: bool = False,
                 verbose: bool = True) -> dict:
    """The content of outputs/h11_{n}/glsm_classes.json, rebuilt when missing, when the data
    file changed, or with force=True."""
    import json
    path = Path(out_dir) / f"h11_{n}" / "glsm_classes.json"
    if path.exists() and not force:
        cached = json.loads(path.read_text())
        try:
            fresh = file_fingerprint(polys_file(n, data_dir))["sha1"] == cached["source"]["sha1"]
        except FileNotFoundError:
            fresh = True                     # data moved away: keep what was computed
        if fresh:
            if verbose:
                print(f"h11 = {n}: {cached['n_classes']} GLSM classes from {path} (cached)")
            return cached
    return build(n, data_dir, out_dir, cores=cores, verbose=verbose)


def glsm_dictionary(n: int, data_dir=DATA, out_dir=OUTPUTS, cores: int = 1) -> dict:
    """{GLSM (tuple of tuples, canonical): [vertices of every favorable polytope with it]}."""
    C = load_classes(n, data_dir, out_dir, cores=cores, verbose=False)
    return {tuple(tuple(r) for r in e["glsm"]): [p["vertices"] for p in e["polytopes"]]
            for e in C["classes"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, help="h11 (or the smallest h11, with m)")
    ap.add_argument("m", type=int, nargs="?", help="the largest h11 (default: n)")
    ap.add_argument("--data", default=str(DATA), help="folder with polys{n}(.txt)")
    ap.add_argument("--out", default=str(OUTPUTS), help="outputs folder")
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    ap.add_argument("--recheck-favorable", action="store_true",
                    help="ask CYTools instead of trusting the flag in the file")
    a = ap.parse_args()
    stop_on_signals()                         # kill or a closed terminal: as Ctrl-C
    missing = []
    try:
        for n in range(a.n, (a.m or a.n) + 1):
            try:
                if a.force or a.recheck_favorable:
                    build(n, a.data, a.out, cores=a.cores, recheck_favorable=a.recheck_favorable)
                else:
                    load_classes(n, a.data, a.out, cores=a.cores)
            except FileNotFoundError as e:
                print(f"h11 = {n}: {e}")
                missing.append(n)
    except KeyboardInterrupt:                 # nothing half-written: the file is written at once
        print("\ninterrupted")
        raise SystemExit(130)
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
