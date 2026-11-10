"""graver_compare.py -- the package's truncated Graver set against 4ti2's Graver basis, per class
(r3.9e): whether 4ti2 could replace the scan of the box |m_a| <= 3 (7^h coefficient vectors,
unusable from about h11 = 7-8), and whether that would change the rungs.

    python graver_compare.py 5 98e32f910967 95e4939b20fb       # classes of a ledger, by id prefix
    python graver_compare.py 5 --sample 20                       # 20 proven classes at random
    python graver_compare.py 6 --sample 20 --bound 3             # once the h11 = 6 sample has records

Per class, from its record (charges = the MUM chart the scan used):
  * scan: graver_monomials(charges, bound) -- its time, the number of Graver vectors and of
    monomials {0} + {m+, m-}, the largest total degree;
  * 4ti2: markov_basis_4ti2(charges, "graver") -- the full Graver basis of the lattice, its
    time, the same counts, and how many of its vectors fall outside the box |m_a| <= bound;
  * the comparison: the scan's monomials not among 4ti2's (an element that is minimal in the
    box but not in the lattice) and 4ti2's inside the box not among the scan's (there should be
    none: a Graver element inside the box is minimal there).
With no 4ti2 in the environment only the scan columns are printed.  Nothing is written.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUTPUTS, h11_dir, import_pf, last_records  # noqa: E402


def _monomials(vectors_m):
    """{0} + {m+, m-} for coefficient vectors m."""
    if not vectors_m:
        return frozenset()
    h = len(vectors_m[0])
    out = {(0,) * h}
    for m in vectors_m:
        out.add(tuple(max(x, 0) for x in m))
        out.add(tuple(max(-x, 0) for x in m))
    return frozenset(out)


def compare(Q, pf, bound: int) -> dict:
    """The two Graver sets of the chart Q (charge rows), side by side."""
    h = len(Q)
    t0 = time.perf_counter()
    scan = pf.graver_monomials(Q, bound)
    t_scan = time.perf_counter() - t0
    out = {"h": h, "scan_s": round(t_scan, 2), "scan_monomials": len(scan),
           "scan_maxdeg": max(sum(m) for m in scan)}
    if pf.four_ti_2_available().get("graver_exe") is None:
        return out
    t0 = time.perf_counter()
    basis = pf.markov_basis_4ti2(Q, "graver")
    t_4ti2 = time.perf_counter() - t0
    if basis is None:
        out["4ti2"] = "failed"
        return out
    coords = []
    for v in basis:
        m = pf._lattice_coordinates(Q, tuple(int(x) for x in v))
        if m is None:
            out["4ti2"] = "a vector outside the lattice of the charge rows"
            return out
        coords.append(tuple(m))
    full = _monomials(coords)
    inside = [m for m in coords if max(abs(x) for x in m) <= bound]
    full_in = _monomials(inside)
    out.update({"4ti2_s": round(t_4ti2, 2), "4ti2_vectors": len(coords),
                "4ti2_monomials": len(full), "4ti2_maxdeg": max(sum(m) for m in full),
                "4ti2_outside_box": len(coords) - len(inside),
                "scan_not_in_4ti2": len(scan - full), "4ti2_box_not_in_scan": len(full_in - scan)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("n", type=int, help="h11")
    ap.add_argument("ids", nargs="*", help="glsm_id prefixes")
    ap.add_argument("--sample", type=int, default=0, help="this many proven classes at random")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bound", type=int, default=3, help="the scan's box |m_a| <= bound (the scan uses 3)")
    ap.add_argument("--out", default=str(OUTPUTS))
    a = ap.parse_args()
    pf, _, _ = import_pf()
    recs = last_records(sorted(h11_dir(a.n, a.out).glob("records*.jsonl")))
    chosen = [g for g in recs if any(g.startswith(p) for p in a.ids)]
    if a.sample:
        proven = sorted(g for g, r in recs.items() if r.get("status") == "proven" and r.get("charges"))
        random.seed(a.seed)
        chosen += random.sample(proven, min(a.sample, len(proven)))
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        ap.error("name classes (id prefixes) or --sample N")
    print(f"h11 = {a.n}: {len(chosen)} classes; 4ti2: "
          f"{pf.four_ti_2_available().get('graver_exe') or 'not available'}")
    keys = ("scan_s", "scan_monomials", "scan_maxdeg", "4ti2_s", "4ti2_vectors", "4ti2_monomials",
            "4ti2_maxdeg", "4ti2_outside_box", "scan_not_in_4ti2", "4ti2_box_not_in_scan")
    print("glsm_id       " + "  ".join(f"{k:>12}" for k in keys))
    for g in chosen:
        r = recs[g]
        if not r.get("charges"):
            print(f"{g}  (no charges in its record)")
            continue
        res = compare([tuple(int(x) for x in row) for row in r["charges"]], pf, a.bound)
        extra = f"  4ti2: {res['4ti2']}" if isinstance(res.get("4ti2"), str) else ""
        print(f"{g}  " + "  ".join(f"{str(res.get(k, '-')):>12}" for k in keys) + extra, flush=True)


if __name__ == "__main__":
    main()
