"""compare_ledgers.py -- two runs of the same classes, class by class: did the answer change?

    python compare_ledgers.py 4 --out ../outputs ../outputs_r36          # every class both folders have
    python compare_ledgers.py 4 --out ../outputs ../outputs_r36 --show   # also the per-class lines
    python compare_ledgers.py 4 c57f67d59c3e e693b3088fdb --out ../outputs ../outputs_g3

The regression test for a new revision (or a new option: --certify basis against all, --ladder
cost against fixed): the SAME ideal must come out -- status, route, filled, dims, c3, the orders
of the basis, and (records since r3.6.1) the fingerprint, canonical for the C(z)-span of the
basis whatever its presentation -- whatever the ladder or the certification mode did on the
way.  What may differ: the closing rung, the z-degrees and the number of terms (a presentation
is not canonical: the ladder and Reduce change them -- 69 of the 73 classes flagged between the
r3.5 and r3.6 ledgers of h11 = 4 differed in z-degrees only), the seconds, n_certified /
n_uncertified.

The fingerprint is computed in the record's chart (its `charges`), so it compares only between
records written in the same chart: r3.7 keeps r3.6's chart, a different chart (another basis=,
a direct chart construction) makes the fingerprints incomparable.  Such pairs are reported as
'chart differs' and their answer is compared without the fingerprint.

Prints the counts of classes that agree on the answer, that differ on the answer (listed: these
need looking at), and that differ only in presentation or time, then the time totals of both
runs.  When some charts differ, the totals of the classes proven in both are also split by
chart: the classes in the same chart run the same computation in both runs, so their ratio is
the load between the runs, and the classes in another chart are read against it.  Reads the
most recent record of each class in each folder; nothing is written.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import h11_dir, last_records  # noqa: E402

ANSWER = ("status", "route", "filled", "dims", "c3", "orders", "fingerprint")   # must agree
PRESENTATION = ("closing_rung", "z_degrees", "n_terms", "n_basis", "proven_rung", "last_resort", "chart")


def _recs(n, out_dir):
    return last_records(sorted(h11_dir(n, out_dir).glob("records*.jsonl")))


def _norm(r, key):
    v = r.get(key)
    if key in ("orders", "z_degrees") and v is not None:
        return sorted(v)
    if key == "n_terms" and v is not None:
        return sum(v)
    if key == "dims" and v is not None:
        return {str(k): list(x) for k, x in v.items()}
    if key == "chart":
        c = r.get("charges")
        return None if c is None else [list(map(int, row)) for row in c]
    return v


def _ladder_seconds(r) -> float:
    """The rungs' seconds, summed over the record's ladder: comparable across revisions, unlike
    'seconds', which before r3.7 includes the MUM chart search."""
    return sum(float(e.get("seconds") or 0) for e in r.get("ladder") or ())


def _chart_relation(a: dict, b: dict) -> str:
    ca, cb = _norm(a, "chart"), _norm(b, "chart")
    if ca is None or cb is None:
        return "chart not recorded"
    return "same chart" if ca == cb else "chart differs"


def by_chart(A: dict, B: dict, ids) -> list:
    """Time totals of the classes proven in both runs, split by chart:
    [(relation, classes, seconds A, seconds B, ladder A, ladder B)].  A class in the same chart
    runs the same computation in both, so the ratio of that group is the load between the two
    runs; the group whose chart differs (--mum-chart direct, say) is read against it."""
    both = [g for g in ids if A[g].get("status") == "proven" and B[g].get("status") == "proven"]
    out = []
    for rel in ("same chart", "chart differs", "chart not recorded"):
        gs = [g for g in both if _chart_relation(A[g], B[g]) == rel]
        if gs:
            out.append((rel, len(gs),
                        sum(float(A[g].get("seconds") or 0) for g in gs),
                        sum(float(B[g].get("seconds") or 0) for g in gs),
                        sum(_ladder_seconds(A[g]) for g in gs),
                        sum(_ladder_seconds(B[g]) for g in gs)))
    return out


def folder_labels(paths) -> list:
    """Names for the two outputs folders: their own names, with the parent folder when these
    are the same (the main repository's outputs against a worktree's), else A and B."""
    names = [Path(p).name for p in paths]
    if names[0] == names[1]:
        names = ["/".join(Path(p).resolve().parts[-2:]) for p in paths]
    return names if names[0] != names[1] else ["A", "B"]


def _fingerprints(a: dict, b: dict) -> tuple:
    """The two records' fingerprints taken in one chart, or (None, None): their own when they
    were written in the same chart (or a chart is not recorded); when one of them hopped
    (--chart-hop, r3.10j) from the chart the other was written in, its basis's fingerprint moved
    back there (chart_choice["fingerprint_first_chart"]) against the other's."""
    ca, cb = _norm(a, "chart"), _norm(b, "chart")
    if ca == cb or None in (ca, cb):
        return a.get("fingerprint"), b.get("fingerprint")
    for x, other in ((a, cb), (b, ca)):
        ch = x.get("chart_choice") or {}
        if ch.get("method") == "hop" and ch.get("first_charges") == other:
            moved = ch.get("fingerprint_first_chart")
            return (moved, b.get("fingerprint")) if x is a else (a.get("fingerprint"), moved)
    return None, None


def compare(a: dict, b: dict) -> dict:
    """{'answer': [keys that differ], 'presentation': [keys that differ]}.  The fingerprint
    (records since r3.6.1: canonical for the C(z)-span of the basis) is compared only when
    both records carry one taken in the same chart (_fingerprints: a record that hopped carries
    one moved back into its first chart); it is the one test that does not depend on the
    presentation."""
    fa, fb = _fingerprints(a, b)
    answer = [k for k in ANSWER if k != "fingerprint" and _norm(a, k) != _norm(b, k)]
    if fa is not None and fb is not None and fa != fb:
        answer.append("fingerprint")
    answer.sort(key=ANSWER.index)
    return {"answer": answer,
            "presentation": [k for k in PRESENTATION if _norm(a, k) != _norm(b, k)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, help="h11")
    ap.add_argument("ids", nargs="*", help="glsm_id prefixes (default: every class both folders have)")
    ap.add_argument("--out", nargs=2, required=True, metavar=("A", "B"), help="the two outputs folders")
    ap.add_argument("--show", action="store_true", help="one line per class, not only the differences")
    a = ap.parse_args()
    A, B = (_recs(a.n, o) for o in a.out)
    na, nb = folder_labels(a.out)
    ids = sorted(set(A) & set(B))
    if a.ids:
        ids = [g for g in ids if any(g.startswith(p) for p in a.ids)]
    if not ids:
        sys.exit(f"no class of h11 = {a.n} has a record in both {na} and {nb}")
    same, pres, diff = [], [], []
    for g in ids:
        d = compare(A[g], B[g])
        (diff if d["answer"] else pres if d["presentation"] else same).append((g, d))
        if a.show or d["answer"]:
            ra, rb = A[g], B[g]
            print(f"{g}: {'DIFFERENT ANSWER ' + str(d['answer']) if d['answer'] else 'same answer' + (', presentation differs ' + str(d['presentation']) if d['presentation'] else '')}")
            for name, r in ((na, ra), (nb, rb)):
                print(f"    [{name}] {r.get('status')} ({r.get('route')}{', short' if r.get('filled') is False else ''}) "
                      f"dims {r.get('dims')} c3 {r.get('c3')} orders {sorted(r.get('orders') or [])} "
                      f"z-deg {sorted(r.get('z_degrees') or [])} terms {sum(r.get('n_terms') or [])} "
                      f"on '{r.get('closing_rung')}' {r.get('seconds')} s"
                      + (f"  certified {r.get('n_certified')}/{(r.get('n_certified') or 0) + (r.get('n_uncertified') or 0)}"
                         if r.get("n_certified") is not None else ""))
    ta = sum(float(A[g].get("seconds") or 0) for g in ids)
    tb = sum(float(B[g].get("seconds") or 0) for g in ids)
    setup = {}
    for name, X in ((na, A), (nb, B)):
        timed = [X[g] for g in ids if X[g].get("setup_seconds") is not None]
        if timed:
            setup[name] = (len(timed), sum(float(r["setup_seconds"]) for r in timed),
                           sum(float(r.get("ladder_seconds") or 0) for r in timed))
    print(f"\n{len(ids)} classes of h11 = {a.n} in both {na} and {nb}: {len(same)} same answer and presentation, "
          f"{len(pres)} same answer with another presentation, {len(diff)} DIFFERENT ANSWER")
    if pres:
        keys = Counter(k for _, d in pres for k in d["presentation"])
        print("  presentation differences by field: " + ", ".join(f"{k} {v}" for k, v in keys.items()))
    if diff:
        print("  different answers (look at these): " + ", ".join(g for g, _ in diff))
    print(f"  time: {na} {ta:.0f} s ({ta / 3600:.2f} h), {nb} {tb:.0f} s ({tb / 3600:.2f} h)"
          + (f"; {nb} is {ta / tb:.2f}x faster" if tb and ta > tb else f"; {na} is {tb / ta:.2f}x faster" if ta and tb > ta else ""))
    for name, (k, su, la) in setup.items():
        print(f"  {name}: {k} of the classes carry setup timing (r3.7 on): setup {su:.0f} s, ladder {la:.0f} s")
    split = by_chart(A, B, ids)
    if any(rel != "same chart" for rel, *_ in split):
        print(f"  proven in both, by chart (A = {na}, B = {nb}; the same-chart classes run the same "
              "computation twice, so their B/A is the load between the runs; 'ladder' leaves out "
              "the chart search):")
        for rel, k, sa, sb, la, lb in split:
            print(f"    {rel}: {k} class{'' if k == 1 else 'es'}, A {sa:.0f} s, B {sb:.0f} s"
                  + (f" (B/A {sb / sa:.2f})" if sa else "")
                  + f"; ladder A {la:.0f} s, B {lb:.0f} s" + (f" (B/A {lb / la:.2f})" if la else ""))
    st = Counter((A[g].get("status"), B[g].get("status")) for g in ids)
    print("  status pairs (A, B): " + ", ".join(f"{p[0]}->{p[1]} {c}" for p, c in st.most_common()))


if __name__ == "__main__":
    main()
