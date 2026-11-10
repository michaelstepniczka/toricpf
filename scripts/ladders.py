"""ladders.py -- the ladder of a class, rung by rung, from one or more ledgers side by side.

    python ladders.py 4 0e271762e807 08a503fbf590              # ../outputs only
    python ladders.py 4 0e271762e807 --out ../outputs ../outputs_cost   # fixed against cost
    python ladders.py 4 --slowest 8 --out ../outputs               # the classes with the most
                                                                   # time before the closing rung

For each class and ledger: status, route, seconds, and per rung the monomials, the orders
searched, the dims after it (records since revision 3.5) and the seconds; then the
multimodular totals of the solve (elimination, rows, reconstruction, certificates) -- the
numbers that say whether a slow class is slow in the null spaces or in the certificates.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUTPUTS, h11_dir, last_records  # noqa: E402


def _recs(n, out_dir):
    return last_records(sorted(h11_dir(n, out_dir).glob("records*.jsonl")))


def _dims(d):
    return " ".join(f"S{k} {v[0]}/{v[1]}" for k, v in sorted((d or {}).items(), key=lambda kv: int(kv[0])))


def show(r, label):
    lad = r.get("ladder") or []
    before = sum(float(e.get("seconds") or 0) for e in lad[:-1])
    last = float(lad[-1].get("seconds") or 0) if lad else 0.0
    print(f"  [{label}] {r.get('status')} ({r.get('route')}{', short' if r.get('filled') is False else ''})  "
          f"{r.get('seconds')} s: ladder {before + last:.0f} s = {before:.0f} before the closing rung "
          f"+ {last:.0f} on it; orders {r.get('orders')}; z-degrees {r.get('z_degrees')}; "
          f"ladder_order {r.get('ladder_order') or (r.get('options') or {}).get('ladder') or 'fixed'}; "
          f"escalation {r.get('last_resort') or '-'}")
    for e in lad:
        print(f"      {e['rung']:<26} {e['monomials']:4d} mon  orders {e.get('searched_orders')!s:<8} "
              f"{_dims(e.get('dims')):<22} {float(e.get('seconds') or 0):8.1f} s")
    m = r.get("mm") or {}
    if m:
        print(f"      multimodular: {m.get('null spaces')} null spaces; eliminate {m.get('t eliminate', 0):.0f} s, "
              f"rows {m.get('t rows', 0):.0f} s, reconstruct {m.get('t reconstruct', 0):.0f} s, "
              f"regions {m.get('t regions', 0):.0f} s, certificates {m.get('certify seconds', 0):.0f} s "
              f"({m.get('certificates')} operators)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, help="h11")
    ap.add_argument("ids", nargs="*", help="glsm_id prefixes")
    ap.add_argument("--out", nargs="+", default=[str(OUTPUTS)], help="one or more outputs folders")
    ap.add_argument("--slowest", type=int, default=0, help="also the K classes with the most time "
                    "before the closing rung (first folder)")
    a = ap.parse_args()
    ledgers = {Path(o).name: _recs(a.n, o) for o in a.out}
    first = next(iter(ledgers.values()))
    ids = []
    for p in a.ids:
        hits = sorted({g for L in ledgers.values() for g in L if g.startswith(p)})
        if not hits:
            print(f"{p}: no record in {', '.join(ledgers)}")
        ids += hits
    if a.slowest:
        def pre(r):
            lad = r.get("ladder") or []
            return sum(float(e.get("seconds") or 0) for e in lad[:-1])
        ids += [g for g, r in sorted(first.items(), key=lambda kv: -pre(kv[1]))[:a.slowest] if g not in ids]
    for g in ids:
        print(f"\n{g}")
        for name, L in ledgers.items():
            if g in L:
                show(L[g], name)
            else:
                print(f"  [{name}] no record")


if __name__ == "__main__":
    main()
