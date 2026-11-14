"""audit_proofs.py -- every proven record under a folder, checked for the faults that could have
made a proof of a false operator, or that leave a record without its proof (r3.11.76).

    python audit_proofs.py ../outputs                     (every *.jsonl below it)
    python audit_proofs.py ../outputs/h11_5

A record that says "proven" is flagged (_common.proof_problems, with the soft check) when it
- became proven from its checkpoint after an error (generate_pf.py did this before r3.11.76);
- has a rank bound below 2h+2, an order above the target of Theorem 'cz', or a target that is
  not the theorem's (a false operator, or the theorem's hypotheses failing: solve() stops on
  these since r3.11.76);
- lists uncertified operators, or a rank certificate other than 2h+2 on its filled filtration
  (the last usually a bad point: rerun);
- carries no proof (1.0.0rc1): proven not true, no operators or no charges, charges or
  operators of another h11, a route other than "filtration" or "rank", a filtration that is not
  filled, a rank route without the bound 2h+2.
Every proven line of every *.jsonl is checked -- the ledgers, their shards, the out-dirs of
the development package's run_tail.py and their copies of the inputs alike -- not only the
current record of each class, so a flag can fall on a record a later one superseded.  A coset missing from a Normaliz coset list
leaves no trace in a record; scripts/verify_records.py is for that.

Not flagged but listed: the records proven from a checkpoint after a timeout or a crash.  Their
proof is sound (every operator certified, the filtration filled or the bound 2h+2 when the
checkpoint was written), but the checks solve() runs after its ladder -- the rank certificate on
the filled filtration, the final dimensions, the fingerprint -- did not run; verify_records.py
--only with their ids re-proves them.  First used on 10 Nov, on the development scans' 1053
ledger files: 27946 records, 25538 proven, none flagged.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import proof_problems  # noqa: E402


def audit(root, verbose=True) -> dict:
    root = Path(root)
    files = sorted(root.rglob("*.jsonl")) if root.is_dir() else [root]
    n_rec = n_proven = 0
    flagged, promoted = [], []
    for f in files:
        with open(f, errors="replace") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(r, dict) or "glsm_id" not in r:
                    continue
                n_rec += 1
                if r.get("status") != "proven":
                    continue
                n_proven += 1
                p = proof_problems(r, soft=True)
                if p:
                    flagged.append((str(f), r["glsm_id"], r.get("h11"), p))
                elif (r.get("partial") or {}).get("killed") in ("timeout", "crashed"):
                    promoted.append((str(f), r["glsm_id"], r.get("h11"), r["partial"]["killed"]))
    if verbose:
        print(f"{len(files)} files, {n_rec} records, {n_proven} proven records checked")
        for f, g, h, p in flagged:
            print(f"FLAG {g} (h11 = {h}) in {f}: " + "; ".join(p))
        if promoted:
            print(f"{len(promoted)} proven from a checkpoint after a timeout or a crash (not "
                  "flagged; the checks after the ladder did not run -- verify_records.py --only "
                  "re-proves them):")
            for f, g, h, how in promoted:
                print(f"  {g} (h11 = {h}, after a {how}) in {f}")
        print(f"{len(flagged)} proven records flagged")
    return {"files": len(files), "records": n_rec, "proven": n_proven, "flagged": flagged,
            "promoted": promoted}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", nargs="?", default=".", help="a folder (every *.jsonl below it) or a "
                    "ledger file")
    a = ap.parse_args()
    return 1 if audit(a.root)["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
