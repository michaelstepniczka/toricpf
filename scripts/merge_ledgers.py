"""merge_ledgers.py -- bring the best records of other ledgers (tail runs, retries) into a main one.

    python merge_ledgers.py SOURCE [SOURCE ...] --into TARGET [--dry-run]

TARGET: a ledger (records.jsonl) or its folder (h11_N).  A class's current record is the latest
over every records*.jsonl of that folder -- the shards included -- as generate_pf.py,
pf_outputs.py and scan_report.py read them.  SOURCE: ledger files, or folders: an out-dir of
per-class ledgers (out_<id>.jsonl, the records its solves wrote, as the tools for the open
classes write them; r3.11.76) or a generate_pf.py h11 folder (its records*.jsonl).

For each class in the sources, the best of its source records is appended to TARGET (to
records.jsonl, in the folder) when it beats the class's current record, or the class has none.
"Best" is, in order: proven with the filtered basis, proven (short), more operators found (S_2,
then S_3), with operators, later.  The appended record keeps everything it had and gets
`merged` (the source file's name, when, its own finished_ts) and finished_ts = now, so that it
is the current record for every reader.  Nothing else is written; --dry-run only reports.  The append
takes the ledger's lock, so it stops if a run is writing that file (a scan writing shards does
not hold records.jsonl).

r3.11.38: it replaces the copy one-liners of the tail runs (`python -c "... L(...) ..."`), whose
"last line wins" depended on the order of the files.

r3.11.76 -- what is not merged, each with its reason:
- a "proven" record that cannot be trusted (_common.proof_problems: made proven from a
  checkpoint after an error, a rank bound below 2h+2, an order above the target of Theorem 'cz', or
  uncertified operators);
- a record of another h11 than the target's (from the target's records, else its
  glsm_classes.json, else its folder's name h11_N), and a class the target has no record of
  unless its glsm_classes.json lists it, or --new (a wrong --into had once put h11 = 7 records
  into h11 = 6).
An out-dir of per-class ledgers is read from its out_<id>.jsonl, not from records_merged.jsonl,
which an interrupted run never writes (or leaves from an earlier run), and not from its records_*.jsonl,
which are the copies of its input (such a merge had appended nothing).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import _common
from _common import Ledger, last_records, now, proof_problems, read_jsonl


def rank(r: dict) -> tuple:
    """The order records are compared by (larger is better)."""
    proven = r.get("status") == "proven"
    dims = r.get("dims") or {}
    found = tuple(int((dims.get(k) or [0])[0]) for k in sorted(dims, key=int))
    return (proven and r.get("filled") is not False, proven, found, bool(r.get("basis_terms")))


def _what(r: dict | None) -> str:
    if r is None:
        return "no record"
    dims = r.get("dims") or {}
    d = " ".join(f"S_{k} {v[0]}/{v[1]}" for k, v in sorted(dims.items(), key=lambda kv: int(kv[0])))
    short = " (short)" if r.get("status") == "proven" and r.get("filled") is False else ""
    return f"{r.get('status')}{short}" + (f" {d}" if d else "")


def source_files(paths) -> list:
    """The ledgers to read: a file as given; a folder's out_<id>.jsonl if it has any (an out-dir
    of per-class ledgers), else its records_merged.jsonl, else its records*.jsonl (an h11 folder)."""
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            outs = sorted(p.glob("out_*.jsonl"))
            merged = p / "records_merged.jsonl"
            out += outs or ([merged] if merged.exists() else sorted(p.glob("records*.jsonl")))
        else:
            out.append(p)
    return out


def target_classes(ledger: Path, current: dict):
    """(h11, ids): the target's h11 -- from its records, else its glsm_classes.json, else its
    folder's name h11_N; None if none says -- and the classes its glsm_classes.json lists, as
    {glsm_id: the class's GLSM charge matrix or None} (None without one)."""
    h, ids = None, None
    cls = ledger.parent / "glsm_classes.json"
    if cls.exists():
        C = json.loads(cls.read_text(encoding="utf-8"))
        ids = {e["glsm_id"]: e.get("glsm") for e in C.get("classes", ())}
        h = C.get("h11")
    hs = {r.get("h11") for r in current.values() if r.get("h11") is not None}
    if len(hs) == 1:
        h = next(iter(hs))
    if h is None:
        m = re.fullmatch(r"h11_(\d+)", ledger.parent.name)
        h = int(m.group(1)) if m else None
    return h, ids


def refusal(r: dict, current: dict, h_target, ids, new: bool = False):
    """Why a source record may not be merged into the target (None: it may): a proof that
    cannot be trusted (_common.proof_problems), no h11 or another h11 than the target's, a
    class the target does not have (unless new), or another class's charge matrix under this
    class's glsm_id (the record's `glsm` against the target's record of the class, else its
    glsm_classes.json)."""
    p = proof_problems(r)
    if p:
        return "; ".join(p)
    h = r.get("h11")
    if h is None:
        return "the record has no h11"
    if isinstance(h, bool) or not isinstance(h, int):
        return f"h11 = {h!r} is not an integer"
    if h_target is not None and h != h_target:
        return f"h11 = {h}, the target's is {h_target}"
    g = r["glsm_id"]
    if g not in current and not new:
        if ids is None:
            return "a class the target has no record of (--new adds it)"
        if g not in ids:
            return "not a class of the target's glsm_classes.json"
    known = (current.get(g) or {}).get("glsm") or (ids.get(g) if isinstance(ids, dict) else None)
    if r.get("glsm") and known and _matrix(r["glsm"]) != _matrix(known):
        return f"its GLSM charge matrix is not the target's class {g}"
    return None


def _matrix(m) -> list:
    return [[int(x) for x in row] for row in m]


def best_records(files, why_not=None) -> dict:
    """{glsm_id: (record, file)}: the best record of each class over the files, among those
    why_not(record) is None for (all without why_not).  With why_not, also
    {glsm_id: (record, file, reason)}: the best refused record of each class without one."""
    best, refused = {}, {}
    for f in files:
        for r in read_jsonl(f):
            g = r.get("glsm_id")
            if not g:
                continue
            key = (rank(r), float(r.get("finished_ts") or 0))
            why = why_not(r) if why_not else None
            into = best if why is None else refused
            if g not in into or key > into[g][2]:
                into[g] = (r, f, key) + ((why,) if why is not None else ())
    out = {g: (r, f) for g, (r, f, _) in best.items()}
    if why_not is None:
        return out
    return out, {g: (v[0], v[1], v[3]) for g, v in refused.items() if g not in best}


def merge(sources, into, dry_run=False, verbose=True, new=False) -> dict:
    target = Path(into)
    ledger = target / "records.jsonl" if target.is_dir() else target
    current = last_records(sorted(ledger.parent.glob("records*.jsonl")))
    files = source_files(sources)
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"no such ledger: {', '.join(missing)}")
    h_target, ids = target_classes(ledger, current)
    best, refused = best_records(files, lambda r: refusal(r, current, h_target, ids, new))
    better = {g: (r, f) for g, (r, f) in best.items()
              if g not in current or rank(r) > rank(current[g])}
    tally = {"classes in the sources": len(best) + len(refused), "appended": len(better),
             "not better": len(best) - len(better), "refused": len(refused)}
    if verbose:
        for g, (r, f) in sorted(better.items()):
            print(f"{g}: {_what(current.get(g))} -> {_what(r)}   [{f}]")
        for g, (r, f, why) in sorted(refused.items()):
            print(f"{g}: REFUSED {_what(r)}: {why}   [{f}]")
    if better and not dry_run:
        with Ledger(ledger) as led:
            for g, (r, f) in sorted(better.items()):
                # 1.0.0rc3: the source file's name, not its path (records name no paths)
                led.append(r | {"merged": {"from": Path(f).name, "at": now(),
                                           "finished_ts": r.get("finished_ts")},
                                "finished_ts": time.time()})
    if verbose:
        print(f"{tally['classes in the sources']} classes in {len(files)} source file"
              f"{'s' if len(files) != 1 else ''}: {tally['appended']} "
              f"{'would be ' if dry_run else ''}appended to {ledger}, "
              f"{tally['not better']} not better than the current record"
              + (f", {tally['refused']} refused" if refused else ""))
    return tally


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="+", help="ledgers, out-dirs of per-class ledgers, or h11 folders")
    ap.add_argument("--into", required=True, help="the main ledger, or its h11 folder")
    ap.add_argument("--dry-run", action="store_true", help="report, append nothing")
    ap.add_argument("--new", action="store_true", help="also add classes the target has no "
                    "record of and no glsm_classes.json to list (r3.11.76)")
    a = ap.parse_args()
    merge(a.sources, a.into, dry_run=a.dry_run, new=a.new)


if __name__ == "__main__":
    _common.stop_on_signals()
    sys.exit(main())
