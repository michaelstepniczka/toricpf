"""scan_report.py -- the diagnostics of a scan, in one file.

    python scan_report.py 1 4            # h11 = 1..4 -> ../outputs/scan_report.md (and printed)
    python scan_report.py 4              # h11 = 4 only
    python scan_report.py 1 4 --out DIR  # another outputs folder; --quiet: write, do not print

Reads the most recent record of every class (../outputs/h11_{n}/records*.jsonl, the ledgers
generate_pf.py writes) and reports, per h11 and in total, what one wants to know after a run:

  * counts by status (proven / not proven / timeout / error / crashed), and among the proven
    ones how many have the filtered basis (C(h,2) order-2 and c_3 order-3 operators) and how
    many are `short` (proven by the rank route with a low order not exhibited);
  * which rung closed each class -- the test of the conjecture that degree two in the Graver
    monomials suffices: by family (Mori, Markov, Graver, markov^2, graver^2, box, last resort)
    and by exact rung; and where the rank route closed earlier than the filtration;
  * c_3 by value, and c_3 against c_3(kappa) from CYTools' intersection numbers: equal /
    smaller (allowed by the theorem, and it occurs: such classes are listed) / LARGER (a bug or
    a wrong chart);
  * GKZ seeds the proof could not drop (`seeds_needed`; expected none) and classes whose
    ladder hit the size cap (`capped`: rerun with --retry unproven --max-unknowns N);
  * the ladder: per rung family, how many rungs ran, their time, how many changed the
    dimensions (records since revision 3.5 carry the dims after each rung), how many
    closed a class -- and how much time went into rungs that changed nothing: the
    numbers behind the choice of --ladder cost / --box-max for the next scan -- and where the
    time goes: on the rungs before the closing one (the ceiling for incremental elimination,
    which would make the ladder cost one null space), on the closing rung, outside the ladder;
    the multimodular totals (elimination against rows) when the records carry them;
  * running times: total, median, 90th percentile, the slowest classes;
  * by code version (records from r3.7 on carry the commit and a hash of the source files),
    when more than one wrote the latest records: classes, timeouts, proven median and 90th
    percentile, setup time -- the before/after comparison of a revision within one ledger
    (the scan order is the glsm_id, a hash, so each version's classes are a random sample);
  * the lists to act on: not proven, short, timeout / error / crashed, with the class id,
    its representative polytope (index in data/polys{n}), dims, rung and seconds -- for a
    timeout run with generate_pf.py --progress-logs (r3.10e), also the last rung it finished
    and the dims after it.  Long lists show their first --max-rows rows (default 25; 0 = all).

The report is Markdown; the glsms/polytopes/operators tables (pf_outputs.py) hold the rest.
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUTPUTS, code_version, h11_dir, last_records, proof_problems  # noqa: E402

_LATTICE = re.compile(r"^\+ (\w+)\^(\d+) deg<=(\d+)$")


def rung_family(name) -> str:
    """The coarse family of a rung name, for the distribution."""
    if not name:
        return "(none)"
    if name.startswith("Mori"):
        return "Mori"
    if name == "+ Markov":
        return "Markov"
    if name.startswith("+ Graver (transported)"):
        return "Graver (dense chart)"
    if name.startswith("+ Graver,") or name.startswith("+ Graver deg<=") \
            or name.startswith("+ Graver ac<="):
        return "Graver (part)"
    if name == "+ Graver":
        return "Graver"
    m = _LATTICE.match(name)
    if m:
        return f"{m.group(1)}^{m.group(2)}"
    if name.startswith("+ box") or name.startswith("box"):
        return "box"
    if name.startswith("fill"):
        return "fill box"
    if name.startswith("order 3 on the last rung"):
        return "last resort (order 3)"
    if name.startswith("rung "):
        return "custom rung"
    return name


_FAMILY_ORDER = ["Mori", "Markov", "Graver (part)", "Graver", "Graver (dense chart)", "markov^2",
                 "graver^2", "markov^3", "graver^3", "box", "fill box", "last resort (order 3)",
                 "custom rung", "(none)"]


def _fam_key(f):
    return (_FAMILY_ORDER.index(f) if f in _FAMILY_ORDER else len(_FAMILY_ORDER), f)


def _pct(part, whole) -> str:
    return f"{part} ({100.0 * part / whole:.0f}%)" if whole else "0"


def _rep(r) -> str:
    rep = r.get("representative")
    n = len(r.get("polytopes") or ())
    return f"polytope {rep}" + (f" (+{n - 1} more)" if n > 1 else "") if rep is not None else "?"


def _dims(r) -> str:
    d = r.get("dims") or {}
    return " ".join(f"S_{k} {v[0]}/{v[1]}" for k, v in sorted(d.items(), key=lambda kv: int(kv[0]))) or "-"


def _table(headers, rows) -> list:
    if not rows:
        return ["(none)", ""]
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |")
    out.append("")
    return out


def _capped(headers, rows, max_rows) -> list:
    """_table with at most max_rows rows (0 or None: all), and a line saying what was cut."""
    rows = list(rows)
    if not max_rows or len(rows) <= max_rows:
        return _table(headers, rows)
    out = _table(headers, rows[:max_rows])
    out[-1:] = [f"... and {len(rows) - max_rows} more (`--max-rows 0` lists them all)", ""]
    return out


def versions_section(R) -> list:
    """Markdown lines: one row per code version among the records (see code_version), when
    there is more than one: classes, status counts, proven median / 90th percentile, setup."""
    by = {}
    for r in R:
        by.setdefault(code_version(r), []).append(r)
    if len(by) < 2:
        return []
    rows = []
    for v, rs in sorted(by.items(), key=lambda kv: min(float(r.get("finished_ts") or 0) for r in kv[1])):
        st = Counter(r.get("status") or "?" for r in rs)
        pr = [float(r.get("seconds") or 0) for r in rs if r.get("status") == "proven"]
        su = [float(r["setup_seconds"]) for r in rs if r.get("setup_seconds") is not None]
        fin = sorted(r.get("finished") or "" for r in rs if r.get("finished"))
        rows.append((v, len(rs), st.get("proven", 0), _pct(st.get("timeout", 0), len(rs)),
                     sum(c for k, c in st.items() if k not in ("proven", "timeout")),
                     f"{statistics.median(pr):.1f}" if pr else "-",
                     f"{_quantile(pr, 0.9):.0f}" if pr else "-",
                     f"{statistics.median(su):.1f} / {max(su):.0f}" if su else "-",
                     f"{fin[0][:16]} .. {fin[-1][:16]}" if fin else "-"))
    return (["### By code version (the latest record of each class)", ""]
            + _table(["version", "classes", "proven", "timeouts", "other", "proven median (s)",
                      "proven 90th pct (s)", "setup median / max (s)", "finished"], rows))


def _quantile(xs, q) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def report_h11(n: int, recs: dict, *, slowest: int = 10, max_rows: int = 25) -> list:
    """Markdown lines for one h11, from {glsm_id: record}."""
    R = list(recs.values())
    L = [f"## h11 = {n}: {len(R)} classes with a record", ""]
    if not R:
        L += ["no records", ""]
        return L
    status = Counter(r.get("status") or "?" for r in R)
    proven = [r for r in R if r.get("status") == "proven"]
    short = [r for r in proven if r.get("filled") is False]
    filled = [r for r in proven if r.get("filled") is not False]
    L += ["### Status", ""]
    L += _table(["status", "classes"],
                [(s, _pct(c, len(R))) for s, c in sorted(status.items(), key=lambda kv: -kv[1])])
    L += [f"proven with the filtered basis: {_pct(len(filled), len(proven))} of the proven; "
          f"short (rank route, a low order not exhibited): {len(short)}", ""]
    routes = Counter(r.get("route") or "-" for r in proven)
    L += ["routes of the proven: " + ", ".join(f"{k} {v}" for k, v in routes.items()), ""]
    L += versions_section(R)

    # ---- rungs
    L += ["### Closing rung (where the ladder ended for the proven classes)", ""]
    fam = Counter(rung_family(r.get("closing_rung")) for r in proven)
    L += _table(["family", "classes"], [(f, _pct(c, len(proven))) for f, c in sorted(fam.items(), key=lambda kv: _fam_key(kv[0]))])
    exact = Counter(r.get("closing_rung") or "(none)" for r in proven)
    L += ["by exact rung:", ""]
    L += _table(["rung", "classes"], [(k, v) for k, v in sorted(exact.items(), key=lambda kv: (_fam_key(rung_family(kv[0])), kv[0]))])
    earlier = [r for r in proven if r.get("proven_rung") and r.get("proven_rung") != r.get("closing_rung")]
    if earlier:
        pr = Counter(rung_family(r.get("proven_rung")) for r in earlier)
        L += [f"rank route closed earlier than the filtration in {len(earlier)} classes, on: "
              + ", ".join(f"{k} {v}" for k, v in sorted(pr.items(), key=lambda kv: _fam_key(kv[0]))), ""]
    boxes = [r for r in proven if rung_family(r.get("closing_rung")) in ("box", "fill box")]
    if boxes:
        L += [f"**{len(boxes)} classes needed a box rung** (the lattice conjecture fails there): "
              + ", ".join(r["glsm_id"] for r in boxes[:20]) + (" ..." if len(boxes) > 20 else ""), ""]

    # ---- c3
    L += ["### c_3", ""]
    c3s = Counter(r.get("c3") for r in proven)
    L += _table(["c_3", "classes"], [(k if k is not None else "not computed", v)
                                     for k, v in sorted(c3s.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))])
    cmp_ = Counter()
    bad, less = [], []
    for r in proven:
        c, ck = r.get("c3"), r.get("c3_kappa")
        if c is None or ck is None:
            cmp_["unknown (no kappa or no c_3)"] += 1
        elif c == ck:
            cmp_["c_3 = c_3(kappa)"] += 1
        elif c < ck:
            cmp_["c_3 < c_3(kappa)"] += 1
            less.append(r)
        else:
            cmp_["c_3 > c_3(kappa): VIOLATION"] += 1
            bad.append(r)
    L += ["against c_3(kappa) (CYTools intersection numbers in the MUM chart):", ""]
    L += _table(["comparison", "classes"], list(cmp_.items()))
    if bad:
        L += ["**c_3 > c_3(kappa) -- the bound of the note is violated; a bug or a wrong chart. Classes:**", ""]
        L += _capped(["glsm_id", "representative", "c_3", "c_3(kappa)", "dims"],
                     [(r["glsm_id"], _rep(r), r.get("c3"), r.get("c3_kappa"), _dims(r)) for r in bad], max_rows)
    if less:
        pairs = Counter((r.get("c3"), r.get("c3_kappa")) for r in less)
        L += [f"c_3 < c_3(kappa) in {len(less)} classes (allowed: the Yukawa cubic is less degenerate "
              f"than kappa at z = 0); (c_3, c_3(kappa)): "
              + ", ".join(f"{k} {v}" for k, v in sorted(pairs.items())), ""]
        L += _capped(["glsm_id", "representative", "c_3", "c_3(kappa)", "dims"],
                     [(r["glsm_id"], _rep(r), r.get("c3"), r.get("c3_kappa"), _dims(r))
                      for r in sorted(less, key=lambda r: r["glsm_id"])], max_rows)

    untrusted = [(r, p) for r in R for p in [proof_problems(r)] if p]
    if untrusted:
        L += [f"**{len(untrusted)} proven records that cannot be trusted** (made proven from a "
              f"checkpoint after an error, a rank bound below 2h+2, an order above the target of "
              f"Theorem 'cz', or uncertified operators; solve() stops on these since r3.11.76, "
              f"so rerun the classes):", ""]
        L += _capped(["glsm_id", "representative", "why", "dims"],
                     [(r["glsm_id"], _rep(r), "; ".join(p), _dims(r)) for r, p in untrusted],
                     max_rows)

    mism = [r for r in R if r.get("confirm_mismatch") is not None]
    if mism:
        L += [f"**{len(mism)} classes whose rank certificate on the filled filtration did not give 2h+2 at "
              f"the random point** (the proof stands on the counts; a point where the symbol ranks drop is "
              f"O(deg/p), so rerun these -- a repeat is a bug):", ""]
        L += _capped(["glsm_id", "representative", "bound", "dims", "closing rung"],
                     [(r["glsm_id"], _rep(r), r.get("confirm_mismatch"), _dims(r), r.get("closing_rung"))
                      for r in mism], max_rows)

    # ---- seeds, cap
    seeds = [r for r in R if r.get("seeds_needed")]
    L += ["### GKZ seeds the proof could not drop", ""]
    if seeds:
        L += _table(["glsm_id", "representative", "seed orders", "dims", "closing rung"],
                    [(r["glsm_id"], _rep(r), r.get("seeds_needed"), _dims(r), r.get("closing_rung")) for r in seeds])
    else:
        L += ["none: every proven class is generated by the operators found (expected)", ""]
    capped = [r for r in R if r.get("capped")]
    L += ["### Size cap", ""]
    if capped:
        L += [f"{len(capped)} classes stopped at max_unknowns; rerun them with "
              f"`--retry unproven --max-unknowns N` (larger N, one worker):", ""]
        L += _table(["glsm_id", "representative", "status", "rung", "order", "unknowns", "cap"],
                    [(r["glsm_id"], _rep(r), r.get("status"), r["capped"].get("rung"), r["capped"].get("order"),
                      r["capped"].get("unknowns"), r["capped"].get("max_unknowns")) for r in capped])
    else:
        L += ["no class hit it", ""]

    # ---- presentations
    L += ["### Presentations (proven classes)", ""]
    nb = Counter(r.get("n_basis") for r in proven)
    L += _table(["operators in the basis", "classes"], sorted(((k, v) for k, v in nb.items() if k is not None)))
    zmax = Counter(max(r.get("z_degrees") or [0]) for r in proven)
    L += ["largest z-degree in the basis:", ""]
    L += _table(["max z-degree", "classes"], sorted(zmax.items()))

    # ---- the ladder
    L += ["### Ladder", ""]
    L += ladder_section(R)

    # ---- timing
    L += ["### Time", ""]
    secs = [float(r.get("seconds") or 0) for r in R]
    L += [f"total {sum(secs):.0f} s ({sum(secs) / 3600:.2f} h of worker time); median {statistics.median(secs):.1f} s, "
          f"90th percentile {_quantile(secs, 0.9):.1f} s, max {max(secs):.1f} s", ""]
    slow = sorted(R, key=lambda r: -float(r.get("seconds") or 0))[:slowest]
    L += [f"the {len(slow)} slowest:", ""]
    L += _table(["glsm_id", "representative", "status", "seconds", "closing rung", "dims"],
                [(r["glsm_id"], _rep(r), r.get("status"), f"{float(r.get('seconds') or 0):.0f}",
                  r.get("closing_rung"), _dims(r)) for r in slow])

    # ---- memory (r3.11.37: peak_rss_mb, the worker's peak resident memory after the class)
    mem = [r for r in R if r.get("peak_rss_mb") is not None]
    if mem:
        own = [float(r["peak_rss_mb"]) for r in mem if r.get("peak_rss") == "exact"]
        L += ["### Memory (peak resident memory of the worker process)", ""]
        L += [f"{len(mem)} records with a peak; the class's own peak (`exact`: the worker's first "
              f"class, or one that raised its peak; `--max-tasks 1` makes them all so) in {len(own)}"
              + (f": median {statistics.median(own):.0f} MB, 90th percentile "
                 f"{_quantile(own, 0.9):.0f} MB, max {max(own):.0f} MB" if own else ""), ""]
        big = sorted(mem, key=lambda r: -float(r["peak_rss_mb"]))[:slowest]
        L += [f"the {len(big)} largest:", ""]
        L += _table(["glsm_id", "representative", "status", "peak MB", "peak is", "seconds", "dims"],
                    [(r["glsm_id"], _rep(r), r.get("status"), f"{float(r['peak_rss_mb']):.0f}",
                      r.get("peak_rss") or "-", f"{float(r.get('seconds') or 0):.0f}", _dims(r))
                     for r in big])

    # ---- to act on
    unproven = [r for r in R if r.get("status") == "not proven"]
    L += ["### To act on", ""]
    L += [f"**not proven ({len(unproven)})** -- the ladder ran out or was capped (`escalation` = the "
          f"order-3 search on the last rung: skipped under `--last-resort auto`); "
          f"`--retry unproven --box-max 10`, `--lattice graver:3` or a larger `--max-unknowns`:", ""]
    L += _capped(["glsm_id", "representative", "dims", "closing rung", "escalation", "capped", "seconds"],
                 [(r["glsm_id"], _rep(r), _dims(r), r.get("closing_rung"), r.get("last_resort") or "",
                   "yes" if r.get("capped") else "", f"{float(r.get('seconds') or 0):.0f}")
                  for r in unproven], max_rows)
    L += [f"**short ({len(short)})** -- proven, a low order not exhibited (`first_K`: where the "
          f"missing generators enter S_K); `--retry short --box-max 10` (or `--only ID`):", ""]
    L += _capped(["glsm_id", "representative", "dims", "first_K", "closing rung", "seconds"],
                 [(r["glsm_id"], _rep(r), _dims(r), r.get("first_K"), r.get("closing_rung"),
                   f"{float(r.get('seconds') or 0):.0f}") for r in short], max_rows)
    failed = sorted((r for r in R if r.get("status") in ("timeout", "error", "crashed")),
                    key=lambda r: (r.get("status") != "error", r.get("status") != "crashed", r["glsm_id"]))
    by_v = Counter(code_version(r) for r in failed)
    L += [f"**timeout / error / crashed ({len(failed)})** -- `--retry` (timeouts: with a longer "
          f"`--timeout` and fewer workers)"
          + (("; by code version: " + ", ".join(f"{v} {c}" for v, c in by_v.items())) if len(by_v) > 1 else "")
          + ":", ""]
    head = ["glsm_id", "representative", "status", "seconds", "version", "error"]
    rows = [[r["glsm_id"], _rep(r), r.get("status"), f"{float(r.get('seconds') or 0):.0f}",
             code_version(r), (r.get("error") or "").splitlines()[0][:100] if r.get("error") else ""]
            for r in failed]
    prog = [r.get("progress") for r in failed]
    if any(prog):                           # --progress-logs (r3.10e): where each one stopped
        head[4:4] = ["rungs finished", "last rung finished", "dims after it"]
        for row, p in zip(rows, prog):
            p = p or {}
            row[4:4] = [str(p.get("rungs", "-")), p.get("last_rung") or "-", _dims(p)]
        known = [p for p in prog if p and p.get("dims")]
        short2 = sum(1 for p in known if any(int(k) == 2 and a < b for k, (a, b) in p["dims"].items()))
        full3 = sum(1 for p in known if any(int(k) == 3 and a >= b for k, (a, b) in p["dims"].items())
                    and any(int(k) == 2 and a < b for k, (a, b) in p["dims"].items()))
        proven = sum(1 for p in prog if p and p.get("proven_rung"))
        L += [f"with a progress log: {len(known)} of {len(failed)} finished a rung; order 2 still "
              f"short after the last one in {short2}, only order 3 or higher in "
              f"{sum(1 for p in known if any(a < b for a, b in p['dims'].values())) - short2}; "
              f"order 3 filled while order 2 is short in {full3} (proven by the rank bound since "
              f"r3.10g: rerun them with --goal proof); proven on the way, then killed: {proven}", ""]
    kept = [r for r in failed if r.get("partial")]
    if kept:                                # --partial-records (r3.11.37)
        L += [f"with --partial-records: {len(kept)} of them kept the operators found "
              f"({sum(int(r.get('n_basis') or 0) for r in kept)} in all) -- "
              f"a later run can start from them (solve(known_ops=...) in the record's chart)", ""]
    L += _capped(head, [tuple(row) for row in rows], max_rows)
    return L


def ladder_section(R) -> list:
    """Markdown lines: per rung family, rungs run, seconds, rungs that changed the dims (when
    recorded), classes closed there; the idle time; the order-3 escalation."""
    runs, secs, changed, known, closed = Counter(), Counter(), Counter(), Counter(), Counter()
    idle = 0.0
    for r in R:
        prev = None
        for e in r.get("ladder") or ():
            fam = rung_family(e.get("rung"))
            runs[fam] += 1
            secs[fam] += float(e.get("seconds") or 0)
            d = e.get("dims")
            if d:                                  # dims recorded (revision 3.5 on)
                known[fam] += 1
                if prev is not None and d == prev:
                    idle += float(e.get("seconds") or 0)
                else:
                    changed[fam] += 1
                prev = d
        if r.get("status") == "proven":
            closed[rung_family(r.get("closing_rung"))] += 1
    out = []
    if not runs:
        return ["no ladder recorded", ""]
    out += _table(["family", "rungs", "seconds", "changed the dims", "closed the class"],
                  [(f, runs[f], f"{secs[f]:.0f}", f"{changed[f]} of {known[f]}" if known[f] else "n/a",
                    closed[f]) for f in sorted(runs, key=_fam_key)])
    total = sum(secs.values())
    if sum(known.values()):
        out += [f"time on rungs that changed nothing: {idle:.0f} s of {total:.0f} s on the ladder "
                f"({100.0 * idle / total:.0f}%)" if total else "", ""]
    # ---- where the time goes: the ceiling for incremental elimination is the time on the
    # rungs before the closing one (their null spaces are rebuilt from scratch today); the
    # multimodular totals say whether elimination or row generation is the larger part
    fin = [r for r in R if r.get("ladder") and r.get("status") not in ("timeout", "crashed")]
    solve_t = sum(float(r.get("seconds") or 0) for r in fin)
    ladder_t = sum(float(e.get("seconds") or 0) for r in fin for e in r["ladder"])
    last_t = sum(float(r["ladder"][-1].get("seconds") or 0) for r in fin)
    cut_t = sum(float(r.get("seconds") or 0) for r in R if r.get("status") in ("timeout", "crashed"))
    if fin and solve_t:
        pre = ladder_t - last_t
        # setup_seconds (records from 2026-10-31 on): CYTools, the MUM chart, the period and
        # the GKZ seeds; the rest of "outside the ladder" is what follows it.  Older records
        # only have the sum -- at h11 = 5 that sum was mostly the MUM-chart enumeration.
        timed = [r for r in fin if r.get("setup_seconds") is not None]
        setup_t = sum(float(r["setup_seconds"]) for r in timed)
        outside = solve_t - ladder_t
        split = (f"setup (CYTools, MUM chart, GKZ seeds) {setup_t / 3600:.2f} h "
                 f"({100 * setup_t / solve_t:.0f}%), after the ladder (final basis, rank bound, "
                 f"reduction, escalation, Macaulay) {(outside - setup_t) / 3600:.2f} h "
                 f"({100 * (outside - setup_t) / solve_t:.0f}%)"
                 if len(timed) == len(fin) else
                 f"outside the ladder (setup -- CYTools, MUM chart, GKZ seeds -- and what follows "
                 f"the ladder; not separated in these records) {outside / 3600:.2f} h "
                 f"({100 * outside / solve_t:.0f}%)")
        out += [f"where the time goes ({len(fin)} finished classes, {solve_t / 3600:.2f} h): the rungs "
                f"before the closing one {pre / 3600:.2f} h ({100 * pre / solve_t:.0f}% -- the most that "
                f"incremental elimination could save), the closing rung {last_t / 3600:.2f} h "
                f"({100 * last_t / solve_t:.0f}%), {split}"
                + (f"; timeouts/crashes {cut_t / 3600:.2f} h on top, ladder unknown" if cut_t else ""), ""]
        if timed and len(timed) < len(fin):            # a ledger written by two revisions
            ts = sum(float(r.get("seconds") or 0) for r in timed)
            tl = sum(float(e.get("seconds") or 0) for r in timed for e in r["ladder"])
            if ts:
                out += [f"of these, the {len(timed)} records with setup timing (r3.7 on; {ts / 3600:.2f} h): "
                        f"setup {setup_t / 3600:.2f} h ({100 * setup_t / ts:.0f}%), the ladder "
                        f"{tl / 3600:.2f} h ({100 * tl / ts:.0f}%), after the ladder "
                        f"{(ts - tl - setup_t) / 3600:.2f} h ({100 * (ts - tl - setup_t) / ts:.0f}%)", ""]
        slow_setup = sorted(timed, key=lambda r: -float(r["setup_seconds"]))[:5]
        if slow_setup and float(slow_setup[0]["setup_seconds"]) >= 60:
            out += ["the slowest setups: " + ", ".join(
                f"{r['glsm_id']} {float(r['setup_seconds']):.0f} s" for r in slow_setup), ""]
        mm = Counter()
        n_mm = 0
        for r in fin:
            m = r.get("mm") or {}
            if m:
                n_mm += 1
                for k in ("t eliminate", "t rows", "t reconstruct", "certify seconds", "null spaces"):
                    mm[k] += float(m.get(k) or 0)
        if n_mm:
            out += [f"multimodular totals over {n_mm} classes: {mm['null spaces']:.0f} null spaces; elimination "
                    f"{mm['t eliminate'] / 3600:.2f} h, rows {mm['t rows'] / 3600:.2f} h, reconstruction "
                    f"{mm['t reconstruct'] / 3600:.2f} h, certificates {mm['certify seconds'] / 3600:.2f} h", ""]
        # the classes where the pre-closing rungs cost most: the ones a cheaper ladder would help
        worst = sorted(fin, key=lambda r: -(sum(float(e.get("seconds") or 0) for e in r["ladder"])
                                           - float(r["ladder"][-1].get("seconds") or 0)))[:8]
        rows = []
        for r in worst:
            lt = sum(float(e.get("seconds") or 0) for e in r["ladder"])
            la = float(r["ladder"][-1].get("seconds") or 0)
            if lt - la < 1:
                break
            rows.append((r["glsm_id"], r.get("status"), len(r["ladder"]), f"{lt - la:.0f}", f"{la:.0f}",
                         f"{float(r.get('seconds') or 0):.0f}", r.get("closing_rung")))
        if rows:
            out += ["the classes with the most time on rungs before the closing one:", ""]
            out += _table(["glsm_id", "status", "rungs", "before closing (s)", "closing rung (s)", "solve (s)",
                           "closing rung"], rows)
    lr = Counter(r.get("last_resort") or "-" for r in R)
    if lr.get("run") or lr.get("skipped"):
        out += ["order-3 escalation on the last rung: " + ", ".join(f"{k} {v}" for k, v in lr.items()
                                                                     if k != "-"), ""]
    orders = Counter(r.get("ladder_order") or ((r.get("options") or {}).get("ladder") or "fixed")
                     for r in R)
    out += ["ladder order: " + ", ".join(f"{k} {v}" for k, v in orders.items()), ""]
    # lazy certification (r3.6): the operators the searches found but did not certify,
    # being C(z)-combinations of certified ones at the random point
    cert = [r for r in R if r.get("n_certified") is not None]
    if cert:
        nc = sum(int(r.get("n_certified") or 0) for r in cert)
        nu = sum(int(r.get("n_uncertified") or 0) for r in cert)
        modes = Counter(r.get("certify") or "?" for r in cert)
        out += [f"certification over {len(cert)} classes ({', '.join(f'{k} {v}' for k, v in modes.items())}): "
                f"{nc} operators certified, {nu} found but not certified"
                + (f" ({100 * nu / (nc + nu):.0f}% of what the searches found)" if nc + nu else ""), ""]
    return out


def report(ns, out_dir=OUTPUTS, *, slowest: int = 10, max_rows: int = 25) -> str:
    all_recs = {}
    L = [f"# toricpf scan report -- h11 = {ns[0]}..{ns[-1]}" if len(ns) > 1 else f"# toricpf scan report -- h11 = {ns[0]}",
         "", f"written {time.strftime('%Y-%m-%d %H:%M:%S')} from {Path(out_dir).resolve()}", ""]
    per = {}
    for n in ns:
        d = h11_dir(n, out_dir)
        recs = last_records(sorted(d.glob("records*.jsonl")))
        per[n] = recs
        all_recs.update({f"{n}:{k}": r for k, r in recs.items()})
    if len(ns) > 1:
        R = list(all_recs.values())
        L += [f"## All: {len(R)} classes", ""]
        status = Counter(r.get("status") or "?" for r in R)
        L += _table(["status", "classes"], [(s, _pct(c, len(R))) for s, c in sorted(status.items(), key=lambda kv: -kv[1])])
        proven = [r for r in R if r.get("status") == "proven"]
        fam = Counter(rung_family(r.get("closing_rung")) for r in proven)
        L += ["closing rung of the proven classes, by family:", ""]
        L += _table(["family", "classes"], [(f, _pct(c, len(proven))) for f, c in sorted(fam.items(), key=lambda kv: _fam_key(kv[0]))])
        flags = {"short": sum(1 for r in proven if r.get("filled") is False),
                 "seeds needed": sum(1 for r in R if r.get("seeds_needed")),
                 "capped": sum(1 for r in R if r.get("capped")),
                 "rank certificate mismatch": sum(1 for r in R if r.get("confirm_mismatch") is not None),
                 "proof not trusted": sum(1 for r in R if proof_problems(r)),
                 "c_3 > c_3(kappa)": sum(1 for r in proven if r.get("c3") is not None and r.get("c3_kappa") is not None
                                         and r["c3"] > r["c3_kappa"]),
                 "c_3 < c_3(kappa)": sum(1 for r in proven if r.get("c3") is not None and r.get("c3_kappa") is not None
                                         and r["c3"] < r["c3_kappa"])}
        L += ["flags: " + ", ".join(f"{k} {v}" for k, v in flags.items()), ""]
        secs = [float(r.get("seconds") or 0) for r in R]
        L += [f"worker time {sum(secs) / 3600:.2f} h; median class {statistics.median(secs):.1f} s" if secs else "", ""]
    for n in ns:
        L += report_h11(n, per[n], slowest=slowest, max_rows=max_rows)
    return "\n".join(L).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("n", type=int, help="smallest h11")
    ap.add_argument("m", type=int, nargs="?", help="largest h11 (default: n)")
    ap.add_argument("--out", default=str(OUTPUTS), help="the outputs folder")
    ap.add_argument("--file", default=None, help="where to write (default OUT/scan_report.md)")
    ap.add_argument("--slowest", type=int, default=10)
    ap.add_argument("--max-rows", type=int, default=25,
                    help="rows shown of each long list (c_3 < c_3(kappa), timeouts, ...); 0 = all")
    ap.add_argument("--quiet", action="store_true", help="write the file, print nothing")
    a = ap.parse_args()
    m = a.m if a.m is not None else a.n
    if m < a.n:
        ap.error("need n <= m")
    text = report(list(range(a.n, m + 1)), a.out, slowest=a.slowest, max_rows=a.max_rows)
    path = Path(a.file) if a.file else Path(a.out) / "scan_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if not a.quiet:
        print(text)
    print(f"-> {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
