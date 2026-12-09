"""generate_pf.py -- the Picard-Fuchs ideal of every GLSM class of one h11, in parallel.

    python generate_pf.py 4 --cores 8                # every class of h11 = 4 not recorded yet
    python generate_pf.py 4 --cores 8 --retry        # also rerun errors, timeouts and crashes
    python generate_pf.py 4 --retry unproven --box-max 6
                                                     # 'not proven' classes, wider ansatz
    python generate_pf.py 4 --retry short --fill-box 6
                                                     # proven classes whose C(z)-basis is short
                                                     # of C(h,2) order-2 (or c_3 order-3)
                                                     # generators: search wider boxes for them
    python generate_pf.py 4 --retry short --macaulay rational
                                                     # ... or compute them from S_K over C(z)
    python generate_pf.py 4 --limit 20               # a smoke test: the 20 smallest classes
    python generate_pf.py 4 --retry timeout --timeout 14400 --cores 2
                                                     # the tail: classes the first pass cut off
    python generate_pf.py 4 --retry unproven --max-unknowns 40000 --cores 1
                                                     # classes whose ladder hit the size cap
    python generate_pf.py 4 --only c57f67d59c3e,1695ab --box-max 10
                                                     # just these classes (id prefixes, or
                                                     # @file with one id per line), recorded
                                                     # or not; the newest record counts
    python generate_pf.py 5 --cores 8 --ladder cost --box-max 3
                                                     # the cost-ordered ladder with small boxes
    python generate_pf.py 4 --only @proven4.txt --no-novelty-first
                                                     # reconstruct every generator exactly
                                                     # (novelty-first is the default since
                                                     # r3.8b.3: only the certified ones are)
    python generate_pf.py 5 --only @slow.txt --graver-source 4ti2
                                                     # r3.9f, experimental: the whole Graver
                                                     # basis from 4ti2
    python generate_pf.py 5 --only @sample5.txt --confirm canonical
                                                     # a reconstruction confirmed by a
                                                     # canonical form, as before r3.10c
    python generate_pf.py 5 --only @slow.txt --no-incremental --cores 4
                                                     # every null space from nothing, as before
                                                     # r3.10f (incremental elimination, the
                                                     # default, continues the last one of its
                                                     # order; its memory: --incremental-mb)
    python generate_pf.py 5 --only @sample5.txt --no-progress-logs
                                                     # no verbose log per class (since r3.10f
                                                     # the default keeps one for every class not
                                                     # proven, so a timeout records the last
                                                     # rung it finished)

In:  ../outputs/h11_{n}/glsm_classes.json  (glsm_classes.py; built here first if missing)
Out: ../outputs/h11_{n}/records.jsonl      one JSON record per class, appended as each one
                                           finishes -- the ledger everything else is made
                                           from (pf_outputs.py: pandas tables, text view)
     ../outputs/h11_{n}/run.log            one line per class
     ../outputs/h11_{n}/workers.log        whatever the solves print (CYTools, warnings)
     ../outputs/h11_{n}/summary.json       counts by status
     ../outputs/h11_{n}/progress/ID.log    the solve's verbose output, one file per class,
                                           removed once it is proven (its record has the
                                           ladder); a timeout's record gets `progress`, the
                                           last rung it finished (r3.10e; the default since
                                           r3.10f, --no-progress-logs to go without)
     ../outputs/h11_{n}/progress/ID.ckpt.json  with --partial-records (the default): the
                                           operators found so far, after every rung that
                                           found some; a timeout, crash or error record takes
                                           them (`partial`), and a proof the rank bound gave
                                           before the fill (recorded proven, short).  A later
                                           run can start from it.  Removed once recorded.

Each class is solved once, with toricpf.solve(points=<its representative>) -- the
default ladder, C(z) only, every operator of the basis certified -- through the multimodular
path with series-free rows unless --method modular.

SAFETY UNDER PARALLEL COMPUTE
  * c worker processes (spawn), each importing the PF modules and CYTools once and solving one
    class at a time.  A worker is replaced when it dies (the class is recorded 'crashed'),
    when its class runs past --timeout ('timeout'), and after --max-tasks classes.
  * Only this process writes: one record per line, flushed and fsynced, under an exclusive
    lock on the ledger, so a second run on the same h11 stops instead of interleaving.
  * Stop it at any time (Ctrl-C, kill, a closed terminal: the workers are stopped, finished
    records kept) and rerun: classes with a record are skipped.  --retry reruns 'error',
    'timeout' and 'crashed'; --retry unproven reruns 'not proven' (the ladder ran out: give
    it a larger --box-max); --retry short reruns the proven classes whose C(z)-basis is
    short of its targets; --retry all does all of these; --rerun reruns everything; --only
    runs the named classes.  When a class has several records the most recent one counts.
  * --shard i/N takes the classes whose id is i mod N into records.shard-i-of-N.jsonl, so
    several machines can share one h11; pf_outputs.py reads every records*.jsonl.

A RECORD has the class (id, h11, glsm_id, glsm, polytopes, representative), the outcome
(status: proven / not proven / error / timeout / crashed; route, rank_bound, c3, dims), the
C(z)-basis (basis: readable strings, z to the left of theta; basis_terms: exact
[[z-exponent, theta-exponent, "coefficient"]] lists, as docs/DATA.md describes them),
the chart the operators are written in (charges, with origin column first; negative), the
Mori rays in that chart, the ladder, seconds, warnings, the versions and the options; and
(r3.11.37) peak_rss_mb, the worker's peak resident memory after the class, with peak_rss =
"exact" when that is the class's own peak (the worker's first class, or one that raised the
peak) and "upper bound" when an earlier class of the worker had set it -- --max-tasks 1 (a new
process per class) makes every class's exact, for a timing and memory run.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import multiprocessing.connection as mpc
import os
import re
import sys
import time
import traceback
import warnings
from collections import Counter, deque
from pathlib import Path

import _common
from _common import DATA, OUTPUTS, Ledger, h11_dir, last_records, now, write_json

FINAL = ("proven", "not proven")
RETRY = ("error", "timeout", "crashed")
RETRY_NAMES = {"error": ("error",), "timeout": ("timeout",), "crashed": ("crashed",),
               "unproven": ("not proven",), "short": ("short",), "failed": RETRY,
               "all": RETRY + ("not proven", "short")}
# "short": proven, but some order k <= 3 of the C(z)-basis is below its target (the rank route
# closed without exhibiting all the low-order generators): rerun with --fill-box or --macaulay
# rational to get them.  The record keeps status "proven" and filled = False.



def _jsonable(x):
    """Plain JSON types for a record field (numpy integers and floats included); None stays."""
    if x is None:
        return None
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


def retry_statuses(spec) -> set:
    """The statuses --retry SPEC reruns: a comma list of error, timeout, crashed, unproven,
    failed (the first three) or all."""
    out = set()
    for w in (spec or "").split(","):
        w = w.strip().lower()
        if w:
            if w not in RETRY_NAMES:
                raise ValueError(f"--retry: unknown {w!r}; use {', '.join(RETRY_NAMES)}")
            out.update(RETRY_NAMES[w])
    return out


# ---------------------------------------------------------------- inside a worker

def _ladder_fields(log) -> list:
    """The rungs of a solve's ladder, as records keep them."""
    return [{"rung": e["rung"], "monomials": e["monomials"],
             "searched_orders": e["searched_orders"], "seconds": round(e["seconds"], 2),
             "dims": {str(k): [int(x) for x in v] for k, v in (e.get("dims") or {}).items()},
             "basis": e.get("basis"), **({"gated": e["gated"]} if e.get("gated") else {})}
            for e in log]


def _basis_terms(ops) -> list:
    """Operators as records keep them: [[z-exponents, theta-exponents, coefficient], ...]."""
    return [[[[int(x) for x in a], [int(x) for x in b], str(int(c))]
             for a, P in g.by_z().items() for b, c in P.items()] for g in ops]


def _maxrss_mb() -> float | None:
    """This process's peak resident memory so far, in MB (ru_maxrss: bytes on macOS, KiB on
    Linux); None where the resource module is missing."""
    try:
        import resource
    except ImportError:
        return None
    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(m / 2 ** 20 if sys.platform == "darwin" else m / 2 ** 10, 1)


# --partial-records (r3.11.37; the default since r3.11.79).  A class killed at its timeout, or
# whose worker died, or whose solve raised, used to keep nothing of what it found: its record
# said how far it got (the progress log) but held no operator, so no later method could start
# from it (68b8e11e407d, h11 = 7: 15 of 21 order-2 operators lost at the timeout), and a proof
# the rank bound gave before the fill was lost with it (03744fab5620, h11 = 6, crashed after
# its proof).  With the flag the worker passes solve(checkpoint=...) a writer: after every rung
# that changed the found operators, progress/ID.ckpt.json holds them (written whole, then
# renamed).  The parent merges it into a timeout, crash or error record (`partial` says so);
# a checkpoint whose route is "rank" or "filtration" makes a timeout or crash record proven
# (filled only with "filtration"), as --goal proof would have kept it.  The file is removed once
# recorded.  r3.11.76: never an error record -- the solve raised, and its exception can be the
# one that withdraws the proof (the hypotheses of Theorem 'cz' failing, a tripwire): it keeps
# the operators, as partial, but stays an error; nor a checkpoint whose basis still holds known
# operators awaiting their certificates (the driver no longer states a route then).

def _checkpoint_record(state: dict) -> dict:
    """The JSON of solve(checkpoint=...)'s state: the record fields of the operators found."""
    ops = state["ops"]
    dims = {str(k): [int(a), int(b)] for k, (a, b) in state["dims"].items()}
    return {"rung": state["rung"], "route": state.get("route"),
            "proven_rung": state.get("proven_rung"), "rank_bound": state.get("rank_bound"),
            "c3": state.get("c3"), "dims": dims,
            "uncertified_in_basis": int(state.get("uncertified_in_basis") or 0),
            "filled": all(a >= b for a, b in dims.values()),
            "seeds_needed": list(state.get("seeds_needed") or ()),
            "n_basis": len(ops), "orders": [g.order for g in ops],
            "z_degrees": [g.z_degree for g in ops], "n_terms": [len(g) for g in ops],
            "charges": state.get("charges"), "negative": state.get("negative"),
            "mori_coords": state.get("mori_coords"),
            "ladder": _ladder_fields(state.get("ladder") or ()),
            "basis": [g.to_str(factor=False) for g in ops], "basis_terms": _basis_terms(ops),
            "seconds": round(float(state.get("seconds") or 0), 2), "peak_rss_mb": _maxrss_mb()}


def handover_hook(spec: str):
    """The hand-over hook named by --handover MODULE:FUNCTION (solve(handover=); imported where
    the solve runs, so that worker processes get it by name)."""
    mod, sep, name = (spec or "").partition(":")
    if not (mod and sep and name):
        raise ValueError(f"--handover: MODULE:FUNCTION, not {spec!r}")
    import importlib
    fn = getattr(importlib.import_module(mod), name, None)
    if not callable(fn):
        raise ValueError(f"--handover: {spec} is not a function")
    return fn


def _checkpoint_writer(path: Path):
    def write(state):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(_checkpoint_record(state)), encoding="utf-8")
        os.replace(tmp, path)
    return write


_KEPT = ("dims", "filled", "c3", "rank_bound", "seeds_needed", "n_basis", "orders", "z_degrees",
         "n_terms", "charges", "negative", "mori_coords", "ladder", "basis", "basis_terms")


def _with_checkpoint(rec: dict, path: Path) -> dict:
    """The parent's side of --partial-records: a timeout, crash or error record without
    operators takes them from the class's checkpoint, and a timeout or crash record its proof,
    if the checkpoint has one (an error record never: r3.11.76); the checkpoint file is removed
    in every case."""
    try:
        ck = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ck = None
    finally:
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".tmp").unlink(missing_ok=True)
    if ck is None or rec.get("status") not in ("timeout", "crashed", "error") or rec.get("basis_terms"):
        return rec
    out = rec | {k: ck[k] for k in _KEPT if k in ck}
    out["partial"] = {"killed": rec["status"], "rung": ck.get("rung"),
                      "seconds": ck.get("seconds"), "peak_rss_mb": ck.get("peak_rss_mb")}
    if out.get("peak_rss_mb") is None and ck.get("peak_rss_mb") is not None:
        out["peak_rss_mb"], out["peak_rss"] = ck["peak_rss_mb"], "at the last checkpoint"
    if (ck.get("route") in ("rank", "filtration") and rec["status"] in ("timeout", "crashed")
            and not ck.get("uncertified_in_basis")):
        out.update(status="proven", proven=True, route=ck["route"],
                   proven_rung=ck.get("proven_rung"), filled=ck["route"] == "filtration")
        out["partial"]["promoted"] = True                   # audit_proofs.py lists these
    else:
        out.update(proven=False, route=None)
    return out


def _summary(I) -> dict:
    """The JSON-able result of one solve()."""
    cz = I.setup["cz"]
    B = cz["basis"]
    mac = cz.get("macaulay") or {}
    out = {
        "status": "proven" if cz["complete"] else "not proven",
        "proven": bool(cz["complete"]),
        "filled": cz.get("filled", True),
        "first_K": {str(k): v for k, v in (mac.get("first_K") or {}).items()},
        "macaulay_added": len(mac.get("added") or ()),
        "route": cz["route"], "rank_bound": cz["rank_bound"], "c3": cz["c3"],
        # c_3(kappa) from CYTools' triple intersection numbers (None without CYTools input);
        # c3 <= c3_kappa is a theorem, c3 == c3_kappa the observation so far
        "c3_kappa": cz.get("c3_kappa"),
        # 1.0.0rc1: is kappa concise (Lemma 'the indicial ideal'; None without
        # kappa), and does condition (*) of Theorem 'the interior identity in a nef chart' hold
        # in the record's chart (from `charges` alone)
        "kappa_concise": cz.get("kappa_concise"), "star": cz.get("star"),
        "goal": cz.get("goal"), "closing_rung": cz.get("closing_rung"), "proven_rung": cz.get("proven_rung"),
        # GKZ seeds of order > 3 that the rank-route proof could not drop (part of `basis`)
        "seeds_needed": [g.order for g in (cz.get("seeds_needed") or ())],
        # the ladder stopped because a search would have exceeded max_unknowns (rerun with
        # --max-unknowns larger and fewer cores; the record is then usually 'not proven')
        "capped": cz.get("capped"),
        # --handover MODULE:FUNCTION: the rung the ladder stopped before, the order, its size,
        # the dims and what the hook returned; None otherwise
        "handover": _jsonable(cz.get("handover")),
        # the order-3 escalation on the last rung: "run", "skipped" (last_resort='auto'
        # with goal='basis', order 2 short) or None (not reached)
        "last_resort": cz.get("last_resort"),
        "ladder_order": cz.get("ladder_order"),
        "skipped_rungs": len(cz.get("skipped_rungs") or ()),
        # lazy certification: "basis" certifies only the operators that are new over C(z)
        # at the random point (the rest are C(z)-combinations of certified ones and are not
        # kept), "all" certifies every operator the searches find
        "certify": cz.get("certify"),
        "n_certified": cz.get("n_certified"), "n_uncertified": cz.get("n_uncertified"),
        # the rank certificate on a filled filtration that did not give 2h+2 at the random
        # point (expected never; the proof stands on the counts): the bound it gave
        "confirm_mismatch": cz.get("confirm_mismatch"),
        # canonical for the C(z)-span of the basis (the ideal, when proven): the reduced
        # echelon form of S_3 at a fixed point, hashed -- two runs of one class must agree
        # on it whatever their presentations (CzBasis.fingerprint); cz_seed is the seed of
        # the random point the counts were taken at (a rerun with another seed is the remedy
        # for a bad point, an O(deg/p) event that only makes the counts low)
        "fingerprint": cz.get("fingerprint"), "cz_seed": cz.get("cz_seed"),
        # novelty-first (r3.8b; the default since r3.8b.3, --no-novelty-first turns it
        # off): on or why off, and how many C(z)-redundant generators were kept modulo two
        # primes only and dropped (n_generators below counts the exact ones)
        "novelty_first": cz.get("novelty_first"),
        # the rung each operator of the unreduced basis was found on (the lattice power the
        # class needed, exactly; the reduced `basis` below can leave that monomial set)
        "found_on": cz.get("found_on"),
        "dims": {str(k): [int(x) for x in v] for k, v in cz["dims"].items()},
        "n_basis": len(B),
        "orders": [g.order for g in B],
        "z_degrees": [g.z_degree for g in B],
        "n_terms": [len(g) for g in B],
        "n_generators": len(I.gens),
        "charges": [[int(x) for x in r] for r in I.setup["charges"]],
        "negative": [int(e) for e in I.negative],
        "mori_coords": [[int(x) for x in m] for m in I.setup.get("mori_coords", ())],
        # None since 2026-10-31: the chart search stops at the chart it uses (counting them
        # all was most of the time of the slow h11 = 5 solves); mum_setup(count=True) counts
        "n_charts": I.setup.get("n_bases"),
        # --mum-chart min_degree (r3.10i): which census chart, and its degree against chart 0's;
        # --chart-hop (r3.10j): where the search hopped, the first chart's rungs, and the
        # basis's fingerprint moved back there (comparable with a run that stayed)
        "chart_choice": I.setup.get("chart_choice"),
        # r3.10l: the census's size (Kahler rays, parallelepiped points with repetition,
        # candidates) and the depth-first search's counts (nodes, seconds), or the fallback's
        "chart_search": _jsonable(I.setup.get("chart_search")),
        # r3.10k: what the rung of 4ti2's whole Graver basis did (--graver-whole) and the
        # graver powers' base (--lattice-base); None when both are off
        "graver_whole": _jsonable(cz.get("graver_whole")),
        "mori_cone": I.setup.get("mori_cone"),
        # before the ladder (CYTools, MUM chart, period, GKZ seeds) and the ladder itself;
        # seconds - setup_seconds - ladder_seconds is what follows it (final basis, rank
        # bound, reduction, fingerprint, escalation, Macaulay)
        "setup_seconds": round(float(cz.get("setup_seconds") or 0), 2),
        "ladder_seconds": round(float(cz.get("ladder_seconds") or 0), 2),
        # solve's parameters with its defaults resolved (the `options` of the record keep
        # None for "solve's default", which changes between revisions)
        "params": cz.get("params"),
        # per rung: the dims after it, so that scan_report.py can tell the rungs that
        # changed something from those that did not
        "ladder": _ladder_fields(I.setup.get("ladder", ())),
        "not_certified": len(cz.get("not_certified") or ()),
        "deepenings": len(cz.get("deepenings") or ()),
        # expanded, not sympy-factored (1.0.0rc1): the same string with or without sympy, and no
        # factoring of thousand-term operators inside the class's clock.  For a factored view,
        # pf_outputs.to_operator(terms).to_str() (with sympy)
        "basis": [g.to_str(factor=False) for g in B],
        "basis_terms": _basis_terms(B),
    }
    if "completion" in I.setup:
        out["hilbert"] = I.setup["completion"]["hilbert"]
    total = getattr(getattr(I, "mm", None), "total", None)
    if total:
        out["mm"] = {k: v for k, v in total.items() if isinstance(v, (int, float))}
    return out


# --progress-logs (r3.10e).  A timeout is recorded by the parent, which then kills the worker,
# so nothing of the solve reaches the ledger: the record says only how long it ran.  With the
# progress logs (the default since r3.10f) each class's solve runs verbosely into progress/ID.log (Python and C-level output
# alike, line-buffered, so a killed solve leaves every line it printed), and the parent reads
# from that log the last rung the class finished -- printed by solve() when a rung ends, as
#   "  ansatz + graver^2 deg<=7  (358 monomials): searched order [2]     S_2 9/10, S_3 42/44   [414.4s]"
# -- into the timeout's record.  The rung that was running when the class was killed is the
# next one of its ladder.

_RUNG_LINE = re.compile(r"^\s*ansatz (?P<rung>.+?)\s*\(\s*(?P<monomials>\d+) monomials\): .*?"
                        r"(?P<dims>S_\d+ \d+/\d+(?:, S_\d+ \d+/\d+)*)(?:, c_3 = \d+)?"
                        r"\s+\[(?P<seconds>[\d.]+)s\]\s*$")
# r3.10g: solve() says when the rank bound closes along the ladder; with goal="basis" the
# ladder goes on for the filtered basis, and a timeout there keeps the proof only here
_PROVEN_LINE = re.compile(r"^\s*proven on '(?P<rung>.+)' by the rank bound")


def read_progress(path) -> dict | None:
    """What a class's progress log says about how far its solve got: the rungs it finished
    (with their seconds) and the last one -- its name, monomials, dims after it.  None
    without a log."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lines = text.splitlines()
    rungs = [m for m in map(_RUNG_LINE.match, lines) if m]
    out = {"log": f"progress/{Path(path).name}", "rungs": len(rungs),
           "rungs_seconds": round(sum(float(m["seconds"]) for m in rungs), 1)}
    proven = [m for m in map(_PROVEN_LINE.match, lines) if m]
    if proven:                                      # r3.10g: proven on the way, then killed
        out["proven_rung"] = proven[0]["rung"]
    if rungs:
        m = rungs[-1]
        out.update(last_rung=m["rung"].strip(), monomials=int(m["monomials"]),
                   dims={k: [int(a), int(b)]
                         for k, a, b in re.findall(r"S_(\d+) (\d+)/(\d+)", m["dims"])},
                   last_rung_seconds=float(m["seconds"]))
    return out


def _progress_dir(opts: dict, d: Path) -> Path | None:
    """Where the classes' progress logs go: h11_N/progress (the default since r3.10f), or
    None with --no-progress-logs."""
    if opts.get("progress_logs") is False:
        return None
    pdir = d / "progress"
    pdir.mkdir(parents=True, exist_ok=True)
    return pdir


def _with_progress(rec: dict, path: Path) -> dict:
    """The parent's side: a timeout or a crash gets `progress` from its class's log; a proven
    class's log is removed (its record has the ladder); the rest keep theirs."""
    if rec.get("status") in ("timeout", "crashed"):
        p = read_progress(path)
        return rec | {"progress": p} if p is not None else rec
    if rec.get("status") == "proven":
        path.unlink(missing_ok=True)
    return rec


@contextlib.contextmanager
def _progress_log(path):
    """With a path: the solve's output -- print and C-level alike -- goes to that file while
    the class runs (and the solve is verbose); without one, nothing changes."""
    if path is None:
        yield False
        return
    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except (OSError, ValueError):
            pass
    f = open(path, "w", encoding="utf-8", buffering=1)
    saved, old = (os.dup(1), os.dup(2)), (sys.stdout, sys.stderr)
    try:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        sys.stdout = sys.stderr = f
        yield True
    finally:
        try:
            f.flush()
        finally:
            sys.stdout, sys.stderr = old
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
            f.close()


_TASKS_DONE = [0]          # the classes this worker process has solved (peak_rss below)


def _phase_cy(task: dict):
    """The CYTools Calabi-Yau of a 'triangulation' task: the polytope `vertices` with the fine
    regular star triangulation `simplices`, given as positions in the polytope's points not
    interior to facets (CYTools' order, the origin first; `points` repeats them, and a CYTools
    that orders them otherwise is an error, not a guess).  solve(cy=...) then builds its MUM
    chart from that triangulation's Mori cone cap, i.e. at that phase's large complex structure
    point, exactly as solve(points=...) does from CYTools' default triangulation."""
    from cytools import Polytope
    p = Polytope([[int(x) for x in v] for v in task["vertices"]])
    pts = [tuple(int(round(float(x))) for x in q) for q in p.points_not_interior_to_facets()]
    if task.get("points") is not None and [tuple(int(x) for x in q) for q in task["points"]] != pts:
        raise ValueError("the polytope's points are not in the order the task's simplices refer to")
    labels = getattr(p, "labels_not_facet", None)
    labels = labels() if callable(labels) else labels
    labels = [int(v) for v in labels] if labels is not None and len(labels) == len(pts) else list(range(len(pts)))
    want = sorted(sorted(int(j) for j in s) for s in task["simplices"])
    t = p.triangulate(simplices=[[labels[j] for j in s] for s in want])
    where = {q: j for j, q in enumerate(pts)}
    tp = [where[tuple(int(round(float(x))) for x in q)] for q in t.points()]
    try:
        S = t.simplices(as_indices=True)
    except TypeError:                                       # a CYTools without as_indices=
        pos = {v: i for i, v in enumerate(labels)}
        S = [[pos[int(v)] for v in s] for s in t.simplices()]
        tp = list(range(len(pts)))
    if sorted(sorted(tp[int(v)] for v in s) for s in S) != want:
        raise ValueError("CYTools did not return the triangulation the task names")
    return t.cy() if hasattr(t, "cy") else t.get_cy()


def _solve(task: dict, opts: dict, mods) -> dict:
    _, pfp, _ = mods
    rec = {"status": "error", "started": now()}
    pdir = opts.get("progress_dir")
    ppath = (Path(pdir) / f"{task['glsm_id']}.log") if pdir and task.get("glsm_id") else None
    ckpath = (ppath.with_name(f"{task['glsm_id']}.ckpt.json")
              if ppath is not None and opts.get("partial_records") else None)
    rss0, first = _maxrss_mb(), _TASKS_DONE[0] == 0
    if ckpath is not None:                                  # a stale one from a killed run
        ckpath.unlink(missing_ok=True)
    t0 = time.perf_counter()
    with _progress_log(ppath) as verbose, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if verbose:
            print(f"{task['glsm_id']}  started {rec['started']}", flush=True)
        try:
            kw = dict(verbose=verbose, box_max=opts["box_max"], K_max=opts["k_max"])
            for key, name in (("macaulay", "macaulay"), ("fill_box", "fill_box"),
                              ("chart", "chart"), ("goal", "goal"), ("lattice", "lattice_powers"),
                              ("lattice_max", "lattice_max"), ("lattice_step", "lattice_step"),
                              ("max_unknowns", "max_unknowns"),
                              ("ladder", "ladder_order"), ("ladder_growth", "ladder_growth"),
                              ("last_resort", "last_resort"), ("certify", "certify"),
                              ("graver_order", "graver_order"), ("lattice_growth", "lattice_growth"),
                              ("cz_seed", "cz_seed"), ("mum_chart", "mum_chart"),
                              ("novelty_first", "novelty_first"), ("graver_source", "graver_source"),
                              ("graver_radius", "graver_radius"), ("graver_whole", "graver_whole"),
                              ("lattice_base", "lattice_base"),
                              ("graver_whole_order3", "graver_whole_order3"),
                              ("chart_hop", "chart_hop"), ("chart_fallback", "chart_fallback"),
                              ("census_max_points", "census_max_points"),
                              ("census_max_nodes", "census_max_nodes"),
                              ("macaulay_max", "macaulay_max"),
                              ("macaulay_degree", "macaulay_degree"),
                              ("handover_unknowns", "handover_unknowns")):
                if opts.get(key) is not None:
                    kw[name] = opts[key]
            if opts.get("handover"):                        # --handover MODULE:FUNCTION
                kw["handover"] = handover_hook(opts["handover"])
            if ckpath is not None:                          # --partial-records (r3.11.37)
                kw["checkpoint"] = _checkpoint_writer(ckpath)
            if task["kind"] == "points":
                I = pfp.solve(points=task["vertices"], **kw)
            elif task["kind"] == "triangulation":           # one phase of a class (phase_classes.py)
                I = pfp.solve(cy=_phase_cy(task), **kw)
            elif task["kind"] == "charges":
                I = pfp.solve(charges=task["charges"], mori_rays=task["mori_rays"],
                              negative=tuple(task.get("negative") or (0,)), **kw)
            else:
                raise ValueError(f"unknown kind of class {task['kind']!r}")
            rec.update(_summary(I))
        except Exception as e:                              # noqa: BLE001 -- recorded
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    # r3.11.37: the worker's peak resident memory after this class.  "exact" when it is this
    # class's own peak -- the worker's first class, or a class that raised the peak; else the
    # class stayed under a peak an earlier class set ("upper bound").  --max-tasks 1 (a new
    # process per class) makes every class's exact.
    rss1 = _maxrss_mb()
    if rss1 is not None:
        rec["peak_rss_mb"] = rss1
        rec["peak_rss"] = "exact" if first or rss0 is None or rss1 > rss0 else "upper bound"
    _TASKS_DONE[0] += 1
    msgs = sorted({str(w.message) for w in caught})
    if msgs:
        rec["warnings"] = msgs[:20]
    return rec


def _enable_backend(mm, opts: dict) -> None:
    """The multimodular backend of a worker: identity or series rows, one process (the
    parallelism is across classes), the confirmation of a reconstruction ('product', the
    default since r3.10c, or 'canonical' with --confirm canonical), incremental elimination
    (the default since r3.10f; --no-incremental, every null space from nothing), and the
    region geometry."""
    kw = {"confirm": opts["confirm"]} if opts.get("confirm") else {}
    if opts.get("incremental") is not None:
        kw["incremental"] = bool(opts["incremental"])
    if opts.get("incremental") is not False:
        for key in ("incremental_step", "incremental_mb"):
            if opts.get(key) is not None:
                kw[key] = opts[key]
    mm.enable(rows=opts["rows"], workers=0, **kw)
    if hasattr(mm, "set_geometry"):
        try:
            mm.set_geometry(opts["geometry"])
        except (ImportError, ValueError):                   # e.g. no PyNormaliz
            mm.set_geometry("fm")
    if opts.get("cert_expand") and hasattr(mm, "set_cert_expand"):   # r3.11.22
        mm.set_cert_expand(opts["cert_expand"])


def _worker(conn, opts: dict, log_path: str):
    """Import once, say ready, then solve the tasks sent until None.  CYTools is imported here
    too (1.0.0rc1), before the first task: solve(points=...) imported it inside the first class's
    clock, which --max-tasks 1 (a new process per class) turned into every class's.  The time to
    ready goes into the environment as startup_seconds."""
    t_start = time.perf_counter()
    _common.ignore_signals()                                # the parent handles Ctrl-C
    if log_path:                                            # Python and C-level output alike
        log = open(log_path, "a", buffering=1)
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        sys.stdout = sys.stderr = log
    try:
        mods = _common.import_pf()
        _, _, mm = mods
        if opts["method"] == "multimodular" and mm is not None:
            _enable_backend(mm, opts)
        try:
            import flint
            flint.ctx.threads = 1                           # parallel across processes
        except Exception:                                   # noqa: BLE001
            pass
        try:                                                # outside every class's clock
            import cytools  # noqa: F401
        except Exception:                                   # noqa: BLE001 -- charges only
            pass
        env = _common.environment(mods)
        env["multimodular"] = opts["method"] == "multimodular" and mm is not None
        try:                                                # which 4ti2 the solves can see
            env["4ti2"] = mods[0].four_ti_2_info()          # no paths: records are published
        except Exception:                                   # noqa: BLE001
            env["4ti2"] = None
        env["startup_seconds"] = round(time.perf_counter() - t_start, 2)
        conn.send(("ready", env))
    except BaseException as e:                              # noqa: BLE001 -- report and stop
        conn.send(("failed", f"{type(e).__name__}: {e}", traceback.format_exc()))
        return
    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):
            return
        if task is None:
            return
        conn.send(_solve(task, opts, mods))


class _Worker:
    def __init__(self, ctx, opts, log_path):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, opts, log_path), daemon=True)
        self.proc.start()
        child.close()
        self.ready, self.env, self.task, self.t0, self.n = False, None, None, None, 0

    def submit(self, entry):
        self.task, self.t0 = entry, time.monotonic()
        self.conn.send(_task(entry))

    def stop(self, kill=False):
        if self.proc.is_alive():
            if kill:
                self.proc.kill()
            else:
                try:
                    self.conn.send(None)
                except (OSError, BrokenPipeError):
                    self.proc.kill()
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join()
        self.conn.close()


# ---------------------------------------------------------------- the parent

def _task(entry: dict) -> dict:
    """What a worker needs from a class: the representative polytope, or a charge matrix."""
    if entry.get("kind", "points") == "points":
        rep = next(p for p in entry["polytopes"] if p["index"] == entry["representative"])
        return {"kind": "points", "vertices": rep["vertices"], "glsm_id": entry["glsm_id"]}
    if entry["kind"] == "triangulation":                    # a phase: phase_classes.py
        rep = next(p for p in entry["polytopes"] if p["index"] == entry["representative"])
        return {"kind": "triangulation", "vertices": rep["vertices"], "glsm_id": entry["glsm_id"],
                "points": entry["phase"].get("points"), "simplices": entry["phase"]["simplices"]}
    return {k: entry[k] for k in ("kind", "charges", "mori_rays", "negative", "glsm_id")
            if k in entry}


def _base(entry: dict, n: int) -> dict:
    out = {"id": f"h11={n}/{entry['glsm_id']}", "h11": n, "glsm_id": entry["glsm_id"],
           "glsm": entry.get("glsm"), "kind": entry.get("kind", "points"),
           "representative": entry.get("representative"),
           "polytopes": [{"index": p["index"], "vertices": p["vertices"],
                          "lattice_index": p.get("lattice_index"), "h21": p.get("h21")}
                         for p in entry.get("polytopes", ())]}
    if entry.get("kind") == "triangulation":                # which class, and which of its phases
        out["class_id"], out["phase"] = entry["class_id"], entry["phase"]
    return out


def _say(line: str):
    """Print, but never die of it: if the console went away (a closed terminal, a pipe into
    head), stop printing and keep working -- run.log has every line anyway."""
    try:
        print(line, flush=True)
    except (BrokenPipeError, OSError):
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except OSError:
            pass


def _fmt(t: float) -> str:
    t = int(t)
    return f"{t // 3600}h{t % 3600 // 60:02d}m" if t >= 3600 else f"{t // 60}m{t % 60:02d}s"


def run(n: int, *, cores=1, timeout=3600.0, data_dir=DATA, out_dir=OUTPUTS, retry=None,
        rerun=False, only=None, limit=None, order="small", shard=None, max_tasks=100,
        classes_file=None, opts=None, verbose=True) -> dict:
    """Solve the classes of h11 = n that are not done yet (or, with only=[id prefixes],
    exactly those classes); returns the tally of this run."""
    from glsm_classes import load_classes
    import json
    opts = dict(method="multimodular", rows="identity", geometry="fm", box_max=0, k_max=6,
                macaulay="diagnostic", fill_box=None, chart="auto",
                goal="basis", lattice=None, lattice_max=None, lattice_step=None,
                max_unknowns=None, ladder=None, ladder_growth=None,
                last_resort=None, certify=None, graver_order=None, lattice_growth=None,
                cz_seed=None, mum_chart=None, novelty_first=None, graver_source=None,
                graver_radius=None, graver_whole=None, lattice_base=None,
                graver_whole_order3=None,
                confirm=None, incremental=None, incremental_step=None,
                incremental_mb=None, progress_logs=None, chart_hop=None, chart_fallback=None,
                census_max_points=None, census_max_nodes=None, macaulay_max=None,
                macaulay_degree=None) | (opts or {})
    d = h11_dir(n, out_dir)
    cached = (d / "glsm_classes.json").exists()            # quiet when glsm_classes.py ran
    C = (json.loads(Path(classes_file).read_text()) if classes_file
         else load_classes(n, data_dir, out_dir, cores=cores, verbose=verbose and not cached))
    entries = list(C["classes"])
    ledger_path = d / "records.jsonl"
    if shard:
        i, N = shard
        entries = [e for e in entries if int(e["glsm_id"], 16) % N == i]
        ledger_path = d / f"records.shard-{i}-of-{N}.jsonl"
    seen = last_records(sorted(d.glob("records*.jsonl")))
    redo = (set(RETRY) if retry is True else retry_statuses(retry) if retry else set())

    def todo(e):
        if only is not None:                  # named explicitly: run, recorded or not
            return any(e["glsm_id"].startswith(p) for p in only)
        r = seen.get(e["glsm_id"])
        if rerun or r is None or r.get("status") in redo:
            return True
        return "short" in redo and r.get("status") == "proven" and r.get("filled") is False
    entries = [e for e in entries if todo(e)]
    if only is not None:
        missing = [p for p in only if not any(e["glsm_id"].startswith(p) for e in entries)]
        if missing and verbose:
            _say(f"h11 = {n}: no class matches --only {', '.join(missing)}")
    entries.sort(key=lambda e: (e.get("n_points", 0), e["glsm_id"]), reverse=(order == "large"))
    if limit:
        entries = entries[:limit]
    tally, total = Counter(), len(entries)
    if verbose and total:
        try:
            stale = _common.stale_version(_common.import_pf())
        except Exception:                                   # noqa: BLE001 -- a warning only
            stale = None
        if stale:
            _say(f"WARNING: {stale}")
    if verbose:
        _say(f"h11 = {n}: {len(C['classes'])} classes, {len(seen)} recorded, {total} to run "
             f"on {cores} process{'es' if cores > 1 else ''} (timeout {timeout:g}s) "
             f"-> {ledger_path}")
    if not total:
        return tally
    ctx = mp.get_context("spawn")
    log_path = str(d / "workers.log")
    wopts, pdir = dict(opts), _progress_dir(opts, d)    # the workers' options: + where to log
    if pdir is not None:
        wopts["progress_dir"] = str(pdir)
    queue = deque(entries)
    done, t_start, noted = 0, time.monotonic(), False
    width = len(str(total))
    with Ledger(ledger_path) as ledger, open(d / "run.log", "a") as runlog:
        workers = [_Worker(ctx, wopts, log_path) for _ in range(min(cores, total))]
        runlog.write(f"# {now()}  h11={n}  {total} classes  cores={cores}  timeout={timeout}  "
                     f"opts={opts}\n")
        try:
            while queue or any(w.task is not None for w in workers):
                for w in workers:
                    if w.ready and w.task is None and queue:
                        w.submit(queue.popleft())
                mpc.wait([w.conn for w in workers] + [w.proc.sentinel for w in workers],
                         timeout=1.0)
                for i, w in enumerate(workers):
                    rec, msg = None, None
                    if w.conn.poll():
                        try:
                            msg = w.conn.recv()
                        except (EOFError, OSError):         # the worker is gone
                            msg = None
                            w.proc.join(2)
                    if isinstance(msg, tuple):                       # start-up message
                        if msg[0] == "ready":
                            w.ready, w.env = True, msg[1]
                            if (verbose and not noted and opts["method"] == "multimodular"
                                    and not msg[1].get("multimodular")):
                                _say("note: the Picard-Fuchs code has no multimodular module; "
                                     "exact null spaces instead")
                                noted = True
                            continue
                        raise RuntimeError(f"a worker could not start: {msg[1]}\n{msg[2]}")
                    if isinstance(msg, dict):
                        rec = msg
                    elif w.task is not None and not w.proc.is_alive():
                        rec = {"status": "crashed", "exitcode": w.proc.exitcode,
                               "seconds": round(time.monotonic() - w.t0, 1)}
                    elif w.task is not None and timeout and time.monotonic() - w.t0 > timeout:
                        rec = {"status": "timeout", "seconds": round(time.monotonic() - w.t0, 1)}
                    elif w.task is None and not w.proc.is_alive():
                        if not w.ready:
                            raise RuntimeError(f"a worker died while starting (exit code "
                                               f"{w.proc.exitcode}); see {log_path}")
                        workers[i] = _Worker(ctx, wopts, log_path)
                        continue
                    if rec is None:
                        continue
                    entry = w.task
                    w.task, w.n = None, w.n + 1
                    if pdir is not None:
                        rec = _with_progress(rec, pdir / f"{entry['glsm_id']}.log")
                        if opts.get("partial_records"):     # r3.11.37
                            rec = _with_checkpoint(rec, pdir / f"{entry['glsm_id']}.ckpt.json")
                    full = _base(entry, n) | rec | {"finished": now(), "finished_ts": time.time(),
                                                    "environment": w.env,
                                                    "options": opts | {"timeout": timeout}}
                    ledger.append(full)
                    done += 1
                    tally[full["status"]] += 1
                    el = time.monotonic() - t_start
                    # the mean wall time per record times what is left, which a heavy tail
                    # makes optimistic: the classes still running are named with it
                    eta = el / done * (total - done)
                    running = [time.monotonic() - w2.t0 for w2 in workers if w2.task is not None]
                    tail = (f"; {len(running)} running, longest {_fmt(max(running))}"
                            if running else "")
                    short_dims = ("  " + " ".join(f"S_{k} {v[0]}/{v[1]}" for k, v in
                                                  sorted((full.get("dims") or {}).items()))
                                  if full.get("filled") is False or full["status"] == "not proven"
                                  else "")
                    prog = full.get("progress") or {}
                    if prog.get("last_rung"):               # a timeout, with --progress-logs
                        short_dims += (f"  after {prog['last_rung']}: " + " ".join(
                            f"S_{k} {v[0]}/{v[1]}" for k, v in sorted(prog["dims"].items())))
                    part = full.get("partial")
                    if part:                                # r3.11.37: --partial-records
                        short_dims += (f"  (partial record: {full.get('n_basis', 0)} operators kept "
                                       f"from '{part.get('rung')}'"
                                       + (f"; {part['killed']}, recorded proven" if full["status"] == "proven"
                                          else "") + ")")
                    elif prog.get("proven_rung"):           # r3.10g: proven, then killed
                        short_dims += (f"  (proven by the rank bound on {prog['proven_rung']}; "
                                       f"--goal proof keeps it)")
                    line = (f"[{done:>{width}}/{total}] {entry['glsm_id']}  {full['status']:<10} "
                            + (f"{full['n_basis']} ops {full['orders']}  " if "n_basis" in full
                               else "") + f"{full.get('seconds', '-')}s  "
                            f"({len(full['polytopes'])} polytope"
                            f"{'s' if len(full['polytopes']) != 1 else ''})"
                            + ("  short" if full.get("filled") is False else "")
                            + short_dims
                            + (f"  {full['error']}" if "error" in full else "")
                            + f"  [{_fmt(el)} elapsed, ~{_fmt(eta)} left{tail}]")
                    if verbose:
                        _say(line)
                    runlog.write(line + "\n")
                    runlog.flush()
                    if rec["status"] in ("timeout", "crashed") or w.n >= max_tasks:
                        w.stop(kill=rec["status"] in ("timeout", "crashed"))
                        workers[i] = _Worker(ctx, wopts, log_path)
        except KeyboardInterrupt:
            _say(f"\ninterrupted: {done} of {total} recorded; rerun to continue")
            runlog.write(f"# interrupted after {done} of {total}\n")
            raise
        finally:
            for w in workers:
                w.stop(kill=w.task is not None)
    write_summary(n, out_dir)
    if verbose:
        _say(f"h11 = {n}: {dict(tally)} in {_fmt(time.monotonic() - t_start)}")
    return tally


def write_summary(n: int, out_dir=OUTPUTS) -> dict:
    """outputs/h11_{n}/summary.json: the last record of every class, counted by status."""
    d = h11_dir(n, out_dir)
    recs = last_records(sorted(d.glob("records*.jsonl")))
    by = Counter(r.get("status") for r in recs.values())
    out = {"h11": n, "updated": now(), "classes_recorded": len(recs), "by_status": dict(by),
           "seconds": round(sum(float(r.get("seconds") or 0) for r in recs.values()), 1)}
    write_json(d / "summary.json", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, help="h11")
    ap.add_argument("--cores", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per class (0: none)")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(OUTPUTS))
    ap.add_argument("--retry", nargs="?", const="failed", metavar="WHICH",
                    help="rerun errors, timeouts and crashes; '--retry unproven' reruns the "
                         "'not proven' classes (with a larger --box-max), '--retry short' the "
                         "proven classes with low-order generators not exhibited (with "
                         "--fill-box or --macaulay rational), '--retry all' everything; "
                         "or a comma list of error, timeout, crashed, unproven, short")
    ap.add_argument("--rerun", action="store_true", help="rerun every class")
    ap.add_argument("--only", metavar="IDS", help="run just these classes: a comma list of "
                    "glsm_id prefixes, or @FILE with one id per line (recorded or not; the "
                    "newest record of a class is the one that counts)")
    ap.add_argument("--limit", type=int, help="run at most this many classes")
    ap.add_argument("--order", choices=("small", "large"), default="small",
                    help="smallest classes (fewest points) first, or largest first")
    ap.add_argument("--shard", help="i/N: only the classes with id = i mod N")
    ap.add_argument("--max-tasks", type=int, default=100, help="classes per worker before it "
                    "is replaced (bounds memory)")
    ap.add_argument("--classes", help="a glsm_classes.json to use instead (e.g. complete "
                    "intersections given by 'kind': 'charges', or the phases of the classes, "
                    "'kind': 'triangulation', which phase_classes.py writes)")
    ap.add_argument("--method", choices=("multimodular", "modular"), default="multimodular")
    ap.add_argument("--rows", choices=("identity", "series"), default="identity")
    ap.add_argument("--geometry", choices=("auto", "fm", "normaliz", "both"), default="fm",
                    help="the certificates' coset geometry: fm (Fourier-Motzkin; the default since "
                         "r3.11.77), auto (Normaliz if PyNormaliz imports), normaliz, both (both, "
                         "raising where they differ)")
    ap.add_argument("--cert-expand", choices=("dict", "flint"), default=None,
                    help="r3.11.22, EXPERIMENTAL: a certificate's regions whose Phi must vanish "
                         "identically (the interior one) expanded by python-flint's fmpz_mpoly "
                         "(flint) instead of Python ints (dict, the default); the same verdicts")
    ap.add_argument("--box-max", type=int, default=0,
                    help="solve(box_max=D): boxes |a| <= 1..D after the lattice rungs (opt-in; "
                         "complete in principle, cubic in C(D+h,h)); default 0 = none")
    ap.add_argument("--goal", choices=("basis", "proof"), default="basis",
                    help="solve(goal=...): 'basis' runs the ladder until the filtered presentation "
                         "(C(h,2) order-2 and c3 order-3 operators) is found, recording the rank "
                         "proof when it closes earlier; 'proof' stops at the first proof")
    ap.add_argument("--lattice", default=None, metavar="SPEC",
                    help="solve(lattice_powers=...): comma list base:k, e.g. "
                         "'markov:2,graver:2,graver:3' (the default; the bases of the h11 = 4 "
                         "classes proven by October lie within graver:3) or 'markov:2,graver:2'; "
                         "'none' for no lattice rungs")
    ap.add_argument("--lattice-max", type=int, default=None,
                    help="solve(lattice_max=N): largest lattice rung tried (default 1000 monomials)")
    ap.add_argument("--lattice-step", type=int, default=None,
                    help="solve(lattice_step=s): degrees per escalation step of the lattice rungs "
                         "(default 1; 2 was 21.5 s against 31.8 s on the h11 = 4 model, same presentation)")
    ap.add_argument("--ladder", choices=("fixed", "cost"), default=None,
                    help="solve(ladder_order=...): 'fixed' (default) runs the rungs in sequence "
                         "(Mori, Markov, Graver, the lattice powers degree by degree, the boxes); "
                         "'cost' runs the same families as a priority queue, the smallest "
                         "candidate rung next, skipping steps that add nothing and merging "
                         "steps that add less than --ladder-growth")
    ap.add_argument("--ladder-growth", type=float, default=None,
                    help="solve(ladder_growth=r): with --ladder cost, the least relative growth "
                         "of the monomial set per rung for the Graver levels and the boxes "
                         "(default 0.25)")
    ap.add_argument("--lattice-growth", type=float, default=None,
                    help="solve(lattice_growth=r): with --ladder cost, the least relative growth "
                         "per rung for the lattice powers markov^k, graver^k, whose degree steps "
                         "are many and small (default 0.5)")
    ap.add_argument("--graver-order", choices=("degree", "anticanonical"), default=None,
                    help="solve(graver_order=...): with --ladder cost, the grading of the Graver "
                         "levels searched after Markov: total degree |a| (default) or the "
                         "anticanonical degree -l_0.a of the fixed ladder's batches")
    ap.add_argument("--certify", choices=("basis", "all"), default=None,
                    help="solve(certify=...): 'basis' (default) certifies an operator of a search "
                         "only when it is new over C(z) at the random point -- the others are "
                         "C(z)-combinations of certified operators and never enter the basis; 'all' "
                         "certifies every operator found (the previous behaviour, up to 10x "
                         "the certification time on classes with many redundant operators)")
    ap.add_argument("--cz-seed", type=int, default=None,
                    help="solve(cz_seed=s): the seed of the random point of the C(z)-counts (default "
                         "1: runs are reproducible).  A class 'not proven' or 'short' that a rerun "
                         "with another seed proves had a bad point -- an O(deg/p) event, never a "
                         "wrong proof; one that stays so had no basis in the ladder's monomials")
    ap.add_argument("--last-resort", choices=("auto", "always", "never"), default=None,
                    help="solve(last_resort=...): the order-3 search on the last rung when the "
                         "ladder ran out with order 2 short.  'auto' (default) runs it only with "
                         "--goal proof -- with --goal basis it is the most expensive step and "
                         "yields a short basis at best; 'always' as before; 'never'")
    ap.add_argument("--max-unknowns", type=int, default=None,
                    help="solve(max_unknowns=N): largest null space one search may set up (default "
                         "12000 unknowns; near it a class peaked at about 7 GB, up to 18 GB, in the "
                         "release's h11 = 5 run); a class whose ladder hits it is recorded "
                         "'not proven' with `capped` set -- rerun those with a larger cap and fewer cores")
    ap.add_argument("--k-max", type=int, default=6, help="solve(K_max=...)")
    ap.add_argument("--macaulay", choices=("off", "diagnostic", "rational"),
                    default="diagnostic",
                    help="solve(macaulay=...): what to do about low-order generators the rank "
                         "route proved but did not exhibit ('short' classes)")
    ap.add_argument("--macaulay-max", type=int, default=None,
                    help="solve(macaulay_max=...): the most unknowns of one Macaulay step "
                         "(default 20000; --macaulay rational, the short classes)")
    ap.add_argument("--macaulay-degree", type=int, default=None,
                    help="solve(macaulay_degree=...): the largest z-degree the Macaulay step "
                         "tries (default 40)")
    ap.add_argument("--fill-box", type=int, default=None,
                    help="solve(fill_box=D): after the proof keep searching boxes up to |a| <= D "
                         "for the missing low-order generators (use with --retry short)")
    ap.add_argument("--mum-chart", choices=("census", "min_degree", "cones"), default=None,
                    help="solve(mum_chart=...); by default solve's choice: 'min_degree' (polytope "
                         "classes; charge-matrix classes keep their own chart). 'census' the first "
                         "MUM chart found by enumeration, the chart of the h11 <= 5 ledgers "
                         "computed before 4 Nov (searched depth first since r3.10l, the same chart); "
                         "'min_degree' (r3.10i, the default since 4 Nov) of the first 200 census "
                         "charts the one of smallest degree on the period's support; 'cones' (r3.10l, "
                         "EXPERIMENTAL) one chart from the simplicial cones of Kahler rays around "
                         "-K_V, the least support degree, no census "
                         "(docs/options.md)")
    ap.add_argument("--chart-fallback", choices=("cones",), default=None,
                    help="solve(chart_fallback=...), r3.10l, EXPERIMENTAL: when the census passes "
                         "--census-max-points or --census-max-nodes, take --mum-chart cones' chart "
                         "instead of failing (the record's chart_choice says so)")
    ap.add_argument("--census-max-points", type=int, default=None,
                    help="solve(census_max_points=...), r3.10l: the most parallelepiped points "
                         "(counted with repetition) the MUM chart census may build; default no bound "
                         "(h11 = 5's largest proven class has 74322, the finished ones of a "
                         "200-class h11 = 6 sample "
                         "up to 22707)")
    ap.add_argument("--census-max-nodes", type=int, default=None,
                    help="solve(census_max_nodes=...), r3.10l: the most nodes the census's "
                         "depth-first search may visit; default no bound")
    ap.add_argument("--chart-hop", nargs="?", const="graver", choices=("graver", "markov"),
                    default=None,
                    help="solve(chart_hop=...), r3.10j, EXPERIMENTAL: when the ladder leaves the "
                         "toric rungs with an order still short -- before the lattice powers "
                         "(graver, the default of the bare flag) or before the Graver rungs "
                         "(markov) -- go on in the census chart where the operators found so far "
                         "are smallest, with them as known operators "
                         "(docs/options.md)")
    ap.add_argument("--novelty-first", action=argparse.BooleanOptionalAction, default=None,
                    help="solve(novelty_first=...): reconstruct only the operators that are "
                         "certified (new over C(z)); the C(z)-redundant ones stay residues "
                         "modulo two primes and are dropped at the end.  The default since "
                         "r3.8b.3 (the same bases and fingerprints on all 1177 proven h11 = 4 "
                         "classes, fewer primes); --no-novelty-first reconstructs every "
                         "generator exactly (docs/options.md)")
    ap.add_argument("--chart", choices=("auto", "mum", "dense"), default="auto",
                    help="solve(chart=...)")
    ap.add_argument("--graver-source", choices=("scan", "4ti2", "4ti2-box", "scan-exact"),
                    default=None,
                    help="solve(graver_source=...): the Graver monomials from the scan of the "
                         "box |m_a| <= 3 (default) or from 4ti2's whole Graver basis -- "
                         "experimental, r3.9f; 4ti2-box: 4ti2's elements in the box, "
                         "scan-exact: the scan without its non-Graver vectors (the same set "
                         "without 4ti2) -- experimental, r3.10k (docs/options.md)")
    ap.add_argument("--graver-radius", type=int, default=None,
                    help="solve(graver_radius=...), r3.10k: the box's R, max |m_a| <= R, for "
                         "scan, 4ti2-box and scan-exact (default 3)")
    ap.add_argument("--graver-whole", choices=("off", "rung", "cut"), default=None,
                    help="solve(graver_whole=...), r3.10k, EXPERIMENTAL: one rung of 4ti2's "
                         "whole Graver basis after the box's Graver levels, before the lattice "
                         "powers; past --max-unknowns skipped (rung) or cut to the radius that "
                         "fits (cut); needs 4ti2 (default off)")
    ap.add_argument("--lattice-base", choices=("box", "whole", "auto"), default=None,
                    help="solve(lattice_base=...), r3.10k, EXPERIMENTAL: the graver powers from "
                         "the Graver levels' set (box, default), 4ti2's whole basis (whole), or "
                         "the whole basis only if the whole rung found a new direction (auto)")
    ap.add_argument("--graver-whole-order3", action=argparse.BooleanOptionalAction, default=None,
                    help="solve(graver_whole_order3=...), r3.10k, EXPERIMENTAL: with --goal "
                         "proof, the whole rung is also searched at order 3 while order 2 is "
                         "short, if order 3 fits --max-unknowns")
    ap.add_argument("--confirm", choices=("canonical", "product"), default=None,
                    help="how the multimodular backend confirms a reconstruction at one more "
                         "prime: a product with the rows there (product, the default since "
                         "r3.10c) or their canonical form (canonical, the default before; "
                         "MMConfig(confirm=...), docs/options.md)")
    ap.add_argument("--incremental", action=argparse.BooleanOptionalAction, default=None,
                    help="incremental elimination across rungs: each null space continues the "
                         "last one of its order instead of starting from nothing -- the "
                         "default since r3.10f (r3.10a; the same answers and presentations in "
                         "three 200-class checks); --no-incremental starts every null space "
                         "afresh, as before.  The state kept between rungs takes memory "
                         "(--incremental-mb per worker)")
    ap.add_argument("--incremental-step", type=float, default=None,
                    help="with --incremental: the largest share of new columns a rung may bring "
                         "and still continue (default 0.3)")
    ap.add_argument("--incremental-mb", type=float, default=None,
                    help="with --incremental: the most memory (MB) the state kept between rungs "
                         "may take in one worker (default 2048); above it the next rung starts "
                         "afresh")
    ap.add_argument("--progress-logs", action=argparse.BooleanOptionalAction, default=None,
                    help="each class's solve runs verbosely into h11_N/progress/ID.log, and a "
                         "timeout's record gets `progress`: the rungs it finished and the last "
                         "one with its dims (the rest of a timeout is lost when its worker is "
                         "killed); the logs of proven classes are removed -- r3.10e, the "
                         "default since r3.10f; --no-progress-logs: no logs, solves quiet")
    ap.add_argument("--handover", default=None, metavar="MODULE:FUNCTION",
                    help="draft: solve(handover=) -- a hook asked before a rung's order-2 search "
                         "while order 2 is short, and before its order-3 search once order 2 is "
                         "complete, if the search has --handover-unknowns or more unknowns; when "
                         "it returns a dict the ladder stops (record: handover) and another "
                         "method takes the class from its record (with --partial-records it "
                         "keeps the operators found).  Imported by name in each worker")
    ap.add_argument("--handover-unknowns", type=int, default=None,
                    help="with --handover: the search size, in unknowns of the order searched "
                         "next, from which the hook is asked (solve's default 6000; 0: before "
                         "every search)")
    ap.add_argument("--partial-records", action=argparse.BooleanOptionalAction, default=None,
                    help="r3.11.37; on by default since r3.11.79: after every rung that found "
                         "operators the worker saves them (progress/ID.ckpt.json), and a timeout, "
                         "crash or error record keeps them -- a later run can start from it -- "
                         "and a proof the rank bound gave before the fill "
                         "(recorded proven, short); needs the progress logs (the default). "
                         "--no-partial-records turns it off")
    a = ap.parse_args()
    try:
        retry_statuses(a.retry)
    except ValueError as e:
        ap.error(str(e))
    shard = None
    if a.shard:
        i, N = (int(x) for x in a.shard.split("/"))
        if not 0 <= i < N:
            ap.error("--shard i/N needs 0 <= i < N")
        shard = (i, N)
    opts = dict(method=a.method, rows=a.rows, geometry=a.geometry, box_max=a.box_max,
                k_max=a.k_max,
                macaulay=(False if a.macaulay == "off" else a.macaulay), fill_box=a.fill_box, goal=a.goal,
                lattice=(() if (a.lattice or "").lower() == "none" else
                         tuple((b.strip(), int(k)) for b, k in (x.split(":") for x in a.lattice.split(","))) if a.lattice else None),
                lattice_max=a.lattice_max, lattice_step=a.lattice_step,
                max_unknowns=a.max_unknowns, chart=a.chart, ladder=a.ladder,
                ladder_growth=a.ladder_growth, last_resort=a.last_resort, certify=a.certify,
                graver_order=a.graver_order, lattice_growth=a.lattice_growth, cz_seed=a.cz_seed,
                mum_chart=a.mum_chart, novelty_first=a.novelty_first,
                graver_source=a.graver_source, graver_radius=a.graver_radius,
                graver_whole=a.graver_whole, lattice_base=a.lattice_base,
                graver_whole_order3=a.graver_whole_order3, confirm=a.confirm, incremental=a.incremental,
                incremental_step=a.incremental_step, incremental_mb=a.incremental_mb,
                progress_logs=a.progress_logs, chart_hop=a.chart_hop,
                chart_fallback=a.chart_fallback, census_max_points=a.census_max_points,
                census_max_nodes=a.census_max_nodes, macaulay_max=a.macaulay_max,
                macaulay_degree=a.macaulay_degree)
    if a.partial_records is not False:       # r3.11.37; the default since r3.11.79
        opts["partial_records"] = True
    if a.handover is not None:               # recorded only when asked for
        handover_hook(a.handover)            # fails here, before any worker starts, if wrong
        opts["handover"] = a.handover
        if a.handover_unknowns is not None:
            opts["handover_unknowns"] = a.handover_unknowns
    if a.cert_expand is not None:            # r3.11.22: recorded only when asked for
        opts["cert_expand"] = a.cert_expand
    only = None
    if a.only:
        if a.only.startswith("@"):
            only = [ln.split("#")[0].strip() for ln in Path(a.only[1:]).read_text().splitlines()]
        else:
            only = [x.strip() for x in a.only.split(",")]
        only = [x for x in only if x]
        if not only:
            ap.error("--only names no class")

    _common.stop_on_signals()                       # kill or a closed terminal: as Ctrl-C
    try:
        run(a.n, cores=a.cores, timeout=a.timeout, data_dir=a.data, out_dir=a.out,
            retry=a.retry, rerun=a.rerun, only=only, limit=a.limit, order=a.order, shard=shard,
            max_tasks=a.max_tasks, classes_file=a.classes, opts=opts)
    except KeyboardInterrupt:
        sys.exit(130)
    except FileNotFoundError as e:
        sys.exit(f"h11 = {a.n}: {e}")
    except RuntimeError as e:                       # e.g. the workers cannot import the modules
        sys.exit(f"h11 = {a.n}: {e}")


if __name__ == "__main__":
    main()
