"""verify_records.py -- re-prove proven records from their own lines (r3.11.77).

    python verify_records.py ../outputs/h11_5 --cores 4
    python verify_records.py ../outputs/h11_5 --sample 50
    python verify_records.py ../outputs/h11_3/records.jsonl --only 0f3e,1a2b

Each class's current record (the newest over the folder's records*.jsonl) that says "proven" is
checked from `charges`, `negative` and `basis_terms` alone -- nothing the run that wrote it
computed is used:
1. every listed operator is certified again, with toricpf's own certificate (certify_fast with
   the Fourier-Motzkin geometry, so no step rests on Normaliz). This half re-runs the code that
   certified the operators during the scan; it does not re-implement it;
2. the C(z)-dimensions of S_k for k = 2, 3 (and the higher orders the record has) are computed
   from the listed operators at two random points modulo two primes, both chosen afresh, by this
   script's own code. That code (theta-multiples, evaluation, ranks mod p) shares nothing with
   toricpf's CzBasis. So does the rank bound of Theorem 'rank' it computes: this half is
   independent of toricpf;
3. the verdict is "proven" when every certificate passes and either the filtration is filled
   (each S_k at Theorem 'cz''s target: Corollary 'cz') or the rank bound is 2h+2.

A point can only make S_k smaller and the rank bound larger, so a bad point can lose a proof here
but never make one. A dimension above its target, or a bound below 2h+2, can only come from a
false operator (or from the theorems' hypotheses failing), so it is reported as a failure, and so
is a proven record that holds no operators or no charges (nothing to re-prove).

One JSON line per class goes to --out (default: verify_records.jsonl in the ledger's folder,
which no ledger reader takes for a ledger); since 1.0.0rc3 it names the record it verified
(`record_finished_ts`, the record's finished_ts). A rerun skips the classes whose current record
is already verified there (--rerun does them again); a class whose current record is newer than
its line (merge_ledgers.py brought in a record from a retry or from another tool) is verified
again. results_table.py counts a proven record as re-proven only by a line naming it. At the
end comes a summary; the exit status is 1 if a record fails, 0 if all agree.
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import cz_target, last_records  # noqa: E402

PRIMES = ((1 << 89) - 1, (1 << 107) - 1)       # Mersenne primes, not the package's 2^61 - 1
_PF = {}


# ---- this script's own algebra: operators as {(a, b): int}, a the z-exponent, b the theta one

def theta_times(op, i):
    """theta_i op: theta_i z^a theta^b = z^a (theta^(b + e_i) + a_i theta^b)."""
    out = {}
    for (a, b), c in op.items():
        b1 = b[:i] + (b[i] + 1,) + b[i + 1:]
        out[(a, b1)] = out.get((a, b1), 0) + c
        if a[i]:
            out[(a, b)] = out.get((a, b), 0) + c * a[i]
    return {k: v for k, v in out.items() if v}


def order(op):
    return max(sum(b) for _, b in op)


def at_point(op, z, p):
    """The coefficients of op at z modulo p, by theta-monomial."""
    v = {}
    for (a, b), c in op.items():
        t = c % p
        for zi, ai in zip(z, a):
            if ai:
                t = t * pow(zi, ai, p) % p
        v[b] = (v.get(b, 0) + t) % p
    return {b: x for b, x in v.items() if x}


def rank_mod(rows, p):
    """The rank modulo p of rows given as {column: value}."""
    piv = {}
    for row in rows:
        r = dict(row)
        while r:
            m = max(r)
            if m not in piv:
                inv = pow(r[m], p - 2, p)
                piv[m] = {k: v * inv % p for k, v in r.items()}
                break
            c, pr = r[m], piv[m]
            for k, v in pr.items():
                r[k] = (r.get(k, 0) - c * v) % p
            r = {k: v for k, v in r.items() if v}
    return len(piv)


def dims_and_bound(ops, h, kmax, K_max, z, p):
    """({k: dim S_k at z mod p} for 2 <= k <= kmax, the rank bound of Theorem 'rank' at z, or
    None if the symbol condition fails through K_max).  The theta-multiples are made level by
    level (order + |d|), only as far as a K needs them: a filled filtration closes at K = 3."""
    levels = {}                                  # order + |d| -> values at z of the theta^d g
    fronts = []                                  # per operator: [level, {d: theta^d g}]
    for g in ops:
        fronts.append([order(g), {(0,) * h: g}])
        levels.setdefault(order(g), []).append(at_point(g, z, p))

    def grow(top):
        for f in fronts:
            while f[0] < top:
                nxt = {}
                for d, m in f[1].items():
                    for i in range(h):
                        d1 = d[:i] + (d[i] + 1,) + d[i + 1:]
                        if d1 not in nxt:
                            nxt[d1] = theta_times(m, i)
                f[0], f[1] = f[0] + 1, nxt
                levels.setdefault(f[0], []).extend(at_point(m, z, p) for m in nxt.values())

    def upto(k):
        grow(k)
        return [v for o, vs in levels.items() if o <= k for v in vs]

    dims = {k: rank_mod(upto(k), p) for k in range(2, kmax + 1)}
    best = None
    for K in range(2, K_max + 1):
        grow(K + 1)
        sym = [{b: c for b, c in v.items() if sum(b) == K + 1} for v in levels.get(K + 1, ())]
        if rank_mod(sym, p) == comb(K + h, h - 1):
            b = comb(K + h, h) - rank_mod(upto(K), p)
            best = b if best is None else min(best, b)
            if best <= 2 * h + 2:
                break
    return dims, best


# ---- one class

def _init():
    """A worker's setup: toricpf's certificate with the Fourier-Motzkin geometry."""
    from _common import import_pf
    pf, _, mm = import_pf()
    mm.set_geometry("fm")
    _PF.update(pf=pf, mm=mm)


def verify(rec: dict, seed: int = 20261110, K_max: int = 6, certify: bool = True) -> dict:
    t0 = time.perf_counter()
    if not rec.get("basis_terms") or not rec.get("charges"):    # nothing to re-prove: a failure
        return {"glsm_id": rec.get("glsm_id"), "h11": rec.get("h11"),
                "record_finished_ts": rec.get("finished_ts"), "verdict": "not proven",
                "agrees": False, "seconds": 0.0,
                "record": {k: rec.get(k) for k in ("status", "route", "rank_bound", "dims", "filled")},
                "problems": ["the record holds no operators or no charges: nothing to re-prove"]}
    if not _PF:
        _init()
    pf, mm = _PF["pf"], _PF["mm"]
    charges = [[int(x) for x in r] for r in rec["charges"]]
    negative = tuple(int(e) for e in (rec.get("negative") or (0,)))
    h = len(charges)
    ops = [{(tuple(int(x) for x in a), tuple(int(x) for x in b)): int(c) for a, b, c in terms}
           for terms in rec["basis_terms"]]
    out = {"glsm_id": rec["glsm_id"], "h11": rec.get("h11"),
           "record_finished_ts": rec.get("finished_ts"), "n_basis": len(ops),
           "record": {k: rec.get(k) for k in ("status", "route", "rank_bound", "dims", "filled")}}
    failed = []
    if certify:
        for i, op in enumerate(ops):
            if not mm.certify_fast(pf.PFOperator(op, h=h), charges, negative=negative).ok:
                failed.append(i)
    out["certified"] = None if not certify else len(ops) - len(failed)
    out["failed"] = failed
    # at h = 1 the filtration is filled at order 4 (1.0.0rc1: with kmax 3 a record
    # holding only an order-5 annihilator, and no dims entry for order 4, was confirmed)
    kmax = max([4 if h == 1 else 3] + [order(g) for g in ops if order(g) <= 4]
               + [int(k) for k in (rec.get("dims") or {})])
    rng = random.Random(f"{seed}:{rec['glsm_id']}")
    best_dims, bound = {}, None
    for p in PRIMES:
        z = [rng.randrange(2, p - 1) for _ in range(h)]
        d, b = dims_and_bound(ops, h, kmax, K_max, z, p)
        best_dims = {k: max(v, best_dims.get(k, 0)) for k, v in d.items()}
        bound = b if bound is None else (bound if b is None else min(bound, b))
    out["dims"] = {str(k): [v, cz_target(h, k)] for k, v in sorted(best_dims.items())}
    out["rank_bound"] = bound
    over = [k for k, v in best_dims.items() if v > cz_target(h, k)]
    low = bound is not None and bound < 2 * h + 2
    filled = all(v == cz_target(h, k) for k, v in best_dims.items() if k <= 3 or h == 1)
    out["filled"] = filled
    out["problems"] = ([f"{len(failed)} operators fail their certificate"] if failed else []) \
        + [f"S_{k} above the target of Theorem 'cz'" for k in over] \
        + ([f"rank bound {bound} < 2h+2 = {2 * h + 2}"] if low else [])
    proven = not failed and not over and not low and (filled or bound == 2 * h + 2)
    out["verdict"] = "proven" if proven else "not proven"
    out["agrees"] = proven == (rec.get("status") == "proven")
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def _job(rec, seed, K_max, certify):
    try:
        return verify(rec, seed=seed, K_max=K_max, certify=certify)
    except Exception as e:                       # noqa: BLE001 -- reported as a failure
        return {"glsm_id": rec.get("glsm_id"), "h11": rec.get("h11"),
                "record_finished_ts": rec.get("finished_ts"), "verdict": "error",
                "agrees": False, "error": f"{type(e).__name__}: {e}"[:500]}


def _same_record(line: dict, rec: dict) -> bool:
    """1.0.0rc3: whether a line of --out verified this very record (its finished_ts), not an
    earlier record of the class (a record merged in later from a retry or from another tool);
    a line written before 1.0.0rc3 names no record, and counts for none."""
    return "record_finished_ts" in line and line["record_finished_ts"] == rec.get("finished_ts")


def select(path, only=None, sample=None, seed=0) -> list:
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("records*.jsonl"))
    recs = [r for r in last_records(files).values() if r.get("status") == "proven"]
    if only:
        recs = [r for r in recs if any(r["glsm_id"].startswith(x) for x in only)]
    recs.sort(key=lambda r: r["glsm_id"])
    if sample and sample < len(recs):
        recs = sorted(random.Random(seed).sample(recs, sample), key=lambda r: r["glsm_id"])
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ledger", help="an h11 folder (its records*.jsonl) or one ledger file")
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--only", help="a comma list of glsm_id prefixes")
    ap.add_argument("--sample", type=int, help="a random sample of this many classes")
    ap.add_argument("--seed", type=int, default=20261110, help="the points' and the sample's seed")
    ap.add_argument("--k-max", type=int, default=6, help="the rank bound's largest K")
    ap.add_argument("--no-certify", action="store_true", help="dims and rank bound only")
    ap.add_argument("--out", help="default: verify_records.jsonl in the ledger's folder")
    ap.add_argument("--rerun", action="store_true", help="also the classes already in --out")
    a = ap.parse_args(argv)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")
    led = Path(a.ledger)
    out = Path(a.out) if a.out else (led if led.is_dir() else led.parent) / "verify_records.jsonl"
    recs = select(led, [x.strip() for x in a.only.split(",")] if a.only else None, a.sample,
                  a.seed)
    current = {r["glsm_id"]: r for r in recs}
    done = {}
    if out.exists() and not a.rerun:
        for line in out.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[r.get("glsm_id")] = r
    done = {g: v for g, v in done.items() if g in current and _same_record(v, current[g])}
    todo = [r for r in recs if r["glsm_id"] not in done]
    print(f"{len(recs)} proven records selected; {len(recs) - len(todo)} already in {out}; "
          f"{len(todo)} to verify on {a.cores} process{'es' if a.cores > 1 else ''}", flush=True)
    results, t0 = [done[r["glsm_id"]] for r in recs if r["glsm_id"] in done], time.time()
    with open(out, "a") as fh:
        def keep(res):
            results.append(res)
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            n = len(results)
            if res.get("problems") or not res.get("agrees") or n % 100 == 0 or n == len(recs):
                print(f"[{n}/{len(recs)}] {res['glsm_id']} {res['verdict']}"
                      + ("" if res.get("agrees") else "  DISAGREES WITH THE RECORD")
                      + "".join(f"; {x}" for x in res.get("problems") or ())
                      + (f"; {res['error']}" if res.get("error") else "")
                      + f"  [{time.time() - t0:.0f}s]", flush=True)
        if a.cores > 1 and len(todo) > 1:
            import multiprocessing as mp
            with ProcessPoolExecutor(a.cores, mp_context=mp.get_context("spawn"),
                                     initializer=_init) as ex:
                futs = [ex.submit(_job, r, a.seed, a.k_max, not a.no_certify) for r in todo]
                for f in as_completed(futs):
                    keep(f.result())
        else:
            for r in todo:
                keep(_job(r, a.seed, a.k_max, not a.no_certify))
    bad = [r for r in results if not r.get("agrees") or r.get("problems")]
    secs = sum(float(r.get("seconds") or 0) for r in results)
    print(f"{len(results)} records verified: {sum(1 for r in results if r.get('verdict') == 'proven')}"
          f" proven again, {len(bad)} failing or disagreeing; {secs / 3600:.2f} h of work -> {out}")
    for r in bad:
        print(f"  FAIL {r['glsm_id']}: {r.get('verdict')}; "
              + "; ".join(r.get("problems") or [r.get("error") or "disagrees with the record"]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
