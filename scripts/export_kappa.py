"""export_kappa.py -- kappa (and c2) from CYTools in each record's own MUM chart, with checks.

    python export_kappa.py LEDGER.jsonl [LEDGER2.jsonl ...] --ids 1af4f07ad706,a2514800486f --out kappa.jsonl
    python export_kappa.py ../outputs/h11_5/records.jsonl --sample 30 --out ../outputs/kappa5_sample.jsonl
    python export_kappa.py --selftest          (no CYTools: the checks on toricpf's built-in models)

For each class (its latest record), the representative polytope is rebuilt exactly as
generate_pf.py's solve(points=...) builds it: Polytope(vertices).triangulate().cy().  kappa is
toricpf's own cytools_kappa(cy, record["charges"]) -- the numbers J_a.J_b.J_c in the basis J_a dual
to the chart's rows (origin column first), the same call solve() makes when it stores
setup["kappa"].  Nothing is written to the ledger; the env is only read.

Checks, all recorded (a class passes when every check that applies passes):
  * columns: the chart's rows lie in the row space of CYTools' charge matrix (same columns);
  * ops: Griffiths transversality at the MUM point, against the record's own basis -- every
    order-2 operator's z^0 symbol annihilates kappa (sum_b c_b kappa_{b+e_k} = 0 for all k) and
    every order-3 operator's z^0 symbol is apolar to it (sum_b c_b kappa_b = 0);
  * c3: c3(kappa) (toricpf.c3_from_kappa) against the record's c3_kappa when it has one;
  * c2 (diagnostic only): chi(O(J_a)) = kappa_aaa / 6 + c2.J_a / 12 is an integer, assuming
    second_chern_class(in_basis=True) gives c2.D for the basis divisors.
If the default triangulation fails the ops check (another phase), up to --max-triangulations
fine regular star triangulations are tried; the first kappa that passes is kept and named.

Output: one JSON line per class: glsm_id, h11, polytope index, triangulation, kappa as
[[a, b, c, "value"], ...] (0-based, a <= b <= c, nonzero entries), c2 (chart basis, or null),
checks, seconds.  Run it from main's scripts/ (it imports toricpf from ../src like the others).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


# ------------------------------------------------------------------ checks without CYTools

def kappa_tensor(kappa):
    """{sorted (a, b, c): Fraction} from any {(a, b, c): value}."""
    return {tuple(sorted(int(x) for x in k)): Fraction(v) for k, v in dict(kappa).items()}


def ops_check(basis_terms, kappa, h):
    """(checked, failed, vacuous): the z^0 symbols of the record's operators against kappa."""
    K = kappa_tensor(kappa)

    def k_of(beta):                         # tensor entry kappa_ijk for a cubic exponent beta
        idx = tuple(sorted(i for i, e in enumerate(beta) for _ in range(e)))
        return K.get(idx, Fraction(0))
    checked = failed = vacuous = 0
    for op in basis_terms or []:
        terms = [(tuple(a), tuple(b), Fraction(c)) for a, b, c in op]
        k = max(sum(b) for _, b, _ in terms)
        sym0 = {b: c for a, b, c in terms if sum(b) == k and not any(a)}
        if k not in (2, 3):
            continue
        if not sym0:
            vacuous += 1
            continue
        checked += 1
        if k == 2:
            ok = all(sum(c * k_of(tuple(x + (i == e) for i, x in enumerate(b))) for b, c in sym0.items()) == 0
                     for e in range(h))
        else:
            ok = sum(c * k_of(b) for b, c in sym0.items()) == 0
        failed += not ok
    return checked, failed, vacuous


def chi_check(kappa, c2_chart, h):
    """[(kappa_aaa / 6 + c2.J_a / 12) is an integer, for each a] or None."""
    if c2_chart is None:
        return None
    K = kappa_tensor(kappa)
    return [(K.get((a, a, a), Fraction(0)) / 6 + Fraction(c2_chart[a]) / 12).denominator == 1 for a in range(h)]


def rowspace_contains(Q, rows):
    """Every row of `rows` is a rational combination of the rows of Q (same columns)."""
    from toricpf.linalg import rank_q
    base = rank_q([list(r) for r in Q])
    return all(rank_q([list(q) for q in Q] + [list(r)]) == base for r in rows)


# ------------------------------------------------------------------ CYTools part

def _cy_of(t):
    return t.cy() if hasattr(t, "cy") else t.get_cy()


def c2_in_chart(cy, charges):
    """c2.J_a in the basis dual to the chart, or None (API differences are not fatal)."""
    try:
        c2b = [Fraction(int(round(float(x)))) for x in cy.second_chern_class(in_basis=True)]
        cols = [int(i) for i in cy.divisor_basis()]
        h = len(charges)
        X = [[Fraction(charges[a][c]) for c in cols] for a in range(h)]
        # J_a = sum_b (X^{-T})_{ab} D_{b_b}  (as in toricpf.ideal.kappa_in_chart)
        from toricpf.linalg import inv_q
        XinvT = [list(r) for r in zip(*inv_q(X))]
        return [sum(XinvT[a][b] * c2b[b] for b in range(h)) for a in range(h)]
    except Exception:                              # noqa: BLE001
        return None


def one_class(rec, max_tri, rng):
    from cytools import Polytope
    from toricpf.ideal import c3_from_kappa, cytools_data, cytools_kappa
    t0 = time.time()
    h = int(rec["h11"])
    out = {"glsm_id": rec["glsm_id"], "h11": h, "status": rec.get("status")}
    if rec.get("kind", "points") != "points" or not rec.get("polytopes"):
        out["error"] = f"kind {rec.get('kind')!r}: no polytope to rebuild"
        return out
    rep = rec.get("representative")
    poly = next((p for p in rec["polytopes"] if p.get("index") == rep), rec["polytopes"][0])
    out["polytope_index"] = poly.get("index")
    charges = [[int(x) for x in r] for r in rec["charges"]]
    p = Polytope([[int(x) for x in v] for v in poly["vertices"]])
    if not p.is_favorable(lattice="N"):
        out["error"] = "not favorable"
        return out

    def attempt(t, label):
        cy = _cy_of(t)
        Q, _ = cytools_data(cy, cap=True)
        res = {"triangulation": label, "columns_ok": rowspace_contains(Q, charges)}
        if not res["columns_ok"]:
            return res, None
        kap = cytools_kappa(cy, charges)
        if kap is None:
            res["error"] = "cytools_kappa returned None (CYTools API)"
            return res, None
        res["ops_checked"], res["ops_failed"], res["ops_vacuous"] = ops_check(rec.get("basis_terms"), kap, h)
        c3 = c3_from_kappa(kap, h)["c3(kappa)"]
        res["c3_kappa"] = c3
        res["c3_kappa_ledger"] = rec.get("c3_kappa")
        res["c3_ok"] = rec.get("c3_kappa") is None or rec.get("c3_kappa") == c3
        c2 = c2_in_chart(cy, charges)
        res["c2_integrality"] = chi_check(kap, c2, h)
        res["passed"] = bool(res["columns_ok"] and res["ops_checked"] and not res["ops_failed"] and res["c3_ok"])
        return res, (kap, c2)

    res, data = attempt(p.triangulate(), "default")
    tried = [res]
    if not res.get("passed") and max_tri > 0:
        try:
            ts = p.all_triangulations(only_fine=True, only_regular=True, only_star=True, as_list=True)
        except Exception:                                    # noqa: BLE001
            ts = []
        seen = set()
        for k, t in enumerate(ts[:max_tri]):
            r2, d2 = attempt(t, f"all_triangulations[{k}]")
            key = None if d2 is None else tuple(sorted((a, str(v)) for a, v in d2[0].items()))
            if key in seen:
                continue
            seen.add(key)
            tried.append(r2)
            if r2.get("passed"):
                res, data = r2, d2
                break
    out["checks"] = res
    out["tried"] = len(tried)
    if data is not None:
        kap, c2 = data
        out["kappa"] = [[a, b, c, str(v)] for (a, b, c), v in sorted(kappa_tensor(kap).items()) if v]
        out["c2"] = None if c2 is None else [str(x) for x in c2]
    out["seconds"] = round(time.time() - t0, 2)
    return out


# ------------------------------------------------------------------ the self-test (no CYTools)

SELFTEST_MODELS = {      # charges (origin column first) and kappa (1-based), as in item 12's models
    "octic": ([[-4, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, -2]], {(1, 1, 1): 8, (1, 1, 2): 4}),
    "p1p1p2": ([[-2, 1, 1, 0, 0, 0, 0, 0], [-2, 0, 0, 1, 1, 0, 0, 0], [-3, 0, 0, 0, 0, 1, 1, 1]],
               {(1, 2, 3): 3, (1, 3, 3): 2, (2, 3, 3): 2}),
    "tetraquadric": ([[-2] + [1 if j // 2 == a else 0 for j in range(8)] for a in range(4)],
                     {(a, b, c): 2 for a in range(1, 5) for b in range(a + 1, 5) for c in range(b + 1, 5)}),
    "dp2p1p1": ([[-1, -1, 1, 0, 0, 1, 0, 0, 0, 0], [-1, 1, -1, 1, 0, 0, 0, 0, 0, 0],
                 [-1, 0, 1, -1, 1, 0, 0, 0, 0, 0], [-2, 0, 0, 0, 0, 0, 1, 1, 0, 0],
                 [-2, 0, 0, 0, 0, 0, 0, 0, 1, 1]],
                {(2, 2, 4): 2, (1, 2, 4): 2, (1, 3, 4): 2, (2, 3, 4): 2, (2, 2, 5): 2, (1, 2, 5): 2,
                 (1, 3, 5): 2, (2, 3, 5): 2, (1, 4, 5): 2, (2, 4, 5): 3, (3, 4, 5): 2}),
}


def selftest():
    """No CYTools: the ops check on toricpf's bases of four models with the right kappa and with
    kappa_111 + 1, the chi check on the quintic (c2.H = 50), the row-space check."""
    from toricpf.driver import solve
    ok = True
    for name, (Q, kap1) in SELFTEST_MODELS.items():
        h = len(Q)
        I = solve(charges=Q, mori_rays=Q, verbose=False)
        basis = [[(list(a), list(b), str(c)) for (a, b), c in g.terms.items()] for g in I.setup["cz"]["basis"]]
        kap = {tuple(x - 1 for x in k): v for k, v in kap1.items()}
        good = ops_check(basis, kap, h)
        bad_k = dict(kap)
        bad_k[(0, 0, 0)] = bad_k.get((0, 0, 0), 0) + 1
        bad = ops_check(basis, bad_k, h)
        print(f"{name}: right kappa (checked, failed, vacuous) = {good}; kappa_111 + 1: {bad}")
        ok &= good[1] == 0 and good[0] > 0 and bad[1] > 0
    chi = chi_check({(0, 0, 0): 5}, [50], 1), chi_check({(0, 0, 0): 5}, [49], 1)
    rs = rowspace_contains([[1, 0, -1], [0, 1, -1]], [[1, 1, -2]]), rowspace_contains([[1, 0, -1], [0, 1, -1]], [[1, 0, 0]])
    print("quintic chi check (c2.H 50, 49):", chi, " row-space check:", rs)
    ok &= chi == ([True], [False]) and rs == (True, False)
    print("SELFTEST", "PASSED" if ok else "FAILED")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ledgers", nargs="*")
    ap.add_argument("--ids", default="", help="comma-separated glsm_ids (default: all, or --sample)")
    ap.add_argument("--sample", type=int, default=0, help="a random sample of this many proven classes")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-triangulations", type=int, default=50)
    ap.add_argument("--out", default="kappa.jsonl")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    from _common import last_records
    recs = last_records(a.ledgers)
    ids = [x for x in a.ids.split(",") if x]
    rng = random.Random(a.seed)
    if ids:
        todo = [recs[g] for g in ids if g in recs]
        missing = [g for g in ids if g not in recs]
        if missing:
            print("not in the ledgers:", " ".join(missing))
    elif a.sample:
        pool = sorted(g for g, r in recs.items() if r.get("status") == "proven")
        todo = [recs[g] for g in rng.sample(pool, min(a.sample, len(pool)))]
    else:
        todo = [recs[g] for g in sorted(recs)]
    done = set()
    if Path(a.out).exists():
        done = {json.loads(l)["glsm_id"] for l in open(a.out) if l.strip()}
    n_pass = 0
    with open(a.out, "a") as f:
        for r in todo:
            if r["glsm_id"] in done:
                continue
            try:
                o = one_class(r, a.max_triangulations, rng)
            except Exception as e:                           # noqa: BLE001 -- recorded
                o = {"glsm_id": r["glsm_id"], "error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(o) + "\n")
            f.flush()
            ch = o.get("checks") or {}
            n_pass += bool(ch.get("passed"))
            print(o["glsm_id"], "passed" if ch.get("passed") else ("ERROR " + o.get("error", "") if o.get("error")
                  else f"FAILED {ch}"), o.get("seconds", ""), flush=True)
    print(f"{n_pass} of {len(todo)} passed; written to {a.out}")


if __name__ == "__main__":
    main()
