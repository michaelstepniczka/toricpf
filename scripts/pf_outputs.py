"""pf_outputs.py -- the ledgers of generate_pf.py as pandas tables and as text.

    python pf_outputs.py 4            # outputs/h11_4/{glsms,polytopes,operators}.parquet
                                      #   (CSV without pyarrow) and outputs/h11_4/pf_h11_4.txt
    python pf_outputs.py 1 5          # h11 = 1..5

    from pf_outputs import load, to_operator
    T = load(4)                       # {"glsms": df, "polytopes": df, "operators": df}
    T = load()                        # every h11 under outputs/, concatenated
    ops = load(4, "operators")        # one table
    L = to_operator(ops.terms[0])     # back to a PFOperator (needs the PF modules)

THREE TABLES, joined on glsm_id (the source of truth stays the JSON-lines ledger):
  glsms      one row per GLSM class: h11, glsm_id, status, proven, filled (every order of
             the C(z)-basis at its target; False = "short": proven by the rank route with
             low-order generators not exhibited), first_K (the K at which they enter S_K),
             route, rank_bound, c3, closing_rung, proven_rung, goal, last_resort (the order-3
             escalation: run, skipped, or empty), ladder_order (fixed / cost), certify
             (basis / all) with n_certified and n_uncertified (operators found but not
             certified, being C(z)-combinations of certified ones), confirm_mismatch (the
             rank certificate on a filled filtration that did not give 2h+2 at the random
             point; empty = as expected), fingerprint (canonical for the C(z)-span of the
             basis -- the ideal, when proven -- whatever the presentation), n_basis, orders, n_polytopes, polytopes (their indices in data/polys{n}),
             representative, glsm (canonical charge matrix), charges (the MUM chart the
             operators are written in, origin column first), negative, n_charts, mori_cone,
             dims, seconds, finished, git, pf_ideal (version), markov (the 4ti2 the solve
             could see, empty if none), error, provenance (1.0.0rc3, _common.provenance: the
             run that wrote the record -- "default", generate_pf.py with its default options;
             "options", with other options; "outside", a tool outside this package, such as
             the development package's targeted solves)
  polytopes  one row per polytope of data/polys{n}: h11, index, h21, vertices, favorable,
             lattice_index, glsm_id (empty when not favorable), representative (the one
             polytope of its class that was solved), status of its class
  operators  one row per operator of a C(z)-basis: h11, glsm_id, op (1, 2, ...), order,
             z_degree, n_terms, operator (readable, z to the left of theta), terms (exact:
             [[z-exponent, theta-exponent, "coefficient"], ...])
Matrices and lists are stored as JSON strings, so CSV and Parquet hold the same thing and big
integers survive; load(..., parse=True) (the default) turns them back into lists.  Parquet needs
pyarrow or fastparquet; without one the tables are CSV.  load() rebuilds from the ledgers
whenever they are newer than the tables, so it never returns stale data.

THE TEXT VIEW pf_h11_{n}.txt, one block per class:
  GLSM 3f2a9c1b0d4e  h11=4  proven (filtration)  rank 10  6 operators, orders [2, 2, ...]  12.3 s
    glsm       [[...], ...]            canonical charge matrix (the class's name)
    chart      [[...], ...]            the rows l^(a) of the operators' coordinates z_a
    polytopes  2: #17 h21=52 [[1, 0, 0, 0], ...]; #203 h21=40 [...]
    op 1       (order 2, z-degree 1, 12 terms)  θ0^2 - z0*(...)
The GLSM line ends with "(other options)" or "(found by a tool outside toricpf)" when the
record is not from a default run (its provenance).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _common import OUTPUTS, atomic_write, last_records, provenance, stop_on_signals

TABLES = ("glsms", "polytopes", "operators")
JSON_COLUMNS = {"glsms": ("orders", "polytopes", "glsm", "charges", "negative", "dims", "first_K"),
                "polytopes": ("vertices",),
                "operators": ("terms",)}


# ---------------------------------------------------------------- records

def h11_values(out_dir=OUTPUTS) -> list:
    return sorted(int(p.name[4:]) for p in Path(out_dir).glob("h11_*")
                  if p.name[4:].isdigit() and any(p.glob("records*.jsonl")))


def ledgers(n: int, out_dir=OUTPUTS) -> list:
    return sorted((Path(out_dir) / f"h11_{n}").glob("records*.jsonl"))


def records(n: int, out_dir=OUTPUTS) -> list:
    """The most recent record of every class of h11 = n (every ledger, shards included)."""
    last = last_records(ledgers(n, out_dir))
    return sorted(last.values(), key=lambda r: (len((r.get("glsm") or [[]])[0]), r["glsm_id"]))


def _js(x):
    return None if x is None else json.dumps(x, separators=(",", ":"))


def _order(terms):
    return max((sum(b) for _, b, _ in terms), default=-1)


def _zdeg(terms):
    return max((sum(a) for a, _, _ in terms), default=-1)


# ---------------------------------------------------------------- tables

def tables(n: int, out_dir=OUTPUTS) -> dict:
    """{"glsms", "polytopes", "operators"}: pandas DataFrames for h11 = n, straight from the
    ledgers (and glsm_classes.json, for the polytopes that are not favorable)."""
    import pandas as pd
    recs = records(n, out_dir)
    g_rows, o_rows, p_rows = [], [], {}
    for r in recs:
        env = r.get("environment") or {}
        g_rows.append({
            "h11": n, "glsm_id": r["glsm_id"], "status": r.get("status"),
            "proven": r.get("proven"), "filled": r.get("filled"), "route": r.get("route"),
            "closing_rung": r.get("closing_rung"), "proven_rung": r.get("proven_rung"), "goal": r.get("goal"),
            "seeds_needed": _js(r.get("seeds_needed")) if r.get("seeds_needed") else None,
            "capped": _js(r.get("capped")) if r.get("capped") else None,
            "last_resort": r.get("last_resort"), "ladder_order": r.get("ladder_order"),
            "certify": r.get("certify"), "n_certified": r.get("n_certified"),
            "n_uncertified": r.get("n_uncertified"), "confirm_mismatch": r.get("confirm_mismatch"),
            "fingerprint": r.get("fingerprint"),
            "first_K": _js(r.get("first_K")) if r.get("first_K") else None,
            "rank_bound": r.get("rank_bound"), "c3": r.get("c3"), "c3_kappa": r.get("c3_kappa"),
            "n_basis": r.get("n_basis"),
            "orders": _js(r.get("orders")), "n_polytopes": len(r.get("polytopes") or ()),
            "polytopes": _js([p["index"] for p in r.get("polytopes") or ()]),
            "representative": r.get("representative"), "glsm": _js(r.get("glsm")),
            "charges": _js(r.get("charges")), "negative": _js(r.get("negative")),
            "n_charts": r.get("n_charts"), "mori_cone": r.get("mori_cone"),
            "dims": _js(r.get("dims")), "seconds": r.get("seconds"),
            "finished": r.get("finished"), "git": env.get("git"),
            "pf_ideal": env.get("toricpf") or env.get("pf_ideal"),
            "markov": _markov(env),
            "error": r.get("error"), "provenance": provenance(r)})
        for k, terms in enumerate(r.get("basis_terms") or (), 1):
            basis = r.get("basis") or []
            o_rows.append({"h11": n, "glsm_id": r["glsm_id"], "op": k,
                           "order": _order(terms), "z_degree": _zdeg(terms),
                           "n_terms": len(terms),
                           "operator": basis[k - 1] if k <= len(basis) else None,
                           "terms": _js(terms)})
        for p in r.get("polytopes") or ():
            p_rows[p["index"]] = {"h11": n, "index": p["index"], "h21": p.get("h21"),
                                  "vertices": _js(p["vertices"]), "favorable": True,
                                  "lattice_index": p.get("lattice_index"),
                                  "glsm_id": r["glsm_id"],
                                  "representative": p["index"] == r.get("representative"),
                                  "status": r.get("status")}
    cls = Path(out_dir) / f"h11_{n}" / "glsm_classes.json"
    if cls.exists():                                  # every polytope of the file
        C = json.loads(cls.read_text())
        for e in C["classes"]:
            for p in e.get("polytopes", ()):
                q = p_rows.setdefault(p["index"], {
                    "h11": n, "index": p["index"], "h21": p.get("h21"),
                    "vertices": _js(p["vertices"]), "favorable": True,
                    "lattice_index": p.get("lattice_index"), "glsm_id": e["glsm_id"],
                    "representative": p["index"] == e.get("representative"), "status": None})
                if q["h21"] is None:
                    q["h21"] = p.get("h21")
        for i in C.get("nonfavorable", ()):
            p_rows.setdefault(i, {"h11": n, "index": i, "h21": None, "vertices": None,
                                  "favorable": False, "lattice_index": None, "glsm_id": None,
                                  "representative": None, "status": None})
    cols = {"glsms": list(g_rows[0]) if g_rows else ["h11", "glsm_id", "status"],
            "operators": ["h11", "glsm_id", "op", "order", "z_degree", "n_terms", "operator",
                          "terms"],
            "polytopes": ["h11", "index", "h21", "vertices", "favorable", "lattice_index",
                          "glsm_id", "representative", "status"]}
    out = {"glsms": pd.DataFrame(g_rows, columns=cols["glsms"]),
           "polytopes": pd.DataFrame(sorted(p_rows.values(), key=lambda q: q["index"]),
                                     columns=cols["polytopes"]),
           "operators": pd.DataFrame(o_rows, columns=cols["operators"])}
    return _dtypes(out)


_INTS = {"glsms": ("h11", "rank_bound", "c3", "c3_kappa", "n_basis", "n_polytopes", "representative",
                   "n_charts", "n_certified", "n_uncertified", "confirm_mismatch"),
         "polytopes": ("h11", "index", "h21", "lattice_index"),
         "operators": ("h11", "op", "order", "z_degree", "n_terms")}
_BOOLS = {"glsms": ("proven", "filled"), "polytopes": ("favorable", "representative"), "operators": ()}
_STRS = {"glsms": ("glsm_id", "status", "route", "closing_rung", "proven_rung", "goal", "seeds_needed",
                   "capped", "last_resort", "ladder_order", "certify", "fingerprint", "mori_cone", "finished", "git",
                   "pf_ideal", "markov", "error", "provenance"),
         "polytopes": ("glsm_id", "status"),
         "operators": ("glsm_id", "operator")}


def _dtypes(T: dict) -> dict:
    """Integer, boolean and text columns as pandas' nullable Int64 / boolean / string, so that
    a missing value (or a column with none filled in, read back from CSV) keeps the type."""
    for name, df in T.items():
        for cols, dtype in ((_INTS, "Int64"), (_BOOLS, "boolean"), (_STRS, "string")):
            for c in cols.get(name, ()):
                if c in df:
                    df[c] = df[c].astype(dtype)
    return T


def _parquet_engine():
    for name in ("pyarrow", "fastparquet"):
        try:
            __import__(name)
            return name
        except ImportError:
            pass
    return None


def text(n: int, out_dir=OUTPUTS) -> str:
    """The readable view: per class a GLSM line, its matrices, its polytopes, its operators."""
    out = []
    for r in records(n, out_dir):
        head = f"GLSM {r['glsm_id']}  h11={n}  {r.get('status')}"
        if r.get("route"):
            head += f" ({r['route']}{', short' if r.get('filled') is False else ''})"
        if r.get("rank_bound") is not None:
            head += f"  rank {r['rank_bound']}"
        if r.get("n_basis") is not None:
            k = r["n_basis"]
            head += f"  {k} operator{'s' if k != 1 else ''}, orders {r.get('orders')}"
        head += f"  {r.get('seconds', '-')} s"
        how = provenance(r)
        if how != "default":
            head += "  (other options)" if how == "options" else "  (found by a tool outside toricpf)"
        out.append(head)
        if r.get("glsm"):
            out.append(f"  glsm       {json.dumps(r['glsm'])}")
        if r.get("charges"):
            out.append(f"  chart      {json.dumps(r['charges'])}")
        polys = r.get("polytopes") or ()
        if polys:
            out.append(f"  polytopes  {len(polys)}: " + "; ".join(
                f"#{p['index']}" + (f" h21={p['h21']}" if p.get("h21") is not None else "")
                + f" {json.dumps(p['vertices'])}" for p in polys))
        terms = r.get("basis_terms") or ()
        for k, s in enumerate(r.get("basis") or (), 1):
            t = terms[k - 1] if k <= len(terms) else []
            out.append(f"  op {k:<7} (order {_order(t)}, z-degree {_zdeg(t)}, {len(t)} terms)  {s}")
        if r.get("error"):
            out.append(f"  error      {r['error']}")
        out.append("")
    return "\n".join(out)


def export(n: int, out_dir=OUTPUTS, verbose: bool = True) -> list:
    """Write the three tables (Parquet, else CSV) and the text view of h11 = n."""
    d = Path(out_dir) / f"h11_{n}"
    T = tables(n, out_dir)
    engine, written = _parquet_engine(), []
    for name, df in T.items():
        path = d / f"{name}.{'parquet' if engine else 'csv'}"
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        if engine:
            df.to_parquet(tmp, index=False, engine=engine)
        else:
            df.to_csv(tmp, index=False)
        os.replace(tmp, path)
        written.append(path)
    written.append(atomic_write(d / f"pf_h11_{n}.txt", text(n, out_dir)))
    if verbose:
        g = T["glsms"]
        by = g["status"].value_counts().to_dict() if len(g) else {}
        print(f"h11 = {n}: {len(g)} classes {by}, {len(T['operators'])} operators, "
              f"{len(T['polytopes'])} polytopes -> {', '.join(p.name for p in written)}")
    return written


# ---------------------------------------------------------------- loading

def _read(path):
    import pandas as pd
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load(h11=None, table=None, out_dir=OUTPUTS, parse: bool = True):
    """The tables of one h11 (an int), several (a list) or all (None), concatenated.  With
    table="glsms" / "polytopes" / "operators" one DataFrame, else a dict of all three.  Files
    older than the ledgers are rebuilt from the ledgers (in memory)."""
    import pandas as pd
    ns = h11_values(out_dir) if h11 is None else ([h11] if isinstance(h11, int) else list(h11))
    names = [table] if table else list(TABLES)
    parts = {t: [] for t in names}
    for n in ns:
        d = Path(out_dir) / f"h11_{n}"
        newest = max((p.stat().st_mtime for p in ledgers(n, out_dir)), default=0)
        fresh = {}
        for t in names:
            for ext in ("parquet", "csv"):
                p = d / f"{t}.{ext}"
                if p.exists() and p.stat().st_mtime >= newest:
                    fresh[t] = _read(p)
                    break
        if len(fresh) < len(names):
            built = tables(n, out_dir)
            fresh = {t: fresh.get(t, built[t]) for t in names}
        for t in names:
            parts[t].append(fresh[t])
    out = {}
    for t in names:
        df = pd.concat(parts[t], ignore_index=True) if parts[t] else pd.DataFrame()
        if parse:
            for c in JSON_COLUMNS[t]:
                if c in df:
                    df[c] = df[c].map(lambda s: json.loads(s) if isinstance(s, str) else s)
        out[t] = df
    out = _dtypes(out)
    return out[table] if table else out


def _markov(env: dict):
    """Where the Markov basis came from, without a path (records before 1.0.0rc1 named the
    executable): "4ti2" (this environment's), "py4ti2" (the old Python binding), or None (the
    Graver set stood in for it)."""
    t = env.get("4ti2") or {}
    if t.get("markov") is True or t.get("markov_exe"):
        return "4ti2" + (f" {t['version']}" if t.get("version") else "")
    return "py4ti2" if t.get("py4ti2") else None


def to_operator(terms, h=None):
    """A PFOperator from stored terms (a JSON string or the parsed list)."""
    from _common import import_pf
    pf, _, _ = import_pf()
    if isinstance(terms, str):
        terms = json.loads(terms)
    t = {(tuple(a), tuple(b)): int(c) for a, b, c in terms}
    return pf.PFOperator(t, h=h or len(terms[0][0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, nargs="?", help="h11 (default: every h11 with a ledger)")
    ap.add_argument("m", type=int, nargs="?", help="the largest h11 (default: n)")
    ap.add_argument("--out", default=str(OUTPUTS))
    a = ap.parse_args()
    ns = h11_values(a.out) if a.n is None else range(a.n, (a.m or a.n) + 1)
    stop_on_signals()                         # kill or a closed terminal: as Ctrl-C
    try:
        for n in ns:
            if ledgers(n, a.out):
                export(n, a.out)
            else:
                print(f"h11 = {n}: no records yet")
    except KeyboardInterrupt:                 # every file is replaced whole, or not at all
        print("\ninterrupted")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
