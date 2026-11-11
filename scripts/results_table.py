"""results_table.py -- the scans' results in two tables, for the README and the notes.

    python results_table.py 1 5                                  # print the Markdown tables
    python results_table.py 1 5 --readme ../README.md --tex NOTES/pf-ideals/results_table.tex

For each h11 = n..m, from the ledgers under --out (default ../outputs):

1. The results, from each class's current record (the newest, as everywhere else): the GLSM
   classes (glsm_classes.json and the ledger), how many are proven, and by which run
   (_common.provenance): generate_pf.py with its default options ("default run"), with other
   options ("other options"), or a tool outside this package ("other tools"); how many proven
   records verify_records.py has re-proven (its verify_records.jsonl in the h11 folder, a line
   counting for the record it names); of the proven, how many with the filtered basis
   exhibited ("filled") and how many by the rank route with an order short ("short"); the
   classes with c3 > 0 (order-3 generators needed over C(z)); the largest number of basis
   operators; the classes still open.
2. The default run, from each class's newest record made with the default options (any time
   limit): how many classes it covers; how many it proved, and of them how many only with a
   limit above --limit seconds (default 7200: the timeouts retried with a longer limit);
   stopped at the size cap (`capped`), timed out, not proven otherwise, errors; the median,
   90th and 99th percentile and largest seconds of a proven class; the largest peak memory of
   a class.  Records made with other options or by other tools stay out of it.

A record that says "proven" but cannot be trusted (_common.proof_problems) counts as open in
both tables and is named under them.  --readme rewrites the README between the lines
`<!-- results:begin -->` and `<!-- results:end -->`; --tex writes both tables (booktabs),
which the PF-ideal note inputs when it exists; --json the rows.  Reads only.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from _common import OUTPUTS, PROVENANCES, h11_dir, last_records, proof_problems, provenance, read_jsonl

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
LIMIT = 7200.0          # the time limit of the default run's first pass, in seconds
LISTED = 20             # the most classes a list under the tables names, per h11 and kind


def _proven(r: dict) -> bool:
    return r.get("status") == "proven" and not proof_problems(r)


def _pct(xs: list, q: float):
    """The q-quantile of sorted xs by nearest rank (as p90 always was here); None if empty."""
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def _round(x, nd: int = 1):
    return None if x is None else round(float(x), nd)


def _limit(r: dict):
    """The time limit a record ran under: its options' timeout (0, no limit, as infinite);
    None when the record does not say."""
    try:
        t = float((r.get("options") or {})["timeout"])
    except (KeyError, TypeError, ValueError):
        return None
    return t if t > 0 else float("inf")


def verifications(d: Path) -> dict:
    """{glsm_id: the latest line of d/verify_records.jsonl}; {} when there is none."""
    p = d / "verify_records.jsonl"
    return {v.get("glsm_id"): v for v in read_jsonl(p)} if p.exists() else {}


def _verdict(r: dict, v: dict | None):
    """True: verify_records.py re-proved this record; False: its line for this record failed;
    None: no line names this record (not verified, or an earlier record of the class was)."""
    if not v or "record_finished_ts" not in v or v["record_finished_ts"] != r.get("finished_ts"):
        return None
    return v.get("verdict") == "proven" and v.get("agrees") is True and not v.get("problems")


def results_row(n: int, out_dir) -> dict:
    """Table 1 for h11 = n: each class's current record."""
    d = h11_dir(n, out_dir)
    recs = last_records(sorted(d.glob("records*.jsonl")))
    cls = d / "glsm_classes.json"
    ids = set(recs)
    if cls.exists():
        ids |= {e["glsm_id"] for e in json.loads(cls.read_text())["classes"]}
    proven = {g: r for g, r in recs.items() if _proven(r)}
    by = {p: sorted(g for g, r in proven.items() if provenance(r) == p) for p in PROVENANCES}
    ver = verifications(d)
    verdicts = {g: _verdict(r, ver.get(g)) for g, r in proven.items()}
    return {"h11": n, "classes": len(ids), "proven": len(proven),
            "default run": len(by["default"]), "other options": len(by["options"]),
            "other tools": len(by["outside"]),
            "re-proven": sum(v is True for v in verdicts.values()) if ver else None,
            "filled": sum(r.get("filled") is True for r in proven.values()),
            "short": sum(r.get("filled") is False for r in proven.values()),
            "c3 > 0": sum((r.get("c3") or 0) > 0 for r in proven.values()),
            "max operators": max((len(r.get("orders") or ()) for r in proven.values()), default=None),
            "open": len(ids) - len(proven),
            # the lists under the table
            "open ids": sorted(ids - set(proven)),
            "options ids": by["options"], "outside ids": by["outside"],
            "untrusted ids": sorted(g for g, r in recs.items()
                                    if r.get("status") == "proven" and g not in proven),
            "failed ids": sorted(g for g, v in verdicts.items() if v is False),
            "unverified outside ids": sorted(g for g in by["outside"] if verdicts[g] is not True)
            if ver else []}


def default_row(n: int, out_dir, limit: float = LIMIT) -> dict:
    """Table 2 for h11 = n: each class's newest record made with the default options."""
    d = h11_dir(n, out_dir)
    recs = last_records(sorted(d.glob("records*.jsonl")), keep=lambda r: provenance(r) == "default")
    proven = [r for r in recs.values() if _proven(r)]
    rest = [r for r in recs.values() if not _proven(r)]
    capped = sum(r.get("status") == "not proven" and bool(r.get("capped")) for r in rest)
    timeout = sum(r.get("status") == "timeout" for r in rest)
    error = sum(r.get("status") in ("error", "crashed") for r in rest)
    secs = sorted(float(r.get("seconds") or 0) for r in proven)
    mem = [float(r["peak_rss_mb"]) for r in recs.values() if r.get("peak_rss_mb") is not None]
    return {"h11": n, "run": len(recs), "proven": len(proven),
            "longer limit": sum((_limit(r) or 0) > limit for r in proven),
            "capped": capped, "timeout": timeout,
            "not proven": len(rest) - capped - timeout - error, "error": error,
            "median s": _round(statistics.median(secs)) if secs else None,
            "p90 s": _round(_pct(secs, 0.9)), "p99 s": _round(_pct(secs, 0.99)),
            "max s": _round(secs[-1]) if secs else None,
            "max MB": round(max(mem)) if mem else None}


RESULTS = ["h11", "classes", "proven", "default run", "other options", "other tools", "re-proven",
           "filled", "short", "c3 > 0", "max operators", "open"]
DEFAULT_RUN = ["h11", "run", "proven", "longer limit", "capped", "timeout", "not proven", "error",
               "median s", "p90 s", "p99 s", "max s", "max MB"]


def _cell(v):
    return "-" if v is None else str(v)


def _table(rows, cols) -> list:
    return (["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            + ["| " + " | ".join(_cell(r[c]) for c in cols) + " |" for r in rows])


def _lists(rows) -> list:
    """(what, h11, ids) for the lists under the tables, each at most LISTED long ("N classes"
    beyond that)."""
    kinds = (("open ids", "Open"), ("untrusted ids", "Says proven but cannot be trusted"),
             ("failed ids", "Re-proof failed"),
             ("outside ids", "Proven with operators found by other tools"),
             ("unverified outside ids", "Proven by other tools, not yet re-proven"),
             ("options ids", "Proven with other options"))
    return [(what, r["h11"], r[key]) for key, what in kinds for r in rows if r[key]]


def _names(ids, fmt) -> str:
    return ", ".join(fmt(g) for g in ids) if len(ids) <= LISTED else f"{len(ids)} classes"


def markdown(rows, drows=(), limit: float = LIMIT) -> str:
    out = ["The results (the newest record of each class):", ""] + _table(rows, RESULTS)
    if drows:
        out += ["", "The default run (the newest record of each class made with the default "
                "options):", ""] + _table(drows, DEFAULT_RUN)
    note = (f"\n\nWritten by `scripts/results_table.py` on {time.strftime('%Y-%m-%d')} from the "
            "ledgers. Which run proved a class: \"default run\", `generate_pf.py` with its default "
            "options; \"other options\", `generate_pf.py` with other options; \"other tools\", "
            "operators found by a tool outside this package. Whichever run found the operators, "
            "the proof is the same: their certificates and the counts of Theorem \"cz\" (or the "
            "rank bound). \"re-proven\": the proven records that `scripts/verify_records.py` "
            "proved again from the record alone. \"filled\": the filtered basis exhibited (every "
            "order at its target over C(z)); \"short\": proven by the holonomic-rank route with "
            "an order short; \"c3 > 0\": classes that need order-3 generators over C(z).")
    if drows:
        note += (f" In the default run, \"longer limit\": proven only with a time limit above "
                 f"{limit:g} s; \"capped\": stopped at the size cap of one search (`max_unknowns`); "
                 "the seconds are the proven classes'; \"max MB\": the largest peak memory of a "
                 "class.")
    lists = _lists(rows)
    if lists:
        note += " " + "; ".join(f"{what}, h11 = {n}: " + _names(ids, lambda g: f"`{g}`")
                                for what, n, ids in lists) + "."
    return "\n".join(out) + note


def _two(a: str, b: str) -> str:
    return r"\shortstack{" + a + r"\\" + b + "}"


_TEX_RESULTS = (["h11", "classes", "proven", "default run", "other options", "other tools",
                 "re-proven", "filled", "short", "c3 > 0", "open"],
                " & ".join([r"$h^{1,1}$", "classes", "proven", _two("default", "run"),
                            _two("other", "options"), _two("other", "tools"), "re-proven", "filled",
                            "short", r"$c_3>0$", "open"]) + r"\\")
_TEX_DEFAULT = (["h11", "run", "proven", "longer limit", "capped", "timeout", "not proven", "error",
                 "median s", "p90 s", "p99 s", "max s", "max MB"],
                " & ".join([r"$h^{1,1}$", "run", "proven", _two("longer", "limit"), "capped",
                            "timeout", _two("not", "proven"), "error", _two("median", "s"),
                            _two("p90", "s"), _two("p99", "s"), _two("max", "s"),
                            _two("max", "MB")]) + r"\\")


def _tabular(rows, spec) -> str:
    cols, head = spec
    body = "\n".join(" & ".join(_cell(r[c]) for c in cols) + r"\\" for r in rows)
    return ("\\begin{tabular}{@{}" + "r" * len(cols) + "@{}}\n\\toprule\n" + head + "\n\\midrule\n"
            + body + "\n\\bottomrule\n\\end{tabular}\n")


def latex(rows, drows=(), limit: float = LIMIT) -> str:
    """Both tables (booktabs), the words under them and the lists, for the PF-ideal note."""
    out = ("% written by scripts/results_table.py on " + time.strftime("%Y-%m-%d") + "; do not edit\n"
           "\\begin{center}\\small\\setlength{\\tabcolsep}{4pt}\n" + _tabular(rows, _TEX_RESULTS))
    if drows:
        out += ("\n\\medskip\n" + _tabular(drows, _TEX_DEFAULT))
    out += "\\end{center}\n"
    words = (r"Default run: \texttt{generate\_pf.py} with its default options; other options: with "
             r"other options; other tools: operators found by a tool outside toricpf. The proof is "
             r"the same for each: the certificates of the operators and the dimensions of the "
             r"filtration (or the rank bound). Re-proven: proved again from the record alone by "
             r"\texttt{verify\_records.py}.")
    if drows:
        words += (f" The default run counts each class's newest record made with the default "
                  f"options; longer limit: proven only with a time limit above {limit:g}\\,s; "
                  r"capped: stopped at the size cap of one search; the seconds are the proven "
                  r"classes'; max MB: the largest peak memory of a class.")
    lists = _lists(rows)
    if lists:
        tt = lambda g: "\\texttt{" + g + "}"                    # noqa: E731
        words += " " + "; ".join(f"{what}, $h^{{1,1}}={n}$: " + _names(ids, tt)
                                 for what, n, ids in lists) + "."
    return out + "{\\small " + words + "\\par}\n"


def rewrite_readme(path: Path, table: str) -> None:
    text = path.read_text(encoding="utf-8")
    pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
    if not pat.search(text):
        raise SystemExit(f"{path}: no {BEGIN} ... {END} block to rewrite")
    path.write_text(pat.sub(lambda _: BEGIN + "\n" + table + "\n" + END, text), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("n", type=int)
    ap.add_argument("m", type=int, nargs="?")
    ap.add_argument("--out", default=str(OUTPUTS), help="the scans' output folder (default ../outputs)")
    ap.add_argument("--limit", type=float, default=LIMIT,
                    help="the default run's first time limit, in seconds (default 7200): a class "
                         "proven only under a longer one counts as 'longer limit'")
    ap.add_argument("--readme", default=None, help="rewrite this README's results block")
    ap.add_argument("--tex", default=None, help="write the LaTeX tables here")
    ap.add_argument("--json", default=None, help="also write the rows as JSON here")
    a = ap.parse_args()
    ns = range(a.n, (a.m or a.n) + 1)
    rows = [results_row(n, a.out) for n in ns]
    drows = [default_row(n, a.out, a.limit) for n in ns]
    table = markdown(rows, drows, a.limit)
    print(table)
    if a.readme:
        rewrite_readme(Path(a.readme), table)
    if a.tex:
        Path(a.tex).write_text(latex(rows, drows, a.limit), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps({"limit": a.limit, "results": rows, "default run": drows},
                                           indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
