"""results_table.py -- the scans' results in one table, for the README and the notes.

    python results_table.py 1 5                                  # print the Markdown table
    python results_table.py 1 5 --readme ../README.md --tex ../papers/pf-ideals/results_table.tex

For each h11 = n..m, from the ledgers under --out (default ../outputs; the newest record of a
class counts, as everywhere else): the GLSM classes (glsm_classes.json, else the ledger), how many
are proven, of these how many with the filtered basis exhibited ("filled") and how many proven
by the rank route with an order short ("short"); not proven, timeouts, errors, never run; the
median and 90th percentile of a proven class's seconds; the classes with c3 > 0 (order-3
generators needed over C(z)) and the largest number of basis operators.  --readme rewrites the
README between the lines `<!-- results:begin -->` and `<!-- results:end -->`; --tex writes a
booktabs table that papers/pf-ideals/pf_note.tex inputs when it exists.  Reads only.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from _common import OUTPUTS, h11_dir, last_records

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"


def row(n: int, out_dir) -> dict:
    d = h11_dir(n, out_dir)
    recs = last_records(sorted(d.glob("records*.jsonl")))
    cls = d / "glsm_classes.json"
    n_classes = len(json.loads(cls.read_text())["classes"]) if cls.exists() else len(recs)
    st = [r.get("status") for r in recs.values()]
    proven = [r for r in recs.values() if r.get("status") == "proven"]
    secs = sorted(float(r.get("seconds") or 0) for r in proven)
    p90 = secs[min(len(secs) - 1, int(0.9 * len(secs)))] if secs else None
    return {"h11": n, "classes": n_classes, "proven": len(proven),
            "filled": sum(r.get("filled") is True for r in proven),
            "short": sum(r.get("filled") is False for r in proven),
            "not proven": st.count("not proven"), "timeout": st.count("timeout"),
            "error": sum(s in ("error", "crashed") for s in st),
            "not run": max(0, n_classes - len(recs)),
            "median s": round(statistics.median(secs), 1) if secs else None,
            "p90 s": round(p90, 1) if p90 is not None else None,
            "c3 > 0": sum((r.get("c3") or 0) > 0 for r in proven),
            "max operators": max((len(r.get("orders") or ()) for r in proven), default=None),
            "open": sorted(g for g, r in recs.items() if r.get("status") != "proven")}


COLS = ["h11", "classes", "proven", "filled", "short", "not proven", "timeout", "error", "not run",
        "median s", "p90 s", "c3 > 0", "max operators"]


def _cell(v):
    return "-" if v is None else str(v)


def markdown(rows) -> str:
    lines = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    lines += ["| " + " | ".join(_cell(r[c]) for c in COLS) + " |" for r in rows]
    opened = [f"h11 = {r['h11']}: " + ", ".join(f"`{g}`" for g in r["open"]) for r in rows
              if r["open"] and len(r["open"]) <= 20]
    note = (f"\n\nWritten by `scripts/results_table.py` on {time.strftime('%Y-%m-%d')} from the ledgers "
            "(the newest record of each class). \"filled\": the filtered basis exhibited (every "
            "order at its target over C(z)); \"short\": proven by the holonomic-rank route with an "
            "order short; \"c3 > 0\": classes that need order-3 generators over C(z).")
    if opened:
        note += " Not proven: " + "; ".join(opened) + "."
    return "\n".join(lines) + note


def latex(rows) -> str:
    cols = ["h11", "classes", "proven", "filled", "short", "not proven", "timeout", "median s", "p90 s",
            "c3 > 0"]
    head = (r"$h^{1,1}$ & classes & proven & filled & short & not proven & timeout & median\,s & "
            r"p90\,s & $c_3>0$\\")
    body = "\n".join(" & ".join(_cell(r[c]) for c in cols) + r"\\" for r in rows)
    return ("% written by scripts/results_table.py on " + time.strftime("%Y-%m-%d") + "; do not edit\n"
            "\\begin{center}\\small\n\\begin{tabular}{@{}" + "r" * len(cols) + "@{}}\n\\toprule\n"
            + head + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{center}\n")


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
    ap.add_argument("--readme", default=None, help="rewrite this README's results block")
    ap.add_argument("--tex", default=None, help="write the LaTeX table here")
    ap.add_argument("--json", default=None, help="also write the rows as JSON here")
    a = ap.parse_args()
    rows = [row(n, a.out) for n in range(a.n, (a.m or a.n) + 1)]
    table = markdown(rows)
    print(table)
    if a.readme:
        rewrite_readme(Path(a.readme), table)
    if a.tex:
        Path(a.tex).write_text(latex(rows), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
