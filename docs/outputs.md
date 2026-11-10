# The output folders of a scan

Written by `scripts/generate_pf.sh` (and the Python steps it runs) into `outputs/` at the top of
the repository, which git ignores (`.gitignore`: `outputs/`, `outputs_*/`), one folder per h11:

```
outputs/
  h11_4/
    glsm_classes.json   favorable polytopes of data/polys4 grouped by GLSM (+ non-favorable indices)
    records.jsonl       the ledger: one JSON record per GLSM class, appended as each finishes
    glsms.parquet       one row per class         \
    polytopes.parquet   one row per polytope       > pandas tables made from the ledger
    operators.parquet   one row per operator      /  (.csv when pyarrow is not installed)
    pf_h11_4.txt        readable view: per class a GLSM line, its chart, its polytopes, its operators
    summary.json        classes by status
    run.log             one line per class
    workers.log         what the solves printed
    progress/ID.log     the verbose log of a class (kept for the classes not proven; r3.10e)
  logs/                 one log per generate_pf run
  scan_report.md        scan_report.py's report over the ledgers
```

`records.jsonl` is the source of truth; everything else can be regenerated from it with
`python scripts/pf_outputs.py 4`. To read the tables:

```python
import sys; sys.path.insert(0, "scripts")
from pf_outputs import load
T = load(4)          # or load() for every h11
```

A record holds the class (`glsm_id`, canonical `glsm`, the `polytopes` with their vertices and
`representative`), the outcome (`status`: proven, not proven, error, timeout, crashed; `route`,
`rank_bound`, `c3`), the basis over C(z) (`basis` readable, `basis_terms` exact), the chart
the operators are written in (`charges`, `negative`, `mori_coords`, and `chart_choice` when the
chart is not the census's chart 0), timings (`setup_seconds`, `ladder_seconds`, `ladder` per rung),
versions (`environment`: the git revision and the source hash) and the options used (`options`
as given, `params` with solve's defaults resolved).

The h11 = 1-4 ledgers of 22 Oct (r3.4) were tracked as `outputs_old/` until the release's
clean-up; git's history keeps them (commit f0426b2). Ledgers are not tracked (h11 = 4's was
19 MB in October, h11 = 5's is several times larger): the published ones are named in the
README.
