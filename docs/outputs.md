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
    verify_records.jsonl  scripts/verify_records.py's re-proofs, one line per class (when it ran)
    classes.jsonl       scripts/export_classes.py's class file, one line per class: its points,
                        phase, kappa, c2 and chi (when it ran; docs/DATA.md)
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
chart is not the census's chart 0), timings (`seconds`, `setup_seconds`, `ladder_seconds`,
`ladder` per rung), memory (`peak_rss_mb`, the worker's peak, with `peak_rss` "exact" when it is
the class's own), versions (`environment`) and the options used (`options` as given, `params`
with solve's defaults resolved). A class that stopped early also has `progress` (the last rung
it finished, from its progress log) and `partial` (the operators found before it stopped, from
its checkpoint).

Since 1.0.0rc1:

* `basis` is written expanded (`PFOperator.to_str(factor=False)`), the same string with or
  without sympy; `pf_outputs.to_operator(terms).to_str()` gives the factored form.
* `environment` names versions, not machines or paths: Python, the platform, python-flint,
  numpy, sympy, CYTools, toricpf, `git` and `git_describe`, `git_dirty` (uncommitted changes
  under `src/` or `scripts/`), `src_sha` (a hash of every module of the package), `4ti2`
  (`{markov, graver, version}`: whether this environment has 4ti2's programs, and the version
  of its conda package) and `startup_seconds` (a worker's imports, CYTools included, before
  its first class; not part of any class's `seconds`).
* `star`: whether condition (⋆) of Theorem "the interior identity in a nef chart" holds in
  the record's chart, tested from `charges` alone; `kappa_concise`: whether the triple
  intersection form is concise (Lemma "the indicial ideal"; None without CYTools input).
  Neither is needed for PROVEN; both are inputs of the notes' proofs, kept with the result.

Since 1.0.0rc3:

* Which run made a record is read off its `options` and `environment`
  (`_common.provenance`, the `provenance` column of the `glsms` table): "default" for
  `generate_pf.py` with its default options, whatever its `--timeout`; "options" for
  `generate_pf.py` with any other option; "outside" for a tool outside this package (such
  tools add their own key to `options`, such as `targeted`, and name themselves in
  `environment.script`). A proof is checked the same way whichever run made it.
* A record that `merge_ledgers.py` brought in from another ledger (a retry, another tool)
  carries `merged`: the source file's name, when, and the record's own `finished_ts`.
* `verify_records.py` writes `verify_records.jsonl` beside the ledgers, one line per class
  verified, naming the record it verified (`record_finished_ts`); a class whose current
  record is newer is verified again on the next run.
* `results_table.py` writes two tables: the results (each class's current record: proven by
  which run, re-proven by `verify_records.py`, filled, short, c3, open) and the default run
  (each class's newest default record: proven within the first time limit or a longer one,
  capped, timed out, not proven, errors, the seconds and the peak memory).

What is the answer and what is presentation: the fingerprint is the class's ideal over C(z),
taken at a fixed point in the record's chart, and two correct runs agree on it (in different
charts, after moving one basis into the other's chart: `scripts/compare_ledgers.py` does).
The rest -- `basis`, `found_on`, `closing_rung`, the ladder -- depends on the rungs that ran,
and so on whether 4ti2 is installed: without it the Markov rung is the larger Graver set.

Ledgers are not tracked (h11 = 4's was 19 MB in October, h11 = 5's is several times larger):
the published ones are named in the README.
