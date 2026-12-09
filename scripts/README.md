# scripts/ — generating Picard–Fuchs data

```bash
cd scripts
./generate_pf.sh 1 5 8                          # h11 = 1..5 on 8 processes
./generate_pf.sh 4                              # h11 = 4 on CORES processes (set at the top of generate_pf.sh)
./generate_pf.sh 4 4 8 --retry short --box-max 10    # the short classes again, wider boxes
./generate_pf.sh 5 5 8                          # h11 = 5: lattice rungs up to graver^3, lazy certification
./generate_pf.sh 5 5 8 --ladder cost            # the same families as a priority queue (toric part first)
```

`generate_pf.sh n [m] [c] [--option ...]`: `n` the smallest h11, `m` the largest (default `n`),
`c` the number of parallel processes (default `CORES` at the top of the script, with the other
settings: timeout, conda environment, data and output folders); everything from the first
`--option` on is handed to `generate_pf.py` (`python generate_pf.py --help` lists them, and
the section "Options" below). It changes into this folder itself, so it also works from
elsewhere or through a symlink on your PATH. Everything it prints is also logged to
`../outputs/logs/`. Stop it at any time — Ctrl-C, `kill`, closing the terminal — and run the
same command again: finished work is never redone. For a long run that should outlive the
terminal, `nohup ./generate_pf.sh 1 6 8 < /dev/null > /dev/null 2>&1 &` (or tmux/screen; without
`< /dev/null` macOS stops a background job that reads the terminal).

`TIMEOUT`, `OUT_DIR`, `CONDA_ENV`, `GENERATE_ARGS` and `KEEP_AWAKE` can also be set for one run
without editing the script: `TIMEOUT=7200 ./generate_pf.sh 4 4 8 --retry` (`GENERATE_ARGS="--retry"`
does the same), `CONDA_ENV=toricpf-1 ./generate_pf.sh 5` (another environment; `CONDA_ENV=""` uses
the `python` on the PATH as it is).

Which options belong to the default pipeline and which are alternatives, experimental, research
or tooling, with what decides each: `../docs/options.md` (the register; `tests/test_register.py`
keeps it complete).

For each h11 it runs three steps, and writes the report over all of them at the end:

| step | in → out | what it does |
|---|---|---|
| `glsm_classes.py` | `../data/polys{h}` or `polys{h}.txt` → `../outputs/h11_{h}/glsm_classes.json` | the favorable polytopes, grouped by GLSM (cached while the data file is unchanged) |
| `generate_pf.py` | classes → `../outputs/h11_{h}/records.jsonl` | `solve()` once per class, on c worker processes; one JSON record per class, appended as it finishes |
| `pf_outputs.py` | records → `glsms`, `polytopes`, `operators` tables + `pf_h11_{h}.txt` | pandas tables (Parquet with pyarrow, else CSV) and a text view |
| `scan_report.py` | records of h11 = n..m → `../outputs/scan_report.md` | the diagnostics of the run in one file (below) |

`_common.py` holds what they share, including the reader of the polytope lists. It takes
blocks of `data/` (`# h11=… favorable=… index=…`, then one vertex per line), the
PALP / Kreuzer–Skarke format (`4 5  M:… N:… H:…`, then the matrix), and vertex lists in
brackets: JSON, Python lists or tuples, or numpy's printout (`array([...])`, `np.int64(1)`,
with or without commas), one polytope per line or all of them in one list. Without a
`favorable=` field, CYTools checks each polytope, and the summary line says which it was.

## Where these files go

`scripts/` and `outputs/` sit at the top of the repository, beside the package and `data/`:

```
toricpf/                  the repository
  src/toricpf/            the package
  data/                   polys1.txt, ..., polys7.txt, the Kreuzer-Skarke lists (their format
                          in data/README.md)
  scripts/                this folder
  outputs/                made by the scans: h11_1/, h11_2/, ..., logs/, scan_report.md
                          (git ignores it, and any outputs_*/ beside it)
```

Paths are resolved from this folder — `../data` and `../outputs`, changed with `DATA_DIR` and
`OUT_DIR` at the top of `generate_pf.sh` (`OUT_DIR=...` for one run; `--data` and `--out` for the
Python steps). The Picard–Fuchs code is the package `toricpf`: the scripts import the one in
`../src` first, so that a checkout's scripts run its own code, else the installed one.

## One GLSM, many polytopes

The period, the GKZ system, the secondary fan and so the Picard–Fuchs ideal depend only on
the relations among the points not interior to facets. Polytopes whose configurations agree
up to a *rational* linear map share them — e.g. the quintic and its Z/5 quotient, two
Kreuzer–Skarke polytopes with the GLSM (−5; 1,1,1,1,1). `glsm_classes.py` writes the points
in a basis of the lattice they span, takes CYTools' normal form there, and uses the Hermite
normal form of the relation lattice as a canonical key, so each class is solved once:

```python
from glsm_classes import glsm_dictionary
D = glsm_dictionary(4)   # {GLSM (tuple of tuples): [vertices of each favorable polytope]}
```

For h11 = 1 the five polytopes give four classes; that is a quick check of an installation.

## Safe in parallel, safe to stop

* One process owns the ledger `records.jsonl` (an exclusive lock: a second run on the same
  h11 stops); workers send it their records. Each record is one line, flushed and fsynced; a
  line cut short by a kill is removed on the next run.
* Workers import the modules once and solve one class at a time. A class that runs past the
  timeout is recorded `timeout`; a worker that dies is recorded `crashed` and replaced.
* A stop (Ctrl-C, `kill`, a closed terminal) reaches the running step at once; the solver
  stops its workers and keeps every finished record.
* Rerunning skips every class with a record. `GENERATE_ARGS="--retry"` reruns `error`,
  `timeout` and `crashed`; `--rerun` reruns everything (the most recent record of a class
  counts).

## Classes that end `not proven`

`solve()` widens its ansatz rung by rung: Mori monomials, + Markov, + Graver, then the
lattice powers (degree 2 in the Markov monomials, then degrees 2 and 3 in the Graver
monomials, truncated by total degree and escalating one degree at a time;
`--lattice markov:2,graver:2,graver:3` is the default since r3.6, `--lattice graver:4` goes
further, `--lattice none` turns them off), then boxes |a| ≤ 1, …, `--box-max` — **opt-in,
default 0**. The lattice rungs rest on Conjecture "graver": the 1176 h11 = 4 classes proven by
the end of October all lie within the Graver cube, 1173 of them within the square (the h11 = 4
model of the development note needs Graver² ≤ 8: 128 monomials against 496 for the box it would
otherwise need; `e693b3088fdb` needs Graver³ ≤ 7: 305 monomials against 417 for box 7). In the
release's run the default ladder closed every h11 = 1-5 class but 46 (1 at h11 = 4, 45 at
h11 = 5; 45 of them stopped at the size cap, one at the time limit): see the end of the next
section. The
boxes are what makes the ladder complete in principle, at a cost cubic in C(D+h, h). A class
whose lattice ladder runs out is recorded `not proven`, and a second pass over just those
classes is cheap to set up:

```bash
./generate_pf.sh 1 5 8                                              # everything, lattice rungs
GENERATE_ARGS="--retry unproven --lattice graver:4" ./generate_pf.sh 1 5 8   # a higher power first
GENERATE_ARGS="--retry unproven --box-max 6" ./generate_pf.sh 1 5 8   # then boxes, the complete fallback
```

Thin supports are the other reason a ladder can run out (the h11 = 2 polytope with points
(1,0,0,0), (0,1,0,0), (−1,1,0,0), (0,0,1,0), (0,0,0,1), (−3,−2,−1,−1) needs z₀z₁⁴ for its
order-3 operator); `--box-max 5` handles it.

`--retry all` reruns errors, timeouts, crashes, `not proven` and `short` together;
`--only c57f67d59c3e,1695ab` (id prefixes, or `--only @file` with one id per line) reruns
exactly the named classes, recorded or not — the newest record of a class is the one that
counts, so a class can be redone with other options without touching the rest.

### Partial records, memory and the hand-over hook

`--partial-records` (the default) keeps the operators a timeout, crash or error had found: the
record of such a class has the basis it reached, so a later run (a wider ansatz, another method)
can start from it. Every record also carries its worker's peak memory (`peak_rss_mb`;
`--max-tasks 1` for exact per-class peaks). `--handover MODULE:FUNCTION` (draft) names a hook that
can stop the ladder before a large search and leave the class, with what it found, to another
method; `../docs/options.md` describes it.

## What the h11 = 4 scan taught: boxes, the order-3 escalation, the order of the rungs

Of 1181 classes, three ended with five of the six order-2 generators on the lattice rungs
(two `not proven`, one `proven` by the rank route and `short`): the sixth lies in a small
box and not in the Graver square — `|a| <= 3` for `c57f67d59c3e` and `1695ab87805a`
(8 and 4 monomials beyond graver², 16 and 21 s), `|a| <= 7` for `e693b3088fdb` (z-degree 7,
230 s for that rung). Three things followed, all in `solve()` and the scan:

* **The order-3 escalation is gated** (`--last-resort auto|always|never`, `solve(last_resort=)`).
  When the ladder runs out with order 2 short, the order-3 search on the last rung is the most
  expensive step there is (141 s, 388 s and about 3000 s on those three classes — the last one
  within 15% of the timeout) and, with `--goal basis`, can only yield a `short` result that
  is rerun anyway; what it found were consequences of the missing order-2 operator (five
  order-3 operators of 450–729 terms, gone once the sixth order-2 one is in). `auto` (the
  default) runs it only with `--goal proof`; such a class is now `not proven` in minutes,
  with `S_2 5/6` on its run line and `escalation = skipped` in the report, and the retry pass
  with boxes finishes it. `--last-resort always` is the old behaviour.
* **Rungs that add no monomial are skipped** (the boxes `|a| <= 1, 2` inside a Graver square
  used to cost a full null space each: 10–28 s per class for nothing).
* **The cost-ordered ladder** (`--ladder cost`, `solve(ladder_order="cost")`): the toric
  part first and whole — Mori, Markov, then the Graver monomials in levels of total degree
  (`--graver-order degree`, default) or of anticanonical degree (`anticanonical`, the fixed
  ladder's batches), a level merged into the next when it would grow the set by less than
  `--ladder-growth` (default 0.25) — because 89% of the h11 = 4 classes close there and its
  monomials are the conjecture's; then the lattice powers (degree by degree, merged below
  `--lattice-growth`, default 0.5: their steps are many and small) and the boxes up to
  `--box-max` as a priority queue, the smallest candidate union next (every candidate is
  searched at the same order, so the size of the union is the cost), skipping steps that add
  nothing. In every family the last step is taken directly when what is left beyond the
  threshold step is small, so no near-duplicate rung follows. The rungs below the closing
  one then cost at most about twice the closing rung in all, where the fixed ladder runs one
  null space per degree (`e693b3088fdb`: 27 rungs, 525 s of 772 s on rungs that changed
  nothing). The rung names are the fixed ladder's (`+ Graver deg<=d` for the levels), so
  `closing_rung` still says which family closed a class; the cumulative set behind it also
  holds the other families' earlier steps. `--lattice-step` does not
  apply in this mode. (The r3.5 queue put the Graver steps behind small boxes and lattice
  steps, which cost more than it saved on the classes that close on Graver; measured on
  08a503fbf590, 0e27…, 09c9…: see the development note, Stage 11.)
* **Lazy certification** (`--certify basis|all`, `solve(certify=)`, default `basis`): the
  searches of a rung find many operators that are C(z)-combinations of ones already
  certified (08a503fbf590 certified 113–117 operators for its 9-operator basis, ~600 s of
  certificates and as much again in gauge work on operators then dropped; certificates were
  44% of the h11 = 4 scan's 6.8 worker-hours). Now each operator is first offered to a
  scratch copy of the C(z) basis at the random point and certified only if it is new there;
  the others never enter the basis (`n_uncertified` in the record). The certificates go; the
  gauge and reduction work on those operators stays (the next target). Soundness is
  unchanged: a dependence at the random point that is not one over C(z) (probability
  O(deg/p), p = 2⁶¹ − 1) only loses a direction the dimension counts show as missing, for
  that run — the point is fixed by `--cz-seed` (default 1, reproducible), and a rerun with
  another seed is the remedy; a class short under two seeds has no basis in the ladder's
  monomials. `--certify all` is the old behaviour.

The release's h11 = 1-5 run: the default options on every class, one process per class
(`--max-tasks 1`) and a 7200 s limit; then, on the 46 classes left open,
`--ladder cost --box-max 4 --graver-source 4ti2 --max-unknowns 20000` (33 closed) and the cost
ladder with boxes to 4 in census chart 0 (one more, `d6b216317368`); the last 12 have operators
found by the development package's tools. Each record says which run made it (`options`,
`environment`), and the results table in the top README counts them.

### Benchmarking the ladder: `bench_ladder.py`

```bash
python bench_ladder.py 4 c57f67d59c3e 1695ab87805a e693b3088fdb --box-max 10   # fixed against cost
python bench_ladder.py 4 @ids.txt --modes cost --growth 0.2,0.25,0.5           # the growth factor
python bench_ladder.py 4 08a503fbf590 --modes fixed --certify basis,all        # lazy against full certification
python bench_ladder.py --examples FIVE_RAY,H4DEG,X30,THIN5                     # the stored models
python bench_ladder.py 4 14866d03a0de --modes fixed --prime-bits 61,31           # the size of the primes
python bench_ladder.py 4 14866d03a0de --modes fixed --novelty-first off,on       # without and with novelty-first
python bench_ladder.py 5 03a5285fe01b --modes fixed --numpy-rows off,on          # the identity rows with numpy (r3.8c)
```

One `solve()` per class and mode, each in a fresh process with a time limit (`--timeout`) and
the scan's backend settings (`--workers auto` uses every core inside one solve), one line per
run as it finishes and a table at the end: status, closing rung, rungs searched and skipped,
the escalation, seconds, operators certified / found, the seconds of the certificates and of
the null spaces' elimination and reconstruction, the most primes one null space needed, the
fingerprint (it must agree between runs that both close; a line at the end names any class
where it does not), the z-degrees of the basis. With `--novelty-first off,on` each class runs
with and without it, and a last line says whether the two returned the same basis (a hash of
the operators); `--numpy-rows off,on` does the same for the identity rows made with numpy or
one entry at a time (r3.8c), and the `rows s` column shows the difference. Every run is appended to
`outputs/bench_ladder.jsonl`. `H4DEG` is the h11 = 4 model of the development note (Stage 8),
which the fixed ladder closes on graver² ≤ 8 without any box.

### One class by hand: `solve_one.py` and `ladders.py`

```bash
python solve_one.py 4 a44fa37bfd48 --ladder cost --timeout 7200      # verbose, the rungs as they run
nohup python solve_one.py 4 a44fa37bfd48 > ../outputs/logs/a44fa37bfd48.log 2>&1 &
python solve_one.py 5 0b65ded41e02 --charts 3                        # the MUM charts; no solve
python solve_one.py 5 0b65ded41e02 --mum-chart census                # census chart 0 (the ledgers before 4 Nov)
python solve_one.py 4 14866d03a0de --coef-sizes                      # primes, coefficient sizes
python solve_one.py 4 14866d03a0de --coef-sizes --no-novelty-first   # every generator reconstructed
python solve_one.py 5 010c306c85df --profile 30                      # where the time goes (cProfile)
python ladders.py 4 0e271762e807 --out ../outputs ../outputs_cost    # a class's ladder, ledger by ledger
python ladders.py 4 --slowest 8                                      # the most pre-closing time
```

`solve_one.py` runs one class (by glsm_id prefix, or `--examples NAME`) with the scan's
backend and `solve`'s options, printing every rung as it happens — so a class that times out
leaves its rungs in the log, where the scan's timeout record leaves nothing — and at the end
the ladder with the dims after each rung, the certification counts and the multimodular
totals. `--charts K` lists the MUM charts instead (the time to the scan's chart 0, then the
census `mum_bases` enumerates: its size and first K charts; minutes to an hour on the
heaviest h11 = 5 classes); `--coef-sizes` adds the primes each null space needed and the
coefficient sizes of the basis operators against the generators kept for the gauge only;
`--prime-bits` sets the size of the primes; novelty-first, the default since r3.8b.3,
reconstructs only the operators it certifies, and `--no-novelty-first` reconstructs every
generator (with `--coef-sizes`, the sizes of all of them); `--profile N` runs the solve under
cProfile and prints the own time by file and by C function (FLINT, numpy) and the top N
functions, also after a timeout, with the stats saved to `../outputs/logs/<label>.pstats`
(r3.8c); `--no-numpy-rows` makes the identity rows one entry at a time. `ladders.py` prints
the same per-rung view from the ledgers, side by side for several
output folders, which is how fixed and cost runs, or `graver:2` and `graver:3` runs, are
compared on one class.

### The Graver length of a basis: `lattice_support.py`

```bash
python lattice_support.py 4 e693b3088fdb c57f67d59c3e    # per operator: which power of the Graver / Markov monomials holds its support
python lattice_support.py 4 --all                         # the tally over the ledger; the classes of Graver length >= 3
```

The direct test of the conjecture "bounded degree in the Graver monomials": from the records
alone (the chart, `mori_coords`, `basis_terms`) it finds, for every operator of a proven basis,
the least k with its z-support inside the k-th Minkowski power of the Graver monomials (and
of the Markov monomials, when 4ti2 is installed), and the box degree it would need. The
closing rung only bounds the length from above (the ladder is cumulative; a class that closes
on graver² ≤ 8 may have a basis inside markov²). At h11 = 4 the expectation is Graver length
≤ 2 for all but c57f67d59c3e, 1695ab87805a and e693b3088fdb (length 3), and Markov length ≥
Graver length throughout (the Markov monomials are a subset of the Graver monomials), with
e693's degree-7 generator beyond markov³.

### Two runs compared: `compare_ledgers.py`

```bash
python compare_ledgers.py 4 --out ../outputs ../outputs_r36           # every class both folders have
python compare_ledgers.py 4 --out ../outputs ../outputs_r36 --show    # one line per class
```

The regression test for a new revision or a new option (`--certify basis` against `all`,
`--ladder cost` against `fixed`): class by class, the *answer* — status, route, filled, dims,
c₃, the orders of the basis (the z-degrees are presentation since r3.7.1), and the
`fingerprint` (compared when both records are in the same chart; records since r3.6.1: the
reduced echelon form of S₃ at a fixed point, hashed — canonical for the C(z)-span of the
basis, i.e. for the ideal when proven, whatever the presentation) — must agree; what may
differ is the closing rung, the number of terms (a presentation is not canonical), the
seconds and the certification counts. It prints the counts of classes with the same answer, with the same answer in another
presentation, and with a different answer (listed: those need looking at), and the time totals
of both runs. When some charts differ (`--mum-chart census` against the scan, say), the time of the
classes proven in both is split by chart, total and ladder seconds: the same-chart classes run
the same computation twice, so their ratio is the load between the runs, and the other group
is read against it. To test a new revision against a ledger: rerun a sample into a fresh
folder, `OUT_DIR=../outputs_new ./generate_pf.sh 4 4 8 --limit 100`, then compare.

### The records without the package: `read_pf.py`

```bash
python read_pf.py ../outputs/h11_4                    # the classes by status
python read_pf.py ../outputs/h11_4 --class 3f2a9c1b   # one class: its chart and its operators
python read_pf.py ../outputs --check 8                # every operator against the period, degree <= 8
```

The standard library only, for readers of the published ledgers who do not install the
package: the newest record of each class (plain or gzipped ledgers, shards included), its
chart, its operators as dictionaries or readable strings, the fundamental period's
coefficients from the chart, and an exact check that each operator annihilates the period
through a total degree. `../docs/DATA.md` has the conventions.

### The phases of a class: `phase_classes.py`

```bash
python phase_classes.py --selftest                                         # with CYTools
python phase_classes.py 3 5 --data ../outputs --out ../phases --cores 8    # 1. the phases
python generate_pf.py 5 --classes ../phases/h11_5/phase_classes.json --out ../phases --cores 8   # 2.
python phase_classes.py 3 5 --data ../outputs --out ../phases --compare    # 3. against the records
```

A scan solves each class at one phase: `solve(points=...)` takes CYTools' default triangulation
and builds the MUM chart from its Mori cone cap. The ideal over C(z) does not depend on the
phase, and this is the test of it with the scan's own code. Step 1 lists every fine regular star
triangulation of each class's representative (TOPCOM), groups them by their triangles on the
2-faces (the phases), and writes one entry per phase, of kind `"triangulation"`, into
`phase_classes.json`; the default triangulation's phase is phase 0, and `--skip-default` leaves
it out. `--orbits` keeps one phase of each orbit under the linear automorphisms of the points
(the FRST classes of arXiv:2310.06820: 36 at h11 = 2, 274 at h11 = 3 over the favorable polytopes);
phases an automorphism exchanges are one computation with the columns relabelled. A phase's id is its class's `glsm_id` followed by three hexadecimal digits. Step 2 is
the scan itself on those entries: the worker rebuilds the entry's triangulation and calls
`solve(cy=...)`, so the chart is a MUM chart at that phase's large complex structure point and
everything else (options, ladder, certificates, records, `--retry`) is as for a class; the
record carries `class_id` and `phase`. Step 3 compares each phase's record with its class's
(`compare_ledgers.py`'s comparison: status, route, filled, dims, c3, orders, and the fingerprint
of the phase's basis moved into the class record's chart) and tabulates c3 against c3(kappa) of
each phase. A phase the search did not close is counted apart from a different answer. `--out`
must be a folder of its own; the classes' records (`--data`) are only read.

### Wall data on the phases: `wall_groups.py`

```bash
python wall_groups.py --selftest                       # with CYTools
python wall_groups.py 3 5 --out ../phases --cores 8    # after phase_classes.py and the solves
```

Groups the phases of `phase_classes.json` by Wall data (h21, kappa and c2 up to a change of
basis) and asks whether c3 is constant on each group. kappa and c2 come from CYTools, in its own
basis, into `wall_data.jsonl`. Phases with different invariants (gcds, and counts of points of
kappa(x,x,x), c2.x and det kappa(x,.,.) modulo small primes) are inequivalent; inside a bucket of
equal invariants a change of basis is searched for, in both directions, with entries up to
`--max-radius` (8) and at most `--max-nodes` (2,000,000) backtracking steps a try, and one found
proves equivalence; phases of one class in one orbit (`phase_classes.py`'s `"orbit"`) are joined
without a search. The number of buckets and the number of groups bound the number of classes of
Wall data from below and above; over the favorable polytopes (each polytope's phases, quotients
included) the groups are 29 at h11 = 2, 186 at h11 = 3 and 1,186 at h11 = 4, the counts of
arXiv:2310.06820 (27 + 2, 183 + 3, 1,183 + 3 with pi_1 = 0 and != 0). The buckets (27, 166,
1,077) are not sharp, so the count rests on the maps found. With the phases' records it lists
every group whose proven phases have two values of c3 (exit status 1). `--wall-only` groups
without records.

### The class file: `export_classes.py`

```bash
python export_classes.py --selftest              # its checks, and each call it makes of CYTools
python export_classes.py 1 5 --cores 8           # -> ../outputs/h11_N/classes.jsonl, N = 1..5
python export_classes.py 4 --only 33d8ce6036bb   # these classes again (ids or prefixes)
```

`classes.jsonl` has one line per class of `glsm_classes.json`, made from the class's current
record and CYTools: the class and its polytopes (with h²¹), the record's operators, and, for
the record's chart, the points behind its columns, the phase (the triangulation at whose large
complex structure point the chart sits), and κ, c₂·J and χ of each polytope in the basis dual to
the chart, with the checks they passed. `../docs/DATA.md` ("The class file") describes a line.

The script reads the ledgers and changes nothing but its own two files, `classes.jsonl` and,
while it runs, `classes.partial.jsonl`. Stop it at any time and run the same command again: a
class with a line is skipped, a class whose record changed is computed again, an error is
retried, and `--rerun` computes every class again (after a change of the script, say). The phase
is looked for where the record was made: CYTools' default triangulation first, then the
triangulation of heights lifted from the chart, then up to `--max-triangulations` (50; 0: none)
triangulations from TOPCOM. The summary at the end counts how the phases were found, the
candidates passed over and why, and where a phase disagrees with its record; its exit status
is 1 when a class has no line or a cover's numbers are not p times its quotient's. With
`--cores N` the classes run on N worker processes, which last until the folder is done; joblib,
which some steps of CYTools use, works inside each of them instead of starting processes of its
own. It supersedes `export_kappa.py` (κ and c₂ of the representative alone) for the published
data.

## An overnight run: timeouts and the size cap

A scan is a first pass plus passes over its tail, and the per-class `--timeout` (default
3600 s, `TIMEOUT=` for the wrapper) belongs to the first pass: its job is to keep a few
pathological classes from holding workers all night, not to give every class the time it could
need. The classes it cuts off are recorded `timeout` and nothing is lost — rerun just those
with a long limit and fewer workers, so that the long ones do not compete for memory:

```bash
nohup ./generate_pf.sh 1 4 8 < /dev/null > /dev/null 2>&1 &              # first pass, h11 = 1..4
TIMEOUT=14400 GENERATE_ARGS="--retry timeout" ./generate_pf.sh 1 4 2    # the tail, 4 h each, 2 workers
GENERATE_ARGS="--retry unproven --max-unknowns 40000" ./generate_pf.sh 1 4 1   # classes that hit the cap
```

(`TIMEOUT=0` is no limit at all; prefer a large number, since a class that never finishes then
blocks a worker for good.) The wrapper keeps a Mac awake while it runs (`caffeinate`, `KEEP_AWAKE=1`
by default) and logs to `../outputs/logs/`; closing the terminal without `nohup`/tmux stops the
run (finished records are kept; the same command continues it). Every class is solved from scratch
on a rerun — there is no checkpoint inside a ladder — so a timeout that cuts a class at 3500 s
costs that time again on the retry; with the measured times (the hardest stored model takes 32 s)
that is a small price for a tail that is found early.

**The size cap.** The cost of one search is set by its unknowns, m·C(k+h, h) for m monomials on
the rung and order k, and the null space is a dense echelon form of about that many rows and
columns modulo p. In the release's h11 = 5 run a class whose largest search came near 12000
unknowns peaked at about 7 GB (median 7.1 GB, up to 18 GB; the median class 0.43 GB) and such a
search took about 5 minutes; peak and time grow about as n^1.25 and n^2.2, so 35000 would be some
30 GB and an hour a search — with eight workers, a machine brought to its knees before any
timeout fires. `solve(max_unknowns=12000)` (`--max-unknowns N`) ends the ladder when the next
search would exceed it; the class is recorded `not proven` with
`capped = {rung, order, unknowns, max_unknowns}` (a `capped` column of the `glsms` table), and is
rerun by `--retry unproven --max-unknowns N` with a larger `N` and a single worker. At h11 = 4 the
default allows 800 monomials at order 2 and 342 at order 3; in the release's run it stopped 1 of
the 1,181 classes at h11 = 4 and 44 of the 4,897 at h11 = 5. The lattice rungs' own cap
`--lattice-max` (1000 monomials) is the coarser one and rarely the binding one.

## `--goal basis` (default) against `--goal proof`

With `--goal basis` the ladder runs until the filtered presentation is found — C(h,2)
operators of order 2 and c₃ of order 3 — and records the rung at which the rank certificate
first closed (`proven_rung`) as well as the rung that closed the filtration (`closing_rung`).
`seeds_needed` lists the orders of the GKZ seeds (order > 3) that a rank-route proof could not
drop: the rank bound closes on the basis together with them but not on the basis alone, so they
are part of the generating set recorded in `basis`. It is empty whenever the found operators
generate the missing low-order directions themselves (`first_K` below the seed orders), which
has been the case in every run so far.
With `--goal proof` it stops at the first proof; the rank certificate can prove the ideal
while the C(z)-basis has fewer than C(h,2) order-2 (or fewer than c₃ order-3) generators
(the five-ray model: order 3 is one short on the Markov rung and is filled by the Graver rung
in 18 s), and such a class is recorded `proven` with `filled = False` (the run line says
`short`) and `first_K`, the order of multiples at which the missing generators appear over
C(z) (the Macaulay diagnostic, free). To exhibit them afterwards, rerun just those classes
with the default goal, or with wider boxes:

```bash
GENERATE_ARGS="--retry short" ./generate_pf.sh 4 4 8                       # the lattice rungs
GENERATE_ARGS="--retry short --fill-box 8" ./generate_pf.sh 4 4 8          # boxes
```
* `python generate_pf.py 6 --shard 0/3 --cores 16` on three machines (shards 0, 1, 2) splits
  one h11; each writes its own `records.shard-i-of-3.jsonl`. Put them in one `h11_6/` folder
  (a shared disk, or copy them over) and `pf_outputs.py` reads them all.

## The report: `scan_report.py`

```bash
python scan_report.py 1 4            # -> ../outputs/scan_report.md, also printed
```

One Markdown file with the diagnostics of a run, per h11 and in total: counts by status;
proven classes with the filtered basis against `short` ones; the **closing rung** by family
(Mori, Markov, Graver, markov², graver², box, last resort) and by exact rung — the test of the
Graver-square conjecture is that no proven class needs a box; where the rank route closed
earlier; the **ladder** by family — rungs run, their time, how many changed the dimensions
(records carry the dims after each rung since revision 3.5) and how many closed a class, the
time spent on rungs that changed nothing, how often the escalation ran or was skipped; `c_3` by value and **against `c_3(kappa)`** (CYTools' intersection numbers, recorded
as `c3_kappa` when the class came from a polytope: `c_3 ≤ c_3(kappa)` is a theorem, a strict
inequality allowed and listed, a violation a bug); `seeds_needed` and `capped` classes; the distribution
of basis sizes and largest z-degrees; worker time, median, 90th percentile and the slowest
classes; when the latest records come from more than one code version (records carry the
commit and a hash of the source files since r3.7), a table by version — classes, timeouts,
proven median and 90th percentile, setup — which is the before/after of a revision inside one
ledger; and the lists to act on — `not proven`, `short`, `timeout`/`error`/`crashed` — with
each class's id, representative polytope (its index in `data/polys{n}`), dims, rung, seconds
and version, the first `--max-rows` (default 25; `0` = all) of each. The wrapper writes it
after each run; the file is what to look at (and to send) first.

## Reading the results

```python
import sys; sys.path.insert(0, "scripts")
from pf_outputs import load, to_operator
T = load(4)                        # {"glsms": df, "polytopes": df, "operators": df}
T["glsms"].groupby("n_basis").size()
ops = load(4, "operators")
L = to_operator(ops.terms[0])      # a PFOperator again
```

`load()` rebuilds from the ledger whenever the tables are older, so it never returns stale
data. The operators are written in the coordinates of the MUM chart in the `charges` column
(rows ℓ^(a), origin column first); `glsm` is the canonical name of the class, not a chart.
`../docs/DATA.md` describes `basis_terms`, the exact operators, for other software.

## Options of generate_pf.py

`--timeout`, `--retry [error,timeout,crashed,unproven,short,all]` (default: the first three), `--rerun`,
`--only IDS` (id prefixes, or `@file`), `--ladder fixed|cost`, `--ladder-growth r`,
`--lattice-growth r`, `--graver-order degree|anticanonical`, `--certify basis|all`,
`--cz-seed s`, `--last-resort auto|always|never`, `--limit K` (the K smallest classes: a smoke test),
`--order large` (largest first), `--max-tasks` (classes per worker before it is replaced),
`--method modular`, `--rows series`, `--geometry fm|auto|normaliz|both` (fm, the default since r3.11.77), `--goal basis|proof`, `--lattice SPEC`, `--lattice-max N`, `--lattice-step s`, `--max-unknowns N`, `--box-max`, `--k-max`,
`--macaulay off|diagnostic|rational`, `--fill-box D`, `--chart auto|mum|dense`, `--shard i/N`, and
`--classes FILE` for classes given by charge matrices (`"kind": "charges"`, with `charges`,
`mori_rays`, `negative`) — complete intersections, for instance. The rest (the MUM chart, the
chart hop, the Graver sources, novelty-first, partial records, the hand-over hook, ...):
`python generate_pf.py --help` and `../docs/options.md`.

## Assumptions

* The Picard–Fuchs code is the package `toricpf` (in `../src`, or installed): the scripts take
  the module that defines `PFIdeal`, the one that defines `solve()` and the one that defines
  `certify_fast` (the multimodular path; without it they use exact null spaces and say so).
  `export TORICPF_MODULES="pkg.a,pkg.b,pkg.c"` names the three modules explicitly.
* CYTools for the polytopes (favorability, points, normal form, triangulation).
* macOS: the script is plain bash 3.2; it keeps the Mac awake (`caffeinate -i`) while it
  runs and keeps BLAS/OpenMP single-threaded (the parallelism is one process per core).
* 4ti2 is optional. `solve()` runs its `markov` (and `graver` with `--graver-source 4ti2`) only
  for classes that need more than the Mori monomials, and only the copy installed in the
  environment it runs in (copies elsewhere on the PATH, such as Homebrew's, are ignored); a
  working `markov` makes that rung smaller, and one that fails is reported once and replaced by
  the Graver set computed in Python. The banner says which copies a run sees, and every record
  keeps it (`environment.4ti2`; the `markov` column of the `glsms` table).
