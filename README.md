# toricpf

Picard–Fuchs ideals of toric hypersurface Calabi–Yau threefolds about a point of maximal
unipotent monodromy, reconstructed from the power series of the fundamental period, together
with a **proof** that what was found is the whole ideal over C(z).

```python
import toricpf

I = toricpf.solve(points=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,1,2],[-2,-2,-3,-2]])
I.setup["cz"]["basis"]      # the proven generating set over C(z); also I.cz_minimal()
```

This is release 1.0.0 (December 2026): the code, and the Picard–Fuchs ideals of the
favorable Kreuzer–Skarke polytopes with h¹¹ ≤ 5, one per GLSM class, all 6,357 classes proven
([Results](#results)): 6,311 by the default run, 34 with other options, and 12 with operators
found by a tool outside this package.

`solve` builds a chart in which z = 0 is a MUM point, seeds the GKZ box operators, and widens
the ansatz order by order towards the dimensions Theorem "cz" predicts (C(h,2) operators of
order 2, then c₃ of order 3) until a generating set over C(z) is proven; it then prints one
PROVEN line. The only assumption on the polytope is **favorability**. A charge matrix works too
(`solve(charges=Q, mori_rays=rays)`), including complete intersections (`negative=(0, 1, ...)`):
there the certificates and the rank bound are the same, but the notes prove that the ideal found
is the Picard–Fuchs ideal for hypersurfaces only, so for a complete intersection PROVEN is
conditional ([guide](docs/guide.md#complete-intersections-and-which-mori-cone)).

## Install

Everything, CYTools included, goes into a new conda environment called `toricpf`, which
leaves your other environments alone. From the repository root:

```bash
conda env create -f environment.yml
conda activate toricpf
```

Or, in an existing environment with Python ≥ 3.10:

```bash
pip install -e ".[all,test]"
```

[uv](https://docs.astral.sh/uv/) works the same way: `uv pip install -e ".[all,test]"` installs
into the active conda or virtual environment. Without conda, `uv venv` makes a `.venv` in the
repository, which `uv pip install -e ".[test]"` then fills (run `.venv/bin/python`, or activate
it). There is no lock file: the package pins nothing beyond python-flint ≥ 0.8 and numpy, and
each scan record stores the versions it ran with (Python, python-flint, numpy, sympy, CYTools,
4ti2, toricpf), the commit and a hash of the package's source.

The requirements are **python-flint ≥ 0.8** (0.8 is the newest on conda-forge) and **numpy**;
`environment.yml` installs python-flint 0.9.0 from PyPI, the version the published results ran
with. The
extras are `cytools` (polytopes in; it brings its own dependencies), `normaliz` (PyNormaliz,
an alternative to the built-in Fourier–Motzkin for the certificates' region geometry),
`display` (sympy, factored printing) and `test`.

toricpf computes Graver sets itself. For Markov bases it uses 4ti2's `markov` program, but only a
copy installed in the environment toricpf runs in (`environment.yml` installs conda-forge's);
copies elsewhere on the PATH, such as Homebrew's, are ignored. Without one, the Graver set takes
the Markov basis's place, and a 4ti2 that fails is reported once and replaced the same way.

## Start here

* **`examples/quickstart.ipynb`**: put the points of a polytope in the first cell and run it
  (the default is the quintic's polytope). It can also run over the lists in `data/`.
* **`examples/examples.ipynb`**: a tour of the stored models in `src/toricpf/examples.py`: the
  octic against its published operators, the Hulek–Verrill family (a complete intersection),
  step by step, and P⁵[3,3].
* **`docs/guide.md`**: choosing the ansatz, reading the output when something does not close,
  thin supports, what costs time.

## What each run proves

| check | statement | method |
|---|---|---|
| annihilation | every operator of the basis kills ϖ₀ **to all orders** (a proof, or a witness N where it fails) | the recurrence of the closed form, region by region: `certify` |
| completeness over C(z) | the basis has C(h,2) independent operators of order 2 and fills I_≤3 (Corollary "cz"), or its ideal has holonomic rank ≤ 2h+2, hence equals I_PF and its solution space is exactly the span of the periods | `CzBasis`, `holonomic_rank_bound` |

Everything is over C(z): the polynomial ideal over C[z]⟨θ⟩ — the initial forms at z = 0,
their Hilbert function, saturation — is not part of the package.

The rank and dimension checks are evaluated at an integer point modulo a 61-bit prime. Both
need only *lower* bounds on ranks over C(z), and specialization never raises a rank, so a
check that reaches the predicted value is a proof; an unlucky point can only make it fail.

A proven class is **filled** when its basis has every order at its target (the filtered basis:
C(h,2) operators of order 2 and c₃ of order 3), and **short** when it is proven by the
holonomic-rank route with an order still short: a complete generating set, some of whose
low-order generators are not exhibited. `solve()` runs until the basis is filled
(`goal="basis"`); `goal="proof"` stops at the first proof.

## After the proof

`toricpf.analysis` works on a `solve()` result (docs/guide.md, "After the proof"; the notebook
`examples/analysis.ipynb` explains and demonstrates each function). Its API is provisional in
1.0: the functions stay, their tuning keywords may change.

```python
from toricpf import analysis
B = analysis.change_basis(I, cy)                # the operators and κ in CYTools' basis (or any charge matrix)
Y = analysis.yukawa_couplings(I, kappa=kappa)   # K_ijk(z) = P_ijk / Q_ijk, K(0) = κ
D = analysis.discriminant_locus(I)              # the components of the GKZ discriminant
print(analysis.riemann_symbol(I))               # one parameter: the local exponents
n = analysis.gv_invariants(I, kappa=kappa)      # genus-0 Gopakumar–Vafa invariants
B.transform_curves(n)                           # their classes in CYTools' basis
```

The Yukawa couplings agree with the published ones for the quintic, P⁵[3,3] and the octic
X₈(1,1,2,2,2), the discriminant components with the octic's Δ and 1 − 4y, and the
Gopakumar–Vafa invariants computed from them with the published tables (2875, 609250, …;
the octic's 640, 4, 10032, 72224, …); `cygv_input` and `compare_gv` compare them with cygv, the
HKTY procedure that CYTools' `compute_gvs` uses. At h¹¹ = 4, (P¹)⁴[2,2,2,2] gives its 20 couplings
as rational functions; where the principal discriminant component is too large to interpolate
(the Kreuzer–Skarke examples at h¹¹ = 4, 5, Hulek–Verrill), the series and the invariants still
work.

## Results

One `solve()` per GLSM class of favorable polytopes from the Kreuzer–Skarke lists in `data/`
(`scripts/generate_pf.sh`; classes by `scripts/glsm_classes.py`):

<!-- results:begin -->
The results (the newest record of each class):

| h11 | classes | proven | default run | other options | other tools | re-proven | filled | short | c3 > 0 | max operators | open |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 4 | 4 | 0 | 0 | 4 | 4 | 0 | 0 | 1 | 0 |
| 2 | 35 | 35 | 35 | 0 | 0 | 35 | 35 | 0 | 35 | 2 | 0 |
| 3 | 240 | 240 | 240 | 0 | 0 | 240 | 240 | 0 | 69 | 5 | 0 |
| 4 | 1181 | 1181 | 1180 | 1 | 0 | 1181 | 1181 | 0 | 147 | 9 | 0 |
| 5 | 4897 | 4897 | 4852 | 33 | 12 | 4897 | 4897 | 0 | 167 | 14 | 0 |

The default run (the newest record of each class made with the default options):

| h11 | run | proven | longer limit | capped | timeout | not proven | error | median s | p90 s | p99 s | max s | max MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0.1 | 0.1 | 0.1 | 0.1 | 247 |
| 2 | 35 | 35 | 0 | 0 | 0 | 0 | 0 | 0.1 | 0.1 | 0.2 | 0.2 | 251 |
| 3 | 240 | 240 | 0 | 0 | 0 | 0 | 0 | 0.2 | 0.5 | 4.7 | 9.1 | 493 |
| 4 | 1181 | 1180 | 0 | 1 | 0 | 0 | 0 | 0.6 | 2.7 | 71.0 | 1305.4 | 8638 |
| 5 | 4897 | 4852 | 0 | 44 | 1 | 0 | 0 | 4.9 | 25.8 | 234.5 | 1801.1 | 18657 |

Written by `scripts/results_table.py` on 2026-11-13 from the ledgers. Which run proved a class: "default run", `generate_pf.py` with its default options; "other options", `generate_pf.py` with other options; "other tools", operators found by a tool outside this package. Whichever run found the operators, the proof is the same: their certificates and the counts of Theorem "cz" (or the rank bound). "re-proven": the proven records that `scripts/verify_records.py` proved again from the record alone. "filled": the filtered basis exhibited (every order at its target over C(z)); "short": proven by the holonomic-rank route with an order short; "c3 > 0": classes that need order-3 generators over C(z). In the default run, "longer limit": proven only with a time limit above 7200 s; "capped": stopped at the size cap of one search (`max_unknowns`); the seconds are the proven classes'; "max MB": the largest peak memory of a class. Proven with operators found by other tools, h11 = 5: `1af4f07ad706`, `2b5cbf7373b3`, `55ba90d91e04`, `56fd2f61749c`, `6a34177d381b`, `73abd3282bcc`, `74390c7017a2`, `7d754005bbc6`, `7e9525ac9cdb`, `a2514800486f`, `c1b0179320b8`, `f5c36763e4e0`; Proven with other options, h11 = 4: `162f05572308`; Proven with other options, h11 = 5: 33 classes.
<!-- results:end -->

The first table counts each class by its current record and says which run proved it:
`generate_pf.py` with its default options, `generate_pf.py` with other options (a larger size
cap, say), or operators found by a tool outside this package (the development package's
targeted searches, for the few classes whose missing operator lies beyond the ladder's rungs).
The proof does not depend on which run found the operators: it is their certificates and the
counts of Theorem "cz", and `scripts/verify_records.py` proves every proven record again from
the record alone. The second table is the default run by itself: the same options for every
class, with one time limit (and a longer one for classes retried after a timeout, in the
column "longer limit"), so its counts and times describe the defaults.

The data are on Zenodo, [doi:10.5281/zenodo.24211100](https://doi.org/10.5281/zenodo.24211100)
(CC BY 4.0), in one archive for each h¹¹ from 1 to 6: the ledgers (one JSON record per class:
the class, its polytopes, the chart, the proven basis with exact coefficients, the route of the
proof, timings, the code version), the re-proofs of `scripts/verify_records.py`, the tables made
from the ledgers (`glsms`, `polytopes`, `operators`, and a text view) and the class file (each
class's points, phase, κ, c₂ and χ). h¹¹ = 6 holds the results of the scan made before this
release, on pre-release versions of toricpf; it is not part of the tables above.
`docs/outputs.md` describes the files, and `scripts/pf_outputs.py` loads the tables
(`load(5, out_dir=...)`, the folder the archives were unpacked into). `docs/DATA.md` says how to
read a record's chart, period and operators, and `scripts/read_pf.py` does it with the standard
library alone, checking every operator against the period. A class the ladder leaves open is
recorded as such: its record says exactly what it lacks (the operators found, and which orders
are short), and a proven one carries its proof.

## Scans

```bash
cd scripts
./generate_pf.sh 1 5 8          # h11 = 1..5 on 8 processes; stop and rerun at any time
```

Finished classes are never redone; `--retry`, `--only`, `--shard` and the options of `solve()`
are in `scripts/README.md` and `python scripts/generate_pf.py --help`. For a polytope, `solve()`
takes the MUM chart of smallest degree on the period's support among the first 200 charts of
the census (`mum_chart=None`), and the published h¹¹ = 1-5 records are all written in that
chart: census chart 0 for 3,980 of the 6,357 classes, another census chart for 2,377
(`chart_choice` says which; `docs/DATA.md` has the details). `mum_chart="census"`
(`--mum-chart census`) gives census chart 0, the chart of the ledgers computed before 4 Nov.

Which options belong to the default pipeline and which are alternatives, experimental or
research tools, with what decided each: `docs/options.md` (the register; a test keeps it
complete).

## The multimodular backend

`solve()` uses it by default: null spaces modulo word-size primes with rational reconstruction,
series-free rows (`rows="identity"`, so a thin support cannot produce false operators), and
faster certificates, with the same proofs. By default it runs in one process and one FLINT
thread, so that many solves can run side by side, one per polytope. For one large solve, add
worker processes and FLINT threads, one per CPU:

```python
toricpf.solve(points=P, workers="auto", threads="auto")
```

On THIN5 that takes the solve from 27.8 s to 17.7 s on an M-series Mac. `method="modular"` is
the original path. The defaults are `toricpf.driver.SOLVE_DEFAULTS`; the backend is loaded on
first use, never on import, and `toricpf.multimodular.enable(...)` sets its settings for
everything built afterwards, `solve()` included. See [docs/multimodular.md](docs/multimodular.md).

## Repository layout

```
src/toricpf/   the package; src/toricpf/README.md says what each file does
examples/      quickstart.ipynb, examples.ipynb, analysis.ipynb
data/          polys1.txt, polys2.txt, ...: Kreuzer-Skarke polytopes by h11 (data/README.md)
scripts/       the scans (generate_pf.sh and the steps it runs; scripts/README.md), the ledger
               tools, single classes and benchmarks, read_pf.py (the records without the
               package), export_classes.py (the class file: each class's points, phase,
               kappa, c2 and chi), compare_mathematica.py (operators from another program
               against toricpf's answer)
tests/         pytest; the slow tests need --runslow
docs/          guide.md, multimodular.md, outputs.md (the scans' records and tables),
               DATA.md (reading the records, with or without the package, and the class
               file), options.md (the register of options)
```

The notes that state and prove what the code uses (the PF-ideal note, the algorithm note, the
multimodular note, the development history) are not part of this release yet; each joins the
repository when it is ready. The docstrings and docs cite their statements by name (Theorem
"cz", Lemma 'forced', ...).

## Tests

* `pytest`: the fast tests (about a minute with python-flint; a few minutes on a slow machine).
* `pytest --runslow`: everything.
* `pytest --nbmake examples/`: run the notebooks.

* `tests/test_basics.py`: the period, operator algebra, parsing, changes of chart, certificates,
  the package's public names, the backend loading on first use.
* `tests/test_examples.py`: the documented answer for every stored model (formerly the
  integration test), and the reader for `data/`.
* `tests/test_multimodular.py`: the multimodular backend against the existing path, setting by
  setting, and PyNormaliz against the built-in polyhedral code (skipped without PyNormaliz).
* The ladder and its options: `test_ladder.py` (the rungs as monomial sets),
  `test_proof_routes.py`, `test_novelty_first.py`, `test_graver_whole.py`,
  `test_mixed_ansatz.py`, `test_targeted_sets.py`, `test_handover.py`, `test_checkpoint.py`;
  the MUM charts: `test_chart_search.py`, `test_chart_hop.py`.
* The proofs: `test_coset_geometry.py` (the certificate's cosets against brute force),
  `test_safeguards.py`, `test_linalg.py`.
* `test_analysis.py` (`toricpf.analysis` against published results); `test_scripts.py` and
  `test_read_pf.py` (the scripts on records); `test_export_classes.py` (the class file, against
  a stand-in for CYTools with exact geometry, `tests/standin`); `test_register.py`
  (`docs/options.md` names every option).

CI runs the fast tests on every push (Linux, Python 3.10, 3.12 and 3.14; once more with every
extra, once with the oldest python-flint allowed, 0.8.0, and once installed with uv), and the
slow tests, the notebooks and macOS weekly.

## Versions

There is one version, `toricpf.__version__`, taken from the git tags by hatch-vcs: a release
is tagged `v1.0.0`, and installs between tags report e.g. `1.0.1.dev4+g1a2b3c4`, the commit.
`solve()` prints it. An editable install fixes the version when it is installed; reinstall
(`pip install -e .`) after tagging to refresh it.

## Citing

The software: Michael Stepniczka and Sören Kotlewski, *toricpf*, version 1.0.0,
[doi:10.5281/zenodo.25130392](https://doi.org/10.5281/zenodo.25130392) (`CITATION.cff`, GitHub's
"Cite this repository"); [doi:10.5281/zenodo.25130391](https://doi.org/10.5281/zenodo.25130391)
stands for all versions and resolves to the latest. The data are cited separately: Michael
Stepniczka and Sören Kotlewski, *toricpf 1.0.0 data*,
[doi:10.5281/zenodo.24211100](https://doi.org/10.5281/zenodo.24211100).

## License

GPL-3.0-or-later (LICENSE).
