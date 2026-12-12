# toricpf changes

Newest first.

## 1.1.0 (unreleased)

The phases of each class, and the software's DOI. Scripts and text only; the package is that of
1.0.0.
- The DOI of toricpf 1.0.0 on Zenodo, 10.5281/zenodo.25130392 (archived from the GitHub release
  v1.0.0), in `CITATION.cff` and the README's "Citing", with 10.5281/zenodo.25130391 for all
  versions.
- `scripts/wall_groups.py`: the phases grouped by Wall data (h21, kappa and c2 up to a change of
  basis, by invariants and a search for the change of basis), and whether c3 is constant on
  each group. The search goes both ways, up to entries 8 and 2,000,000 steps a try
  (`--max-radius`, `--max-nodes`), and joins phases of one orbit without a search: over the
  favorable polytopes it finds the 29, 186 and 1,186 Wall classes of arXiv:2310.06820 at
  h11 = 2, 3, 4.
- `scripts/phase_classes.py` and the kind `"triangulation"` of `generate_pf.py --classes`: the
  scan at every phase of every class. The script lists the fine regular star triangulations of
  a class's representative, groups them by their triangles on the 2-faces, and writes one entry
  per phase; the scan's worker rebuilds the entry's triangulation and calls `solve(cy=...)`, so
  the MUM chart sits at that phase's large complex structure point; `--compare` checks each
  phase's record against its class's (the fingerprint taken in the class record's chart
  included). `tests/test_phase_classes.py` runs it against the stand-in for CYTools.

## 1.0.0 (12 Dec 2026)

The first release of this repository. It starts a new history: the code was developed in a
private repository through revisions 2 to 3.11.80 (21 Oct to 10 Nov 2026), and the revision
numbers in `docs/options.md` and in the notes (r3.10g, say) refer to that history. The notes,
the development note among them (which tells that history stage by stage), are not part of
this release yet.

What it contains:
- `solve()`: a polytope (or a charge matrix) in, a generating set of the Picard-Fuchs ideal over
  C(z) out, with a proof. A ladder of ansatz rungs (the Mori rung, Markov, the Graver levels,
  the lattice powers, boxes on request) is driven by the dimensions Theorem "cz" predicts. Only
  the operators new over C(z) are certified; the toric part comes first.
- The MUM chart: for a polytope, the census chart of smallest support degree (`mum_chart=None`),
  found by a depth-first search over the census order; a class given by `charges=` keeps its
  chart.
- The multimodular backend: null spaces modulo word-size primes with rational reconstruction,
  series-free identity rows, novelty-first reconstruction, numpy rows, certificates by value,
  batch ranks by FLINT, a confirmation by a product, and incremental elimination across rungs.
- The proofs: annihilation to all orders by the certificate (the region geometry by
  Fourier-Motzkin by default, or Normaliz); completeness by the filtration (C(h,2) operators of
  order 2 and c_3 of order 3) or by the holonomic-rank bound 2h+2. Consistency checks stop a
  solve whose counts contradict the theorems. A record can be re-proven from its own lines
  (`scripts/verify_records.py`).
- Behind flags: the cost-ordered ladder, the Graver basis from 4ti2, the chart hop, the Macaulay
  step, and a hand-over hook that can stop the ladder before a large search
  (`solve(handover=)`, `generate_pf.py --handover MODULE:FUNCTION`).
- After the proof (`toricpf.analysis`): the operators, kappa and the Yukawa couplings in another
  basis of the charge lattice, CYTools' included (`change_basis`); the Yukawa couplings as
  rational functions (`yukawa_couplings`, from the Frobenius series and the discriminant
  components, checked against the first-order system the ideal implies; for one parameter
  exactly from the operator); the components of the GKZ
  discriminant (`discriminant_locus`); the Riemann symbol of a one-parameter operator
  (`riemann_symbol`); the genus-0 Gopakumar-Vafa invariants (`gv_invariants`; from a
  one-parameter operator alone, `gv_from_operator`), which reproduce the published tables;
  curve classes in another basis (`BasisChange.transform_curves`, CYTools' curve basis
  included); the inputs for cygv's `compute_gv` on the same classes (`cygv_input`) and a
  comparison of two lists (`compare_gv`). The notebook `examples/analysis.ipynb` explains and
  demonstrates them, h11 = 1 to 4, with the references they are compared with.
- The scans: `scripts/generate_pf.sh` and the steps it runs, partial records and progress logs,
  the ledger tools (merge, verify, audit, compare) and the reports.
- Installation with pip, conda (`environment.yml`) or uv; the requirements are python-flint >= 0.8
  and numpy. CI tests the pip and uv routes on every push.
- The results: the Picard-Fuchs ideals of the favorable Kreuzer-Skarke polytopes with
  h11 <= 5, one per GLSM class, all 6,357 classes proven and every proven record proven again
  from the record alone (the tables in the README). The data, with the results of the h11 = 6
  scan, are on Zenodo: doi:10.5281/zenodo.24211100.

Since 1.0.0rc3: the results read without the package, the class file with each polytope's
integral data, the final h11 = 1-5 results, a fix in `toricpf.examples`, the text brought up
to date with the code, and the data on Zenodo with the citation metadata.
- The data on Zenodo, doi:10.5281/zenodo.24211100 (CC BY 4.0): one archive for each h11 from 1
  to 6, with the ledgers, the re-proofs of `verify_records.py`, the tables and the class file;
  h11 = 6 holds the results of the scan made before the release, on pre-release versions. The
  README says so under Results, in place of the tarball on the GitHub release it had planned.
- `CITATION.cff` (GitHub's "Cite this repository": the software, with both authors' ORCIDs),
  the authors in `pyproject.toml`, and a section of the README on citing the software and the
  data.
- `scripts/export_classes.py` writes the class file `classes.jsonl` (schema
  "toricpf-classes/1"): one line per GLSM class, with its polytopes (h21 from CYTools), the
  operators of its current record, and, at the MUM point of those operators, the points behind
  the chart's columns, the phase (simplices, triangles on the 2-faces, heights, Mori cone cap)
  and kappa, c2.J and chi of every polytope of the class in the basis dual to the chart. The
  phase is the record's: CYTools' default triangulation, else the triangulation of heights
  lifted from the chart, else a search; it is accepted on six checks (the points, CYTools'
  charge matrix, integrality, Griffiths transversality against the record's operators, the
  Mori cone cap in the chart's orthant, chi) and compared with the record (`mori_coords`,
  `c3_kappa`, `kappa_concise`). A quotient's columns are matched to its points by a linear
  map, it is triangulated with its cover's simplices, and its numbers are checked to be the
  cover's divided by p. Resumable and parallel (`--cores`); `--selftest` runs every call it
  makes of CYTools on models with known numbers. `tests/test_export_classes.py` runs it
  against a stand-in for CYTools with exact geometry (`tests/standin`), and its self-test
  against CYTools where that is installed. It supersedes `export_kappa.py` for the published
  data.
- `docs/DATA.md`: "The class file" (the fields, the conventions, how the phase is found, the
  checks) and "Polytopes that share a class": Batyrev-Kreuzer's 16 polytopes with a
  fundamental group, of which 14 are in the data, 9 in a class with their cover and 5 alone as
  its representative; what a class shares (the operators) and what it does not (h21, kappa,
  c2, chi, the integral lattice).
- `docs/DATA.md`: what a record holds and how to read its operators: the chart (`charges`,
  origin column first), the fundamental period's coefficients from it, theta = z d/dz with the
  z-monomials to the left in `basis_terms`, and what `status`, `filled` and `c3` say about the
  basis.
- `scripts/read_pf.py`: the same with the standard library alone: the newest record of each
  class over plain or gzipped ledgers, the operators as dictionaries or readable strings, the
  period's coefficients, and an exact check that every operator annihilates the period through
  a total degree (`--check D`). `tests/test_read_pf.py` checks it against the package.
- `toricpf.examples.read_polys` parsed a line of data/'s lists with `json.loads`, but the lists
  hold Python tuples (`[(1, 0, 0, 0), ...]`), so `ks_polytopes(h11)` raised on every shipped
  list; it now uses `ast.literal_eval`, and a test reads polys1.txt and polys2.txt. The scans
  read the lists with their own parser and were not affected. The lists carry no `favorable=`
  field, so `ks_polytopes` returns all of their polytopes; `data/README.md` and the docstring
  say so and describe the files' format.
- The notebooks re-run with their outputs. The quickstart solves the quintic again (its first
  cell had held a leftover three-dimensional test polytope, on which the solve stopped), THIN5's
  timings have a section of their own, and its loop over data/ skips a polytope that is not
  favorable.
- The README's tables from the final ledgers of the h11 = 1-5 rerun (`results_table.py`).
- The docs, docstrings and comments checked against the code: the certificates' region geometry
  is Fourier-Motzkin by default, PyNormaliz an alternative (the package README, the install
  section, `docs/multimodular.md`, which also had numpy rows as dropped); series rows against
  identity rows in `toricpf.ideal`'s docstring and the guide (the unisolvence depth, thin
  supports and the dense chart concern series rows only); min_degree's chart is `solve()`'s for a
  polytope (`mum_setup`, `from_cytools`); partial records, the default since r3.11.79, no longer
  called a draft; what is cached between solves (the guide); references to private design notes and to
  the development package's scripts made generic; the register's stale plans and labels
  (`docs/options.md`); the tests listed in the README; which polytope lists `data/` holds
  (h11 = 1-7, every polytope); the output fields `seconds`, `peak_rss_mb`, `progress` and
  `partial` (`docs/outputs.md`).
- `scripts/README.md`: the wrapper is `generate_pf.sh` (its commands said `./generate_pf`), the
  folder layout (git ignores `outputs/`), what the release's run did with the classes the default
  run left open, and that toricpf uses only its environment's 4ti2.
- `scripts/generate_pf.sh`: `CONDA_ENV` can be set for one run (`CONDA_ENV=toricpf-1`); the banner
  names the active conda environment and the 4ti2 programs toricpf sees; the test of the 4ti2 on
  the PATH and its hiding (`HIDE_4TI2`) are gone, since toricpf never runs a copy outside its
  environment.
- The README's sentence on the charts, from the final records: every h11 = 1-5 record is in
  min_degree's chart, census chart 0 for 3,980 of the 6,357 classes; `docs/DATA.md` on
  `chart_choice`, and on the 13 records made from an earlier record's operators, which keep its
  chart and record none.
- `toricpf.export` removed (scripts that had Macaulay2's Dmodules or Mathematica's
  HolonomicFunctions recompute the holonomic rank): it had no tests, and nothing in the package
  or the scripts used it. `docs/DATA.md` describes `basis_terms`, which such software can read.
- `examples/examples.ipynb`: two leftover cells removed, and the meaning of `negative=` (the
  equation columns, and the period's formula with them) said where the Hulek-Verrill family
  is introduced.
- The size cap's memory, from the release's run: a class whose largest search came near
  12000 unknowns peaked at about 7 GB (up to 18 GB), not "about 1 GB" as `solve()`'s
  docstring, `generate_pf.py --max-unknowns`, `scripts/README.md` and `docs/options.md` said;
  the incremental state's 2 d^2 words (at most `incremental_mb`) are no longer described as
  the peak.

1.0.0rc3 (11 Nov 2026): the results say which run proved each class. Scripts only; the package
is that of 1.0.0rc2.
- `_common.provenance` reads off a record's options and environment whether it was made by
  `generate_pf.py` with its default options (any time limit), with other options, or by a tool
  outside this package; the `glsms` table has it as a column, and the text view marks the
  records that a default run did not make.
- `results_table.py` writes two tables: the results, from each class's current record (proven,
  split by that provenance; re-proven by `verify_records.py`; filled, short, c3 > 0, open), and
  the default run, from each class's newest default record (proven within the first time limit
  or a longer one, capped, timed out, not proven, errors; median, 90th and 99th percentile and
  largest seconds of a proven class; the largest peak memory). A record that says proven but
  fails `_common.proof_problems` counts as open and is named. `--limit` sets the first limit
  (7200 s).
- `verify_records.py` names in each line the record it verified (`record_finished_ts`), and
  verifies a class again when its current record is newer than its line (a record merged in
  from a retry or from another tool).
- `merge_ledgers.py` writes the source file's name into a merged record (`merged.from`), not
  its path: records name no paths.

1.0.0rc2 (11 Nov 2026): the package is about the ideal over C(z) only.
- The polynomial ideal over C[z]<theta> left the package: the completion of the initial forms
  (`solve(initial_forms=True)`, formerly `saturate=`; `--initial-forms`), the z-adic
  saturation (`PFIdeal.saturate`), the Hilbert function of the initial forms
  (`hilbert_function`, `indicial_ideal`, and its line in `report()`), `check_indicial`,
  membership with polynomial multipliers (`contains`, `in_span`, `redundant`,
  `seed_gkz(check_contained=)`), and the Macaulay step's polynomial level
  (`macaulay="polynomial"`, `macaulay_zdeg`). None of them was on the path of `solve()`'s
  answer; the bases and fingerprints of the stored models are unchanged.
- So did the entry points from before `solve()` (`run_cytools`, `run_from_data`,
  `run_from_operators`) and the Hulek-Verrill example notebook, which read the Hilbert
  function throughout; the Hulek-Verrill family stays as a stored model, in the tests and in
  `examples.ipynb`.
- `solve(confirm=True/False)`, the name of `rank_certificate=` before the release, raises
  TypeError (a string `confirm=` is the backend's, as before).
- `environment.yml` installs python-flint 0.9.0 from PyPI.
- The certificate's cosets: `_integer_kernel` checks that FLINT's Hermite transform is
  unimodular and that its rows beyond the rank are the kernel, and raises otherwise (a silent
  error there would lose cosets); `tests/test_coset_geometry.py` compares the coset lists with
  brute force (the vertices of each region and the extreme rays of its recession cone, with
  neither Fourier-Motzkin nor a Hermite form) on X30, H5 and THIN5, and `_integer_kernel` with
  random matrices. From a release review's check of the certificate.

From the release reviews (11 Nov 2026, after 1.0.0rc1's text pass):
- A proven record must carry its proof (operators, a known route, the filtration's or the
  bound's numbers, its own class's matrix); the ledger tools refuse or flag one that does not.
- `compare_ledgers.py` compares fingerprints across charts, by moving one basis into the
  other's chart.
- Records name versions, not machines or paths (`environment`; 4ti2 as `{markov, graver,
  version}`), write `basis` expanded, and keep `star` and `kappa_concise`; workers import
  CYTools before their first class, and the run warns when the installed version does not
  name the checkout (an editable install keeps the version of its last install).
- The class API tests condition (a) itself (the support cone inside the orthant) instead of
  the dimension of its part in the orthant; `solve(cy=)` and `from_cytools` check
  favorability, as `solve(points=)` did; `verify_records.py` counts order 4 at h11 = 1.
- For a complete intersection, PROVEN is stated as conditional (the notes prove the
  comparison with the Picard-Fuchs ideal for hypersurfaces).
- The hand-over hook has a stated contract (`state["api"]` = 1; any dict stops the ladder; JSON
  only; the core's keys win); an unknown keyword of `solve()` is named as such.
- The notebooks' stored outputs are cleared (they held the author's paths); a test keeps paths
  out of them. `toricpf.analysis` is a provisional API. `bench_ladder.py --box-max` defaults to
  0. Internal references and stale statements went from the docs and docstrings.
