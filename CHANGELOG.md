# toricpf changes

Newest first.

## 1.0.0 (unreleased)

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
  h11 <= 5, one per GLSM class.
