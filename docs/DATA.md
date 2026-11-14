# Reading the published data

The scans' ledgers hold, for every GLSM class of favorable reflexive 4-polytopes in `data/`, a
basis over C(z) of the Picard–Fuchs ideal of the mirror family at a point of maximal unipotent
monodromy, in coordinates z centred there, and what was proved about it. This page says what a
record contains and how to read its operators, with or without the package;
`scripts/read_pf.py` does it with the standard library alone. How the files are produced, and
the tables made from them, are in `docs/outputs.md`.

## The files

```
h11_4/
  records.jsonl                 the ledger: one JSON object per line, one or more per class
  records.shard-0-of-2.jsonl    a shard (--shard i/N): part of the same ledger
  glsms.parquet, polytopes.parquet, operators.parquet, pf_h11_4.txt, summary.json,
  verify_records.jsonl          made from the ledger (docs/outputs.md)
```

The ledgers (`records*.jsonl`, possibly gzipped) are the source of truth. A class can have
several records (a retry, a longer time limit): the one with the latest `finished_ts` counts,
and within one file a later line wins over an earlier one.

## A record

The fields a reader of the operators needs; the rest (the ladder, timings, versions, options)
is described in `docs/outputs.md` and in the docstring of `scripts/generate_pf.py`.

| field | what it is |
|---|---|
| `glsm_id` | the class's name: twelve hex digits of a hash of `glsm` |
| `h11` | h¹¹ of the hypersurface, the number h of coordinates z |
| `glsm` | the canonical charge matrix, which names the class. It is not the chart of the operators |
| `polytopes`, `representative` | the polytopes of the class (`index` in `data/polys{h11}`, `vertices`, `h21`, `lattice_index`) and the index of the one that was solved |
| `status` | `proven`, `not proven`, `timeout`, `crashed` or `error` |
| `route` | how completeness was proved: `filtration` (the counts of Corollary "cz") or `rank` (the holonomic-rank bound 2h+2) |
| `filled` | whether the basis exhibits, at every order k ≤ 3, as many C(z)-independent operators as Theorem "cz" predicts; `False` ("short"): proven by the rank route, with some low-order generators not in the basis |
| `c3` | the number of order-3 generators over C(z) (recorded once order 2 is filled) |
| `charges`, `negative` | the chart the operators are written in (below) |
| `mori_coords` | the rays of the Mori cone in the chart's coordinates |
| `basis_terms` | the operators, exactly (below); `basis`: the same, readable |
| `orders`, `z_degrees`, `n_terms` | per operator |
| `fingerprint` | canonical for the C(z)-span of the basis: two correct records of a class in one chart agree on it |

## The chart and the period

`charges` is an h × (number of points) integer matrix with rows ℓ⁽⁰⁾, …, ℓ⁽ʰ⁻¹⁾; column 0
belongs to the origin (entries ≤ 0, each row summing to 0), and `negative` lists the equation
columns, `[0]` for a hypersurface. The coordinate z_a belongs to row a. In this chart the MUM
point is z = 0, the support of the period lies in the orthant, and the fundamental period is

  ϖ₀(z) = Σ_{n ∈ ℕʰ} c(n) zⁿ,  c(n) = Π_{j ∈ negative} (−ℓ_j·n)! / Π_{i ∉ negative} (ℓ_i·n)!,

where ℓ_j·n = Σ_a charges[a][j] n_a, and c(n) = 0 when some ℓ_i·n < 0 (i ∉ negative) or some
ℓ_j·n > 0 (j ∈ negative). The quintic: `charges = [[-5, 1, 1, 1, 1, 1]]`, c(n) = (5n)!/(n!)⁵.

The class can be written in many charts. `glsm` names it; `charges` is the chart of the
operators. A solve that chose its own chart says how in `chart_choice` (for min_degree's chart,
`solve()`'s default for a polytope: the census `index`, 0 for census chart 0, and the support
degrees); with `mum_chart="census"` or a chart given as `charges=`, it records none. The
h¹¹ = 1-5 records are all in min_degree's chart (census chart 0 for 3,980 of the 6,357
classes). The 46 classes the default run left open were closed in their default run's chart,
and for the 13 of those records without a `chart_choice`, the class's default-run record,
earlier in the same ledger, has it.
Two charts of one class are related by an invertible integer change of basis of the rows,
under which the coordinates change by monomials; `scripts/compare_ledgers.py` moves a basis
from one chart into another and compares fingerprints there.

## The operators

θ_a = z_a ∂/∂z_a. `basis_terms` is a list of operators; an operator is a list of terms
`[a, b, "k"]`, with a and b lists of h non-negative integers, standing for k z^a θ^b, the
z-monomial to the left: (z^a θ^b) f = z^a (θ^b f). The coefficient k is an integer written as a
string (it can have hundreds of digits). The quintic's basis, as stored:

```
[[[[0], [4], "1"], [[1], [4], "-3125"], [[1], [3], "-6250"], [[1], [2], "-4375"],
  [[1], [1], "-1250"], [[1], [0], "-120"]]]
```

that is θ₀⁴ − z₀(3125θ₀⁴ + 6250θ₀³ + 4375θ₀² + 1250θ₀ + 120) = θ₀⁴ − 5z₀(5θ₀+1)(5θ₀+2)(5θ₀+3)(5θ₀+4),
and `basis` holds `θ0^4 - z0*(3125*θ0^4 + 6250*θ0^3 + 4375*θ0^2 + 1250*θ0 + 120)`: in the
readable strings the variables are z0, z1, … and θ0, θ1, …, numbered from 0 like the rows.

What they satisfy:

* Every operator of a record annihilates ϖ₀ to all orders; the package proves it for each by a
  certificate before the operator enters the basis. Since θ^b zⁿ = n^b zⁿ, the coefficient of
  z^m in Lϖ₀ is Σ k (m−a)^b c(m−a) over the terms [a, b, k] of L (with c(m−a) = 0 when m−a has a
  negative entry), and it vanishes for every m.
* When `status` is `proven`, the operators generate the Picard–Fuchs ideal over C(z): the left
  ideal of C(z)⟨θ⟩ of the operators that annihilate every period, whose solution space is
  exactly the span of the 2h+2 periods. Over C(z) no generator of order ≥ 4 is needed; a filled basis consists of
  C(h, 2) operators of order 2 and `c3` of order 3.
* `filled = False`: the operators still generate the ideal (the rank bound proves it), but the
  basis lacks some low-order generators; `first_K` gives, for each short order k, the least K
  for which they lie in S_K, the C(z)-span of the θ-multiples θ^d g of order ≤ K of the basis
  (none: not up to the largest K tried).
* Any other status: `basis_terms`, when present, holds the certified annihilators found before
  the class stopped. They need not generate the ideal.

## Without the package: `scripts/read_pf.py`

```bash
python scripts/read_pf.py outputs/h11_4                    # the classes by status, for each h11
python scripts/read_pf.py outputs/h11_4 --class 3f2a9c1b   # one class: chart and operators
python scripts/read_pf.py outputs --check 8                # every operator against ϖ₀, through
                                                           #   total degree 8 (exact integers)
```

A path is a ledger (plain or gzipped), a folder of ledgers or a folder of such folders.
`--check D` computes the coefficients of Lϖ₀ through total degree D exactly and reports any
that is not zero: a reader's check of the data and of the conventions above, not a proof
(that is the certificate's job). It reaches the terms of z-degree ≤ D only, and says how many
operators have terms beyond. As a module:

```python
import sys; sys.path.insert(0, "scripts")
from read_pf import load, operators, Period, residual, to_str
recs = load("outputs/h11_4")              # {glsm_id: its most recent record}
r = recs["3f2a9c1b0d4e"]
ops = operators(r)                        # [{(a, b): c}]: z- and theta-exponents, an int
P = Period(r["charges"], r["negative"])   # c(n) on demand: P.coeff(n), P.series(degree)
residual(ops[0], P, 8)                    # {} when L ϖ₀ vanishes through total degree 8
print(to_str(ops[0]))                     # expanded, z to the left of θ
```

## With the package

`scripts/pf_outputs.py` loads the ledgers as tables (`load(4)`; the package's scripts read the
ledgers unzipped) and turns stored terms back into the package's operators
(`to_operator(terms)`); `scripts/verify_records.py` proves a proven record again from the
record alone. Software that shares no code with the package can recompute the holonomic rank
from `basis_terms` (Macaulay2's `Dmodules`, Mathematica's `HolonomicFunctions`): it is 2h+2
for a proven class.
