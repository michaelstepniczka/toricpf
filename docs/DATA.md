# Reading the published data

The scans' ledgers hold, for every GLSM class of favorable reflexive 4-polytopes in `data/`, a
basis over C(z) of the Picard–Fuchs ideal of the mirror family at a point of maximal unipotent
monodromy, in coordinates z centred there, and what was proved about it. This page says what a
record contains and how to read its operators, with or without the package;
`scripts/read_pf.py` does it with the standard library alone. It also describes the class file,
which adds to each class the points behind its chart, the phase, and the intersection numbers,
c₂ and χ of each of its polytopes. How the files are produced, and the tables made from them,
are in `docs/outputs.md`.

## The files

```
h11_4/
  records.jsonl                 the ledger: one JSON object per line, one or more per class
  records.shard-0-of-2.jsonl    a shard (--shard i/N): part of the same ledger
  classes.jsonl                 the class file: one line per class, made from the ledger and
                                CYTools by scripts/export_classes.py ("The class file" below)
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
| `polytopes`, `representative` | the polytopes of the class (`index` in `data/polys{h11}`, `vertices`, `h21`, `lattice_index`) and the index of the one that was solved: the one of smallest `lattice_index`, which for five classes is a quotient ("Polytopes that share a class" below) |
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
earlier in the same ledger, has it; the class file copies it (`chart_choice_from`).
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

## The class file

`classes.jsonl` (schema `"toricpf-classes/1"`) has one line per GLSM class, open classes
included. A line repeats the class and the operators of its current record, and adds what the
records do not carry: the lattice points behind the chart's columns, the phase whose large
complex structure point is z = 0, and each polytope's intersection numbers, c₂ and χ there.
`scripts/export_classes.py` makes it from `glsm_classes.json` and the ledger with CYTools; the
ledgers stay the source of truth for the operators.

```
{"schema": "toricpf-classes/1", "glsm_id": ..., "h11": ..., "glsm": ..., "representative": ...,
 "polytopes": [{"index", "lattice_index", "h21", "vertices"}, ...],
 "pf_ideal": {"mum_point": 0, "status", "route", "filled", "c3", "fingerprint", "orders",
              "basis_terms"},
 "mum_points": [{"charges", "negative", "chart_choice", "chart_choice_from", "mori_coords",
                 "phase": {"found_by", "simplices", "heights", "two_faces", "mori_cone_cap"},
                 "polytopes": [{"index", "points", "columns_matched", "found_by",
                                "kappa", "c2_J", "chi", "checks"}, ...],
                 "checks": {"chart_relation_index", "cover_is_p_times", "record_agrees"}}],
 "provenance": {"record": {"finished_ts", "status", "toricpf", "code", "file"},
                "export": {"script", "toricpf", "code", "cytools", "topcom", "date"}}}
```

| field | what it is |
|---|---|
| `glsm_id`, `h11`, `glsm`, `representative` | as in a record |
| `polytopes` | the class's polytopes as in a record, with `h21` from CYTools (the lists in `data/` carry none) |
| `pf_ideal` | the current record's `status`, `route`, `filled`, `c3`, `fingerprint`, `orders` and `basis_terms`, copied so that one line holds everything about a class; `mum_point` is the position in `mum_points` of the chart the operators are written in |
| `mum_points` | a list with one entry, the record's chart (a later version can add the class's other phases); empty when the current record has no chart |
| `charges`, `negative`, `mori_coords` | the chart, as recorded |
| `chart_choice`, `chart_choice_from` | the record's `chart_choice` (`"record"`). Where it has none: that of the class's default-run record in the same chart (`"default-run record"`), else of another record of `generate_pf.py` in that chart (`"earlier record"`), else null |
| `phase` | the fine regular star triangulation of the representative at whose large complex structure point the chart sits: its `simplices`, its triangles on the polytope's 2-faces (`two_faces`), `heights` for it, and CYTools' Mori cone cap for it (`mori_cone_cap`); `found_by` says where it came from (below) |
| `points` | per polytope: its lattice points not interior to facets, in its own coordinates and in the order of the chart's columns, so that column j of `charges` is `points[j]`, the origin first. `columns_matched`: CYTools lists this polytope's points in another order |
| `kappa`, `c2_J`, `chi` | per polytope, for its Calabi–Yau in this phase: the triple intersection numbers J_a·J_b·J_c as `[a, b, c, value]` (0-based, a ≤ b ≤ c, the nonzero ones), the numbers c₂·J_a, and the Euler characteristic. Integers |
| `checks` | what was tested, per polytope and per chart (below) |
| `provenance` | the record the line was made from (its `finished_ts`, status, toricpf version, code version and ledger file) and the export (the script and its commit, the installed toricpf and CYTools, whether TOPCOM was at hand, the date) |

**Conventions.** J_a is the basis of H²(X, ℤ) modulo torsion dual to the chart's rows:
J_a·C_b = δ_ab for the curve classes C_b whose intersection numbers with the toric divisors are
row b, so that the toric divisor of column j ≥ 1 is D_j = Σ_a charges[a][j] J_a. For h¹¹ = 1,
`c2_J[0]` is c₂·H. A simplex is a list of five column numbers, the origin's 0 among them; a
triangle of `two_faces` is three. Triangulations with the same triangles on the 2-faces give the
same Calabi–Yau, so `two_faces` names the phase. `heights` has one height per column, and the
triangulation is the regular triangulation of these heights made star, that is with the origin's
height lowered: in CYTools, `Polytope(vertices).triangulate(heights=..., make_star=True)` with the
heights in CYTools' order of the points. It is null when CYTools' heights did not give the
simplices back. The rays of `mori_cone_cap`, like those of `mori_coords`, are in the chart's
coordinates: the ray n is the relation Σ_a n_a ℓ⁽ᵃ⁾.

**The phase.** For a polytope, `solve()` builds the chart inside the Kähler cone of CYTools'
default triangulation of the representative: the dual of its Mori cone cap, the intersection of
the toric Mori cones of the triangulations with the same 2-faces. The record keeps that cap as
`mori_coords`. The class file tries, in this order: CYTools' default triangulation
(`found_by: "default"`); the triangulation of heights h lifted from the chart, with
Σ_j charges[a][j] h_j > 0 for every row a (`"heights"`); fine regular star triangulations
listed by TOPCOM (`"search k"`). Another polytope of the class is triangulated with the
representative's simplices on its own points first (`"representative"`). It takes the first
candidate for which

1. the chart annihilates the polytope's points column by column, and the triangulation is a
   fine star triangulation of exactly those points;
2. CYTools' charge matrix annihilates the same points;
3. κ, moved from CYTools' divisor basis into the basis J_a, and c₂·J_a are integers;
4. no operator of the record fails Griffiths transversality against κ at z = 0: the z⁰ symbol
   of an order-2 operator annihilates κ, and that of an order-3 operator is apolar to it;
5. the Mori cone cap lies in the chart's orthant (a CYTools without a cap: check 4 tested at
   least one operator);
6. χ computed from κ is 2(h¹¹ − h²¹).

The fifth pins the phase: the chart's orthant then lies in the phase's Kähler cone, and the
Kähler cones of two phases share no interior.

**The checks.** Per polytope: `integral`, `transversality` (`checked`, `failed`, `vacuous`: the
operators of order 2 or 3 tested, those that fail, those with no z⁰ symbol), `chi_expected`
(2(h¹¹ − h²¹)) and `mori_cone_cap_in_orthant` are checks 3 to 6;
`c2_matches_cytools`: `c2_J`, computed from κ as c₂ = Σ_{i<j} D_i·D_j, equals CYTools'
`second_chern_class`; `riemann_roch_integral`: κ_aaa/6 + c₂·J_a/12 is an integer;
`same_two_faces_as_representative`: the polytope is in the representative's phase;
`two_faces_match_cytools`: `two_faces`, computed from the vertices, equals CYTools' simplices
on the 2-faces. Two more appear when there is something to say: `notes` (what CYTools could not
give; the value is then null) and `passed_over` (the candidates tried before the one taken, each
with the check it failed, or as the phase of an earlier candidate). Per chart: `chart_relation_index`, the index of the chart's rows in
the lattice of all relations among the points (1: a ℤ-basis); `cover_is_p_times`, for a class
with a cover and its quotient: `kappa`, `c2_J` and `chi` of the cover are p times the quotient's
(next section; null for a class of one polytope); `record_agrees`, the phase against the record:
`mori_coords` (the phase's cap and the record's are the same rays), `c3_kappa` and
`kappa_concise` (c₃(κ) and the conciseness of this κ are the record's; a record made from an
earlier record's operators carries neither, and the earlier record's are compared). An entry of
`record_agrees` is null when there is nothing to compare, and the last two also without
python-flint.

**Open classes.** A class whose current record has no chart has `mum_points: []` and
`pf_ideal.mum_point: null`. A chart for which no candidate passes is kept, with `phase: null`,
`kappa`, `c2_J` and `chi` null, and the reasons under the polytopes' `checks.passed_over`.

## Polytopes that share a class

Two polytopes are in one GLSM class exactly when their lattice points not interior to facets
are the same configuration in two lattices: the lattice Λ they span, and a finer lattice N. The
polytope in Λ is the cover, the one in N a quotient, and `lattice_index` is the index of Λ in N.
By Batyrev–Kreuzer (arXiv:math/0505432) and Haase–Nill (arXiv:math/0507500), N/Λ is the
fundamental group of the Calabi–Yau X. Among all reflexive 4-polytopes it is non-trivial for
exactly 16, where it is ℤ/p with p = 2, 3 or 5, and X = X̃/(ℤ/p) is a free quotient of the simply
connected Calabi–Yau X̃ of the cover.

**In this data.** Fourteen of the 16 are favorable, all with h¹¹ ≤ 4, and are in the data; the
two with h¹¹ = 5 are not favorable. Nine of the fourteen have a favorable cover: the class holds
the cover, which is the representative, and the quotient (one class at h¹¹ = 1, one at h¹¹ = 2,
three at h¹¹ = 3, four at h¹¹ = 4). Five have a cover that is not favorable, so that it is in no
class: the class holds the quotient alone, as its representative (one class at h¹¹ = 2 with
`lattice_index` 3, two at h¹¹ = 3 and two at h¹¹ = 4 with `lattice_index` 2). No class has more
than two polytopes, and from h¹¹ = 5 on every class has one.

**What a class shares.** The operators. On the torus, the mirror family of a quotient is an
unramified ℤ/p-cover of the mirror family of its cover. So H³ of the quotient's mirror and the
toric part of H³ of the cover's mirror are one variation of Hodge structure over ℚ, with one
Picard–Fuchs ideal over ℂ(z). It is proven once per class. Where the proof uses Iritani's mirror
theorem, the theorem is applied to the cover, whose lattice points generate its lattice.

**What it does not share.** h²¹, and the integral data. κ, c₂·J_a, χ and the genus-zero
Gopakumar–Vafa invariants of a quotient are those of its cover divided by p. The class file
gives κ, c₂·J_a and χ per polytope, in the class's chart and phase, and `cover_is_p_times`
records the comparison. The J_a are a basis of H²(X, ℤ) modulo torsion; for a quotient the
torsion is ℤ/p. Each polytope's points are listed in the order of the chart's columns: CYTools
orders a quotient's points by the quotient's own coordinates, which for five of the nine is not
the order of its cover's. The integral lattice of periods differs between cover and quotient:
the same solutions, another lattice.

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
