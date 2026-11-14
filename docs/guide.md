# Using toricpf: the details

> Timings below that mention the *test backend* were measured with a slow pure-Python
> stand-in for python-flint, not the real library; re-measure before quoting them.

## What is proved for each run

| check | statement | method |
|---|---|---|
| annihilation | every operator of the basis kills ϖ₀ **to all orders**, via the recurrence of the closed form — a proof, or a witness `N` where it fails | `certify(g)`; `solve` certifies the basis only |
| completeness over C(z), first form | the basis contains C(h,2) independent operators of order 2 and fills I_≤3 (Corollary "cz"), so it generates I_PF | `CzBasis`, `cz_generator_counts()` |
| completeness over C(z), second form | the ideal generated has holonomic rank ≤ 2h+2, hence *equals* I_PF and its solution space is exactly the span of the periods | `holonomic_rank_bound(ops=...)` |
| the chart | the orthant contains the support cone (a) and the Mori cone (b); the principal discriminant stays away from 0 | `support_in_orthant` (the class API refuses a chart without (a)), `check_mum_basis`, `discriminant_meets_origin` (`diagnostics=True`); `star_condition` tests (⋆) of Theorem "the interior identity in a nef chart", which each record keeps as `star` |

`solve` stops on whichever of the two completeness proofs succeeds first, and confirms a
filtration proof with the rank bound (which then succeeds at K = 3, at negligible cost;
`rank_certificate=False` skips it, for measurements).
The note's Section "The computation, step by step" has every stage as pseudocode, with
what each one is needed for.

The rank certificate and the C(z)-counts are evaluated at an integer point modulo a
61-bit prime. Both need only *lower* bounds on C(z)-ranks, and the rank of a
specialization never exceeds the generic rank, so a check that reaches the predicted
value is a proof; an unlucky point can only make it fail, never pass falsely.

## Choosing the ansatz

`search(k, zdeg)` takes an integer `D` (a box, |a| ≤ D) or an explicit set of exponents
(the Markov/Graver monomials). They are incomparable: a box is nested in `D` and so can be
grown, but reaches nothing above degree `D`; a Markov/Graver set is sparse but spread over
high degrees — for the five-ray example its 27 monomials run to degree 10, and a box
containing it would need 1001. Use `box_monomials(h, D, extra)` for the union, nested in
`D`. At a fixed order the successive z-bounds must be nested *and of one kind*.

**Do not stop when "nothing new appears."** That only says "nothing new in this box".
Stop on `cz_generator_counts()` / `rank_certificate()`. Two cautionary runs, both in the
note: the X₃₀ box sweep adds 0,2,2,1 operators at order 2 and looks convergent, but
dim S₂ = 5 < 6 and the sixth order-2 operator has z-degree 4; and the five-ray example
with a genuine Markov ansatz is exhausted at orders 2–5 yet is two order-3 generators
short.

## When the rank bound is not 2h+2

| rank bound | diagnosis | fix |
|---|---|---|
| = 2h+2 | done: the ideal generated is I_PF over C(z) | — |
| > 2h+2 | operators genuinely missing | widen the ansatz |
| `None` | operators genuinely missing, and the generators' principal symbols share a zero, so no K_max can give a bound (the Mori rungs of FIVE_RAY and X30: the zero is the circuit of an edge through its midpoint, a Markov move the rays miss) | widen the ansatz (the Markov rung) |

Over C(z) only orders 2 and 3 matter: by Corollary "cz" a generator of order ≥ 4 is
*never* needed. The ladder escalates the z-monomials until the basis fills the filtration
or the rank bound reaches 2h+2, and that is all `solve()` does. The polynomial ideal over
C[z]⟨θ⟩ — its initial forms at z = 0 and their Hilbert function (1,h,h,1,0), which can
need operators of order 4 or 5 and a z-adic saturation — is a different problem, and not
part of this package (since 1.0.0rc2).

### Two sufficient conditions, and the ladder stops on either

`solve` keeps a `CzBasis`: the echelon forms of S_k = span{θ^d g : ord g + |d| ≤ k},
k ≤ 3, at one integer point mod p, updated as each operator is found (an operator is kept
iff it adds a C(z)-direction). The ladder ends when the basis fills the filtration —
dim S₂ = C(h,2) and dim S₃ = C(h+3,3) − (2h+2), Corollary "cz" — or, once order 2 is
filled, when the rank bound on the basis (plus any higher-order GKZ seeds) reaches 2h+2.
Order 3 is not searched before order 2 is filled, and not at all when c₃ = 0.

`holonomic_rank_bound` searches K upward from the *lowest* generator order present. The
bound C(K+h,h) − dim S_K is valid at every K where the symbol condition holds; S_K merely
omits generators of order > K, which weakens the bound without invalidating it. For a
complete set of order-2 operators the condition already holds at K = 3, since their
symbols generate Ann(κ) and (Ann κ)_d is everything for d ≥ 4. Searching downward from the
highest order instead is both slower and wrong in an avoidable way: a model whose GKZ seeds
include a high-order box (order 7 for the h¹¹=5 weighted model with ℓ⁽¹⁾ = (−6;−1,0,0,2,3,1,1,0,0))
put the whole range above the default `K_max` and ran the loop zero times, returning None
at every rung and driving the ladder out to the Graver set for nothing.

**The rank bound is the verdict on completeness, not the filtration counts.**
`cz_generator_counts()` asks whether the θ-multiples of the generators of order ≤ k
already fill I_≤k — sufficient for generating I_PF but *not necessary*, since a missing
low-order element can arise from cancellation among multiples of higher-order generators.
The five-ray example with Markov ∪ Mori is exactly that: dim S₃ = 24 < 25, yet the rank
bound is 10, so the ideal is I_PF.

### Thin supports: false operators, and the chart where they cannot occur

This section is about series rows (`method="modular"`, or the multimodular backend with
`rows="series"`). `solve()`'s default, identity rows, takes its rows from the certificate's
identity at points of each region, with no depth, so a thin support cannot make it return a
false operator; every operator is certified all the same.

With series rows the search stops adding rows at max|a| + u_k, with u_k the unisolvence depth for degree k
= the order. That is exact for a one-term operator but only a heuristic for several terms:
the identity an operator Σ z^a P_a must satisfy also carries the ratios c(N)/c(N−a),
whose degree adds to k, and on a thin support the extra degree can first be tested very
deep. The model with points (1,0,0,0),(0,1,0,0),(0,0,1,0),(−1,0,−1,0),(−3,−3,−2,0),(0,0,0,1),
(−4,−4,−3,−1) (`EXAMPLES["THIN5"]`) has n₀ = k first at |n| = 26k in its MUM chart, and its
Graver rung returned order-2 operators that vanish on every row the search used and
first fail at |N| = 82–88 (18 of the 22 it returned, in the end). The driver then reported dim S₂ = 11 > C(5,2), because it had
offered them to the basis before certifying them.

Now `solve` uses `search_certified`: every operator is certified the moment it is found;
a failure is located (`failure_depth`), the round's operators are taken back, and the
search's own kernel is continued to rows past the failure (the true operators all lie
in it, so this costs the new layers times dim K, not a new null space on every column).
Once a run has produced a false operator, later candidates are screened by a 30-layer
residual scan before the (slower) certificate. Only proven annihilators reach the basis, and a dimension
above Theorem "cz"'s target raises an error (it can then only mean the hypotheses fail).

The chart where this cannot happen: when the support cone is simplicial and unimodular,
`support_chart(Q)` returns Q′ = R·Q with R its extreme rays, in which the support is the
**whole** orthant (u₂ = 2 for THIN5, against ≈ 52 in the MUM chart). It satisfies (a) but
not (b), so it is for the answer over C(z), which is chart-independent; transport with
`PFOperator.change_chart(chart_change_matrix(Q′, Q_mum))`. (For THIN5 itself it is not a
shortcut: the operators have z-degree up to 9 there.) It also explains the other thin
cases: X₃₀'s MUM-chart support cone has rays of degree 15, 38, … (hence nothing below
|n| = 15). The older route `from_cytools(cy, chart="dense")` uses CYTools' own chart.

## Worked examples

| model | h | result |
|---|---|---|
| quintic P⁴[5] | 1 | 1 operator of order 4, rank 4 |
| P(1,1,2,2,2)[8] | 2 | 2 operators (orders 2, 3), rank 6 |
| (P¹)⁴[2,2,2,2] | 4 | 12 order-2 operators of z-degree 1, C(z)-minimal 6, c₃ = 0, rank 10 — reproduces HKTY's published system including the box operators θ_a² − z_a(2Σθ+1)(2Σθ+2) |
| five-ray (h¹¹=4, 5 Mori rays) | 4 | Graver ansatz: rank 10. Markov monomials **alone**: exhausted at orders 2–5, rank 12. Markov ∪ Mori (10 monomials): rank 10, proven complete |
| P(1,2,3,12,18)[36] | 5 | one MUM chart, Mori cone the orthant; GKZ seeds of orders 2,2,2,2,7; the Markov rung (12 monomials) fills order 2 with c₃ = 0, so **ten order-2 operators generate I_PF** and no order-3 search is done; rank 12 = 2h+2. The order-7 GKZ box is redundant, though not by a right factorization through any single one of them. 88 s with the old driver, 8.8 s with the new one on the slow test backend (a few seconds with python-flint) |
| THIN5 (points above) | 5 | MUM-chart support thin in the z₀ direction (n₀ = k first at |n| = 26k); the Mori ∪ Markov rungs give 8 of the 10 order-2 directions; the first driver's Graver rung returned four **false** order-2 operators, now caught by `search_certified`. With `search_certified` it closes on the Graver rung (18 of 22 false there, deepened past |N| = 88): **ten order-2 operators**, c₃ = 0, rank 12. Three of the ten are long (162–217 terms) and stay long in the support chart |
| X₃₀ ⊂ P(1,2,2,10,15) (Mori cone of index 2) | 4 | with series rows: 11 operators found in a dense chart, rank 10, transported to the MUM chart: C(z)-minimal 6 + 3 |

## Cost, and what is cached

**What the default run does not compute.** Measured on the h¹¹ = 5 model, old driver:

| step the old driver did | time | needed over C(z)? |
|---|---|---|
| the Graver set, up front in `mum_setup`, by a quadratic scan | 40.4 s | no — the ladder never reached it. Now computed only when its rung is reached, by a linear scan: 0.2 s |
| `cz_minimal` in the report, out to the order of the order-7 seed | 37.8 s | no — by Corollary "cz" nothing above order 3 is needed once the filtration is filled. Now 0.1 s |
| the order-3 search on every rung | 139 s on the test backend | no — c₃ = 0 |
| `certify_all` over all 18 polynomial generators | 4.3 s | only the 10 of the basis |
| `seed_gkz` testing each box operator for membership in the polynomial span of the earlier seeds | 175 of 200 s on the five-ray model (two order-5 boxes) | no — a C[z] tidiness check, gone since 1.0.0rc2 |
| completion of the initial forms, Hilbert function | — | no (C[z]); not part of the package since 1.0.0rc2 |

The first two are pure Python, so their cost is the same with python-flint: that is
where most of the 88 seconds went.

**What is cached.** The caches of a solve — period coefficients (`GLSMPeriod._c`), the
support layers, the θ-multiples, the gauge tables, the unisolvence depths — live on the
objects that `solve()` creates, and `exponents_of_degree` is memoized (pure combinatorics).
The multimodular backend also keeps tables per process that outlive a solve: factorials
modulo its primes, its worker pools, and the coset geometry of the certificates' regions
(keyed by the region's inequalities), so a second solve in the same process can reuse some
work. The release's rerun ran a new process per class (`--max-tasks 1`): its timings are
cold starts.

Three things drive the cost:

| | |
|---|---|
| **columns** | #z-monomials × #θ-monomials at that order. The Mori rung is O(h) monomials; a box \|a\| ≤ D is C(D+h,h) — this is where a wide ansatz gets expensive, and why the ladder tries the cheap rungs first |
| **rows** | with series rows, the unisolvence depth, found automatically (identity rows, the default, have none). A *thin* support is what makes such a search slow: in the MUM chart of X₃₀ the period has nothing but the constant term below \|n\| = 15, so the rows must reach degree 30 before the null space is the true one |
| **the certificate** | at order K it touches C(K+h,h) θ-monomials; K rarely exceeds 5. In a whole solve the certificates of the accepted operators are the largest cost (pure Python): 106 of 138 s for the five-ray solve on the test backend; `toricpf.multimodular`'s `certify_fast` gives the same certificates about ten times faster |

`_SupportEnumerator` is why the thin cases are tractable at all: it lists the support-cone
lattice points layer by layer from Fourier–Motzkin projections instead of testing every
exponent. Measured savings against the naive sweep: 226× (five-ray, order 2), 2450× and
3612× (X₃₀ in the LLL chart, orders 2 and 3), **46,000×** (X₃₀ in the MUM chart).

## Complete intersections, and which Mori cone

**Complete intersections.** `solve(charges=Q, mori_rays=rays, negative=(0, 1, ...))`: the
first r columns of `Q` are the r equations of the nef partition (each the minus sum of its
part's divisor columns, every row ≤ 0 there), the rest the homogeneous coordinates; `rays`
the Mori cone of the ambient phase. The chart search, the ladder, the box operators, the
certificates and both null-space paths take the equation columns into account; `points=` and
`cy=` are hypersurfaces only (CYTools has no nef partitions; PALP's `nef.x` or Sage's
`nef_partitions()` and `Mori_cone()` give the data). `examples/examples.ipynb` starts from
a scrambled basis of (P¹)⁵[(1,1,1,1,1),(1,1,1,1,1)] and is proven in about a second.
What PROVEN means for a complete intersection: every operator kills the orthant series, and
the rank bound closes, exactly as for a hypersurface (both hold for any charge matrix whose
equation columns are ≤ 0). That the ideal is then the Picard–Fuchs ideal uses Theorem "cz"
and the irreducibility of the monodromy, which the notes state and prove for hypersurfaces;
for a complete intersection they are the expected analogues, so its PROVEN is conditional on
them.

**Which Mori cone.** `solve(points=...)`, `solve(cy=...)` and `from_cytools` use
`cy.mori_cone_cap(in_basis=False)` — M∩, the intersection of the Mori cones of the
phases with the same 2-faces (DKMMR §4.4) — and fall back to the phase's
`toric_mori_cone` only with `cap=False` or if your CYTools has no `mori_cone_cap`.
`solve` prints which one it used (`Mori cone: ...`), and `I.setup["mori_cone"]` keeps it.
With `charges=` and `mori_rays=` the rays are used as given.


## After the proof

`toricpf.analysis` (demonstrated in `examples/analysis.ipynb`) takes a `solve()` result `I` (its
MUM chart `I.setup["charges"]`, its proven
basis, and `I.setup["kappa"]` when CYTools gave it or `solve(kappa=...)` was passed).
Conventions: z^l = (−1)^{l₀} a^l for a relation l, as in HKTY, so that ϖ₀ = Σ c(n) zⁿ with
c(n) > 0; θ_a = z_a ∂/∂z_a; the Yukawa couplings are K_ijk = ⟨Π, θ_iθ_jθ_kΠ⟩ in the
logarithmic derivatives, normalized by K(0) = κ (in ordinary derivatives, K_ijk / z_iz_jz_k).

**Another basis.** `change_basis(I, target)` with `target` a charge matrix (any basis of the
same relation lattice: Q_ours = N Q_target, N unimodular, so z_ours,a = Π_b z_target,b^{N_ab}
and θ_ours,a = Σ_b (N⁻¹)_{ba} θ_target,b), a CYTools `CalabiYau` (its `glsm_charge_matrix`,
whose coordinates are dual to its divisor basis), or `"input"` (the chart the solve was
given). It returns the basis operators there (stripped of the monomial content the change
creates, normalized), κ transported as a 3-tensor, and for a CYTools target CYTools' own κ
in that chart (`B.kappa_agrees()` compares the two — a check of both). `B.transform_yukawa(Y)`
moves Yukawa couplings the same way, and `B.transform_curves(n)` curve classes: Σ_a d_a C^(a) =
Σ_b (Nᵀd)_b C'^(b), so `gv_invariants`' output moves to {Nᵀd: n_d}. For a CYTools target these
are the intersection numbers with CYTools' basis divisors (its charge matrix is the identity on
the divisor basis's columns), the coordinates CYTools labels its invariants with. `columns=` matches a target that lists the points in
another order. A target chart need not be a MUM chart; the operators are the same D-module.

**Yukawa couplings.** `yukawa_couplings(I, kappa=...)` returns K_ijk = P_ijk / Q_ijk with
Q_ijk a product of discriminant components. It uses the Frobenius method in the ring
A = Q[J]/Ann(κ): Ψ(z) = Σ_{n≥0} c(n+J)/c(J) zⁿ (terms outside the support cone are
nilpotent, not zero), the period vector z^J Ψ(z), and the pairing (u, v) = ∫ u* v with u* =
(−1)^k on degree 2k, which is flat and makes the period map transversal:
K_ijk = (Ψ, D_iD_jD_kΨ), D_a = J_a + θ_a. `transversality_defect(I, kappa=...)` computes
(Ψ, D^αΨ) for |α| ≤ 2 — empty when κ and the chart are consistent; a wrong κ shows up there.
The series is computed modulo primes; each coupling's denominator is the least product of
components (pole orders ≤ `max_pole`) that makes Q·K terminate, the numerators are lifted to
Q and checked modulo a fresh prime, and the order-2 and order-3 operators' symbols are checked
to annihilate the cubic exactly (`Y.checks["symbols"]`). Then the closed forms are tested
against the operators themselves (`Y.checks["pde"]`): differentiating ⟨Π, θ³Π⟩ = K and
⟨θ_aΠ, θ²Π⟩ = −K gives θ_aK_bcd + θ_bK_acd + θ_cK_abd + θ_dK_abc = 2⟨Π, θ_aθ_bθ_cθ_dΠ⟩, and
modulo I_≤4 (the θ-multiples of the generators) every cubic is r_b θ^m and every quartic
q θ^m plus terms that pair to zero with Π, so K_b = r_b K_m and Σ_cyc θK = 2qK_m. These are
evaluated at three random points modulo a 61-bit prime (a false identity passes with
probability about its degree over p), together with the rank of the derivative terms: rank h
means the system fixes K up to a constant, which the series fix. A common factor (1 + x)·K
passes the symbol identities and fails here. The status: the closed form is established up to
that identity test — the standard of the multimodular reconstructions — and agrees with the
series through `Y.verified_to`. For one parameter the coupling comes
exactly from the operator: θK = −(A₃/2A₄)K, solved through the local exponents
(K = κ Π_f (f/f(0))^{(Σρ_f − 6)/2}) and checked by substitution (`Y.checks["ode"]`).
`yukawa_series(I, kappa=..., degree=d)` gives the exact series alone. At h¹¹ = 4,
(P¹)⁴[2,2,2,2] reconstructs with the defaults (one denominator, the principal component, of
degree 8 with 495 terms; both checks pass; two minutes with the pure-Python stand-in for FLINT).
Where the principal component is beyond `max_unknowns` (the Kreuzer–Skarke examples at
h¹¹ = 4, 5, Hulek–Verrill with degree 16 in five variables), `components=` takes a denominator
known otherwise.

**Discriminant.** `discriminant_locus(I)` lists the components of the principal
A-determinant of the GKZ system — the singular locus of the Picard–Fuchs system away from the
coordinate hyperplanes is contained in it: for each face of the point configuration whose
points satisfy relations (the faces are recovered from the Gale dual of Q, so no coordinates
are needed), the face's discriminant from the Horn–Kapranov parametrization
z_a = s_a Π_j (l_j·λ)^{l_j^{(a)}}, implicitized by interpolation modulo primes, degree by
degree up to `max_unknowns` monomials (1500 by default: a minute or so with FLINT), lifted to Z
and checked on fresh points. Pyramids contribute their base's component once; a dual-defective
face contributes none. At h¹¹ ≥ 4 the principal component can exceed the default bound; the
face components come out regardless.

The principal component is the discriminant of the whole configuration — at a generic point of
it the hypersurface has one node: the conifold locus. A face component is where the part of the
equation supported on the face is singular. Candelas–de la Ossa–Kuusela (SciPost Phys. 20, 028
(2026), arXiv:2405.08067), computing local zeta functions from the Picard–Fuchs system, divide by
S_n = Δ^{n−4} Y^{n−2} W (their §3.5): Δ the conifold locus (the principal component), Y the other
discriminant components (the face components), W the apparent singularities of the sections they
choose (not a discriminant component; not computed here). For the octic (their §4.1, φ₂ = z₀,
φ₁ = z₁) the two components are their Δ and Y = 4φ₁ − 1.

**Riemann symbol.** `riemann_symbol(L)` for a one-parameter operator — a `PFOperator`, a solve
result with h = 1, or a string written as the operator lists write them
(`"theta^4 - 5*z*(5*theta+1)*(5*theta+2)*(5*theta+3)*(5*theta+4)"`, θ or D for theta) — gives
the local exponents at 0, at the roots of each factor of the leading coefficient (computed in
Q[x]/(f), so irrational singular points such as the roots of z² − 34z + 1 are handled; a
factor that turns out reducible is split), and at ∞, with a type read off the exponents (MUM,
conifold, K-point, apparent?).

**Instanton numbers.** `gv_invariants(I, kappa=..., degree=d)` gives the genus-0
Gopakumar–Vafa invariants n_d for the curve classes d = Σ d_a C^(a) (the rows of the chart):
the mirror map from the same ring (the J_a-coefficient of z^J Ψ is ϖ₀ log z_a + Ψ_{1,a}, so
t_a = log z_a + Ψ_{1,a}/ϖ₀ and q_a = e^{t_a}), the Yukawa couplings in the flat coordinates
in the gauge ϖ₀ = 1, and the multiple-cover formula C_abc = κ_abc + Σ_d n_d d_a d_b d_c
q^d/(1 − q^d), modulo primes until the reconstruction repeats. They reproduce the published
tables (quintic, P⁵[3,3], the octic), which checks the normalization and the sign
conventions of the Yukawa couplings end to end; a non-integral value would point at a wrong κ
or chart. `gv_from_operator(L, kappa, degree=d)` does the same for a one-parameter operator of
order 4 alone (a string as the operator lists write it, no GLSM data): the Frobenius solutions
of the operator for the mirror map and its own Yukawa coupling; with κ = 1 it gives n_d/κ.
`cygv_input(I, kappa=...)` gives cygv's `compute_gv` (A. Rios Tascon's HKTY procedure in Rust,
which CYTools' `compute_gvs` calls) the same classes — the chart's rows without the origin
column, κ, the orthant as the cone, the grading (1, …, 1), so that `max_deg` is our degree — and
`compare_gv(ours, theirs)` lists agreements, differences and classes only one side has
(hypersurfaces only: a complete intersection needs cygv's nef partition).
`report(I)` prints all of the above for one result.

**What it is compared with.** Conventions and the Frobenius method: Hosono–Klemm–Theisen–Yau,
Commun. Math. Phys. 167 (1995) 301 (hep-th/9308122) and Nucl. Phys. B 433 (1995) 501
(hep-th/9406055). The quintic's invariants: Candelas–de la Ossa–Green–Parkes, Nucl. Phys. B 359
(1991) 21. The octic's operators, discriminant, couplings and invariants: Candelas–de la Ossa–
Font–Katz–Morrison, Nucl. Phys. B 416 (1994) 481 (hep-th/9308083), and HKTY. P⁵[3,3] and
X(2,2,2,2): Libgober–Teitelbaum, IMRN 1993, 29 (alg-geom/9301001). The principal A-determinant:
Gelfand–Kapranov–Zelevinsky, *Discriminants, Resultants, and Multidimensional Determinants*
(1994); the Horn–Kapranov parametrization: Kapranov, Math. Ann. 290 (1991) 277. The discriminant's
factors in the zeta-function method: Candelas–de la Ossa–Kuusela, SciPost Phys. 20, 028 (2026).
One-parameter operators: Almkvist–van Enckevort–van Straten–Zudilin, math/0507430, and the
Calabi–Yau operator database and CYCluster. Hulek–Verrill: Candelas–de la Ossa–Kuusela–McGovern,
SciPost Phys. 15, 144 (2023). cygv: github.com/ariostas/cygv, after Demirtas–Kim–McAllister–
Moritz–Rios-Tascon, arXiv:2303.00757; CYTools: arXiv:2211.03823. The notebook lists them in full.
