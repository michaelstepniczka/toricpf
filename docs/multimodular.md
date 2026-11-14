# The multimodular backend


`toricpf.solve()` uses this backend by default, with series-free rows (`rows="identity"`) and in
one process, so that solves can run side by side:

```python
import toricpf

I = toricpf.solve(points=POINTS)                                    # the defaults
J = toricpf.solve(points=POINTS, workers="auto", threads="auto")   # one large solve, every core
print(J.mm.total)    # null spaces and certificates of the whole solve, seconds by phase
```

On THIN5 the second form takes 17.7 s against 27.8 s on an M-series Mac. `method="modular"` is
the original path, and `toricpf.multimodular.enable(...)` sets the backend's settings for every
`PFIdeal` built afterwards, `solve()` included. The backend is installed into `PFIdeal` on first
use, never on import, without changing the original path; gauging, `search_certified`, `CzBasis`,
the rank bound and the PROVEN line are the existing code, and the generators are identical
coefficient by coefficient (checked on every stored example, and on THIN5 against its ten
stored operators).

* **Null spaces mod p.** Rows are made modulo a word-size prime (c(n) mod p from factorial
  tables, no bigints), streamed into a tracker that keeps the reduced echelon form of a
  maximal independent set (each batch reduced against it by matrix products), and the
  kernel is recovered by CRT + rational reconstruction, confirmed by a fresh prime. The
  number of primes is set by the size of the answer: at 61 bits, one plus the confirming one.
* **Series-free rows** (`rows="identity"`): the certificate's polynomial Φ is linear in the
  unknown operator, so its values at random points of each region's cosets are rows — no
  unisolvence depth, so thin supports cannot produce false operators.
* **Certificates** (`certify_fast`): the same regions, polynomials and checks as
  `certify_annihilation` — identical certificates, region by region — with each Φ built in
  the region's free coordinates, in exact integer arithmetic (no primes, no random points:
  a passing certificate is a proof, as before); 11–14× faster on the certificates of the
  five-ray and THIN5 solves, and the gain grows with h (≈ 90× at h = 6). In a solve the
  certificates, not the null spaces, are the larger cost.
* **Cores:** `workers` (rows, the extra primes of a reconstruction, the regions of a
  certificate), `threads` (FLINT inside each elimination), `prime_bits` (31 or 26: cheaper
  eliminations, more primes), `recon_batch`; `"auto"` = one per CPU. Since mm3 the pools are
  used only above a work threshold (`_ROWS_PAR_ENTRIES`, `_CERT_PAR_WORK`), so `workers`
  costs nothing on small boxes.
* **mm4:** the gauge table is kept mod p and grown row by row (no exact echelon form of
  the products on any rung; a bad prime can only gauge fewer coordinates, never lose an
  annihilator), new operators are dropped as box-redundant only if two primes agree, and
  rows and certificates share one cache of coset geometry. `solve(..., grow=True)` (the
  default in `toricpf.driver` 2026.10.21.4) reaches the Graver rung in steps that double
  the monomial set, ordered by anticanonical degree, and stops at the first that closes.
  Measured and dropped then: numpy rows (identical but slower on those rows — they came back
  in r3.8c for large batches of points, where they are faster, and are the default,
  `numpy_rows`) and reusing a smaller box's rows in a larger one (not valid in general).
  `tests/test_multimodular.py` compares PyNormaliz with the built-in Fourier–Motzkin on
  THIN5's regions, for your machine.
* **mm5 — PyNormaliz geometry** (an alternative since r3.11.77): with `set_geometry("normaliz")`,
  or `"auto"` with PyNormaliz installed, the regions' cosets (used by the identity rows and
  the certificates) come from Normaliz: on THIN5's Graver box it agreed on
  all 606 regions and took 0.07 s against 0.88 s, staying flat as the number of free
  coordinates grows. `mm.set_geometry("auto" | "normaliz" | "fm" | "both")` (`"auto"`:
  Normaliz if PyNormaliz imports; the default until r3.11.76, `"fm"` since r3.11.77, as fast on
  the h11 = 5 benchmark of 10 Nov); `"both"` cross-checks every region and raises
  on a difference; `"fm"` keeps the certificates identical to `certify_annihilation` region
  by region. Certificates stay proofs either way — any point of a coset gives the same
  verdict — but with Normaliz the completeness of the coset list rests on Normaliz. Its
  answers are checked for consistency, and "no lattice points" is confirmed by
  Fourier–Motzkin (a wrongly empty region would pass any operator). The mode reaches
  `certify_fast`'s worker processes. `mm.GEO_STATS` counts the calls.
* **mm6 — faster Fourier–Motzkin:** the default geometry (the fallback when mm6 was written)
  works on integer rows, finds the recession
  span from implicit equalities (a few feasibility tests instead of every (k−1)-subset of the
  rows) and the cosets by project-and-lift instead of scanning a box, with Chernikov's rule
  keeping the eliminations small. Same cosets on 2,375 regions and the same certificates
  record by record; 6.5× faster on THIN5's Graver box, 15×
  on an h = 6 product (50–170× on the region with k = h), so `"both"` costs about twice
  Normaliz.
* **toricpf.ideal 2026.10.21.6:** `support_dimension` (run by `mum_setup` for every candidate
  chart) finds the cone's span the same way instead of trying every (h−1)-subset of its
  rows: the same dimension on 308 charge matrices, 44× faster, and no longer
  C(2h+5, h−1) null spaces at large h (10⁵ at h = 8). GKZ box operators of complete
  intersections (`negative=(0, 1)`, …) are fixed: only column 0 used to be shifted, so
  `seed_gkz` rejected them; the chart search now requires every equation column ≤ 0 (it
  checked column 0 only), `change_chart` keeps the equation columns, and `solve()` takes
  `negative=`. Hypersurface box operators and certificates are unchanged.
* **Sizes (mm3):** rows are made and tracked about `_CHUNK_ENTRIES` (2²¹) entries at a time,
  so memory does not grow with the number of cosets of a round or the points of a layer, and
  the primes evaluated side by side are capped by the physical memory. What grows with h and
  what does not is in the note's section *Scaling with h*.

`I.mm.last` / `I.mm.history` / `I.mm.total` hold the statistics (rows made and kept, primes
used, seconds spent on regions, rows, elimination, reconstruction, certificates).
The multimodular note (`pf_multimodular_note.tex`, not part of this release yet) has
the algorithms and what is proved or probabilistic.

