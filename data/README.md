# data

The Kreuzer–Skarke polytopes, one file per h¹¹: `polys1.txt`, `polys2.txt`, …, holding the
polytopes whose Calabi–Yau hypersurface has that h¹¹, with the polytope read in the N lattice (the
fan polytope, as CYTools' `fetch_polytopes(h11=h, lattice="N")` returns it).

Each polytope is a header line followed by its vertices, one per line:

```
# h11=2 h21=86 vertices=5 points=7 favorable=True index=1
1 0 0 0
-1 -2 -2 -2
0 1 0 0
0 0 1 0
0 0 0 1
# h11=2 h21=... index=2
...
```

Every header field is optional and kept as given; `favorable=False` marks a polytope that `solve`
cannot use. A line holding a whole point list, `[[1, 0, 0, 0], [0, 1, 0, 0], ...]`, also counts as
one polytope.

Reading them (from the repository root, `examples/`, or with `data_dir=`):

```python
from toricpf.examples import ks_polytopes, read_polys
polys = ks_polytopes(2)                    # the favorable polytopes of polys2.txt, as dicts
toricpf.solve(points=polys[0]["vertices"])  # needs CYTools
```
