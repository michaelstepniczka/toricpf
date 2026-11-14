# data

The Kreuzer–Skarke polytopes, one file per h¹¹ from 1 to 7: `polys1.txt`, …, `polys7.txt`, each
holding every polytope whose Calabi–Yau hypersurface has that h¹¹ (5, 36, 244, 1197, 4990,
17101 and 50376 of them), read in the N lattice (the fan polytope, as CYTools'
`fetch_polytopes(h11=h, lattice="N")` returns it).

Each line is one polytope, the list of its vertices:

```
[(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (-9, -6, -1, -1)]
```

`read_polys` also reads polytopes written as a header line followed by one vertex per line,
`# h11=2 h21=86 favorable=True index=1` and then `1 0 0 0`, ... (every header field optional and
kept as given), and point lists in JSON, `[[1, 0, 0, 0], ...]`.

The lists do not say which polytopes are favorable. `ks_polytopes(h)` drops only those a header
marks `favorable=False`, so for these files it returns every polytope, and `solve` raises
`ValueError` on one that is not favorable (CYTools' `Polytope(v).is_favorable(lattice="N")` tells
in advance). The scans (`scripts/glsm_classes.py`) ask CYTools and keep the favorable ones.

Reading them (from the repository root, `examples/`, or with `data_dir=`):

```python
import toricpf
from toricpf.examples import ks_polytopes, read_polys
polys = ks_polytopes(2)                    # the polytopes of polys2.txt, as dicts
toricpf.solve(points=polys[0]["vertices"])  # needs CYTools
```
