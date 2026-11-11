"""solve_one.py -- one class, verbose, so that the ladder is seen as it happens -- also when the
solve never finishes: a timeout leaves the rungs it ran in the log, where the scan's timeout
record leaves nothing.

    python solve_one.py 4 a44fa37bfd48 --ladder cost --lattice markov:2,graver:2,graver:3 --timeout 7200
    nohup python solve_one.py 4 a44fa37bfd48 ... > ../outputs/logs/a44fa37bfd48.log 2>&1 &
    python solve_one.py --examples H4DEG --lattice graver:3
    python solve_one.py 5 0b65ded41e02 --charts 3      # the MUM charts of the class; no solve
    python solve_one.py 4 14866d03a0de --coef-sizes    # primes per null space, coefficient sizes
    python solve_one.py 4 14866d03a0de --coef-sizes --no-novelty-first   # every generator exact
    python solve_one.py 5 010c306c85df --profile 30   # where the time goes: Python profile, top 30
    python solve_one.py 5 55ba90d91e04 --graver-source 4ti2 --max-unknowns 20000 --timeout 21600
                                                      # the ladder on 4ti2's whole Graver basis (r3.9f)
    python solve_one.py 5 55ba90d91e04 --incremental-mb 16000 --max-unknowns 20000
                                                      # incremental elimination (the default since
                                                      # r3.10f) with more memory for its state
    python solve_one.py 5 55ba90d91e04 --chart dense  # the search in the densest chart (r3.10g)
    python solve_one.py 5 55ba90d91e04 --chart-number 2   # in the census's chart 2 (r3.10g)
    python solve_one.py 5 025a9e184c3d --mum-chart min_degree   # the MUM chart of smallest degree (r3.10i)
    python solve_one.py 5 025a9e184c3d --chart-hop    # before the lattice powers, go on in the chart
                                                      # where the operators found are smallest (r3.10j)
    python solve_one.py 5 01f8c4bfbf02 --goal proof   # stop at the first proof (since r3.10g also
                                                      # once order 3 is filled with order 2 short)

The class is looked up by glsm_id prefix in ../outputs/h11_{n}/glsm_classes.json (or the ledgers);
the backend is the scan's (multimodular, identity rows, one process unless --workers auto).  At the
end: the ladder with the dims after each rung, and the multimodular totals (elimination, rows,
reconstruction, certificates).  Nothing is written to any ledger.

--charts K lists the MUM charts instead of solving (since r3.10i with the total degree of the
support cone's rays in each, and the chart --mum-chart min_degree takes):
the time to the first one (the chart the
scan uses, chart 0), the chart --mum-chart direct would build, then the whole census mum_bases
enumerates -- its size and its first K charts.  The census is finite but not every MUM chart (any unimodular cone of nef classes
containing -K_V is one, and refining one gives more); on the heaviest h11 = 5 classes it runs
for minutes to an hour.

--coef-sizes, after the solve: how many primes each null space needed, and the size in bits
of the largest coefficient of each generator -- those of the C(z)-basis against the others
(the ones kept for the gauge only).  It says whether reconstructing only the basis operators
would need fewer primes.
--profile N runs the solve under cProfile and prints the time by source file (FLINT's own
time is inside the calls into flint) and the N functions with the most time of their own;
the full profile goes to ../outputs/logs/<label>.pstats (python -m pstats reads it).  The
profiler slows pure-Python code by up to about 2x, FLINT not at all, so read the shares, not
the seconds.  --no-numpy-rows makes the identity rows one entry at a time in Python, as
before r3.8c (the same rows; for timing them).  Each reconstruction is confirmed modulo one
more prime by the product S_q X = 0 (r3.9, the default since r3.10c); --confirm canonical
compares it with q's canonical form instead, as before r3.10c (the same kernels, one
elimination instead of one product).  Each null space continues the last one of the same
order (incremental elimination, r3.10a, the default since r3.10f: the same operators;
--incremental-step, the largest share of new columns a rung may bring and still continue,
default 0.3; --incremental-mb, the most memory the state kept between rungs may take, default
2048); --no-incremental starts every null space afresh, as before.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_ladder import classes, examples  # noqa: E402


def _leave(code: int):
    """Exit at once, the output flushed: tearing down a solve of many gigabytes can take
    minutes (55ba90d91e04's run on 1 Nov lingered after its last line), and nothing after
    the last line printed is worth waiting for (r3.10g)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


class _Timeout(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, nargs="?", help="h11")
    ap.add_argument("id", nargs="?", help="glsm_id prefix")
    ap.add_argument("--examples", default=None, help="a toricpf.examples name, or H4DEG, instead of n and id")
    ap.add_argument("--ladder", choices=("fixed", "cost"), default="fixed")
    ap.add_argument("--ladder-growth", type=float, default=None)
    ap.add_argument("--lattice", default=None, help="e.g. markov:2,graver:2,graver:3; 'none'")
    ap.add_argument("--lattice-max", type=int, default=None)
    ap.add_argument("--box-max", type=int, default=0)
    ap.add_argument("--goal", choices=("basis", "proof"), default="basis")
    ap.add_argument("--last-resort", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--max-unknowns", type=int, default=None)
    ap.add_argument("--certify", choices=("basis", "all"), default=None,
                    help="certify only the operators new over C(z) (basis, the default) or all")
    ap.add_argument("--graver-order", choices=("degree", "anticanonical"), default=None,
                    help="with --ladder cost: the grading of the Graver levels")
    ap.add_argument("--lattice-growth", type=float, default=None,
                    help="with --ladder cost: the growth threshold of the lattice powers (default 0.5)")
    ap.add_argument("--cz-seed", type=int, default=None, help="seed of the random point of the C(z)-counts (default 1)")
    ap.add_argument("--workers", default="0", help="multimodular workers inside the solve: 0 or auto")
    ap.add_argument("--mum-chart", choices=("census", "min_degree", "cones"), default=None,
                    help="the MUM chart (default: solve's, 'min_degree'): 'census' (chart 0, the "
                         "chart of the h11 <= 5 ledgers computed before 4 Nov), 'min_degree' (r3.10i, "
                         "the census chart of smallest degree on the period's "
                         "support; --charts ranks them) or 'cones' (r3.10l, experimental: one "
                         "chart from the simplicial cones of Kahler rays around -K_V, no census)")
    ap.add_argument("--chart-fallback", choices=("cones",), default=None,
                    help="r3.10l: past --census-max-points / --census-max-nodes take the 'cones' chart")
    ap.add_argument("--census-max-points", type=int, default=None,
                    help="r3.10l: bound on the census's parallelepiped points (with repetition)")
    ap.add_argument("--census-max-nodes", type=int, default=None,
                    help="r3.10l: bound on the census search's nodes")
    ap.add_argument("--macaulay", choices=("off", "diagnostic", "polynomial", "rational"), default=None,
                    help="solve(macaulay=...): the Macaulay step for an order the rank route proved "
                         "but did not exhibit (default diagnostic)")
    ap.add_argument("--macaulay-max", type=int, default=None,
                    help="solve(macaulay_max=...): the most unknowns of one Macaulay step (default 20000)")
    ap.add_argument("--macaulay-degree", type=int, default=None,
                    help="solve(macaulay_degree=...): the largest z-degree it tries (default 40)")
    ap.add_argument("--chart-hop", nargs="?", const="graver", choices=("graver", "markov"),
                    default=None,
                    help="solve(chart_hop=...) (r3.10j, experimental): before the lattice powers "
                         "(graver) or the Graver rungs (markov), go on in the census chart where "
                         "the operators found so far are smallest")
    ap.add_argument("--chart-number", type=int, default=None, metavar="K",
                    help="solve(basis=K): the census's K-th MUM chart instead of chart 0 "
                         "(r3.10g; --charts lists them)")
    ap.add_argument("--chart", choices=("auto", "mum", "dense"), default=None,
                    help="solve(chart=...): 'dense' searches in the densest chart for the "
                         "period, usually not a MUM chart (the answer over C(z) does not "
                         "depend on the chart); 'auto' (default) keeps the MUM chart with "
                         "identity rows (r3.10g)")
    ap.add_argument("--novelty-first", action=argparse.BooleanOptionalAction, default=None,
                    help="solve(novelty_first=...): reconstruct only the operators certified "
                         "(the default since r3.8b.3); --no-novelty-first reconstructs every "
                         "generator, and with --coef-sizes the sizes of all of them show")
    ap.add_argument("--prime-bits", type=int, default=61,
                    help="size of the primes of the null spaces (61: 2^61 - 1 first, the default; 31; 20..62)")
    ap.add_argument("--charts", type=int, nargs="?", const=3, default=None, metavar="K",
                    help="list the MUM charts (census size, the first K, default 3) and stop")
    ap.add_argument("--coef-sizes", action="store_true",
                    help="after the solve: primes per null space, coefficient bits of the basis and of the rest")
    ap.add_argument("--profile", type=int, nargs="?", const=25, default=None, metavar="N",
                    help="run under cProfile: time by file and the top N functions (default 25); "
                         "stats saved to ../outputs/logs/<label>.pstats")
    ap.add_argument("--confirm", choices=("canonical", "product"), default=None,
                    help="how a reconstruction is confirmed modulo one more prime: a product "
                         "S_q X = 0 (the default since r3.10c) or its canonical form there (the "
                         "default before r3.10c)")
    ap.add_argument("--graver-source", choices=("scan", "4ti2", "4ti2-box", "scan-exact"),
                    default=None,
                    help="solve(graver_source=...): the Graver monomials from the scan of the box "
                         "|m_a| <= 3 (default) or 4ti2's whole Graver basis (r3.9f, experimental); "
                         "4ti2's elements in the box, or the scan without its non-Graver vectors "
                         "(r3.10k, experimental)")
    ap.add_argument("--graver-radius", type=int, default=None,
                    help="solve(graver_radius=...), r3.10k: the box's R (default 3)")
    ap.add_argument("--graver-whole", choices=("off", "rung", "cut"), default=None,
                    help="solve(graver_whole=...), r3.10k: 4ti2's whole Graver basis as one rung "
                         "after the box's levels (skipped, or cut, past --max-unknowns)")
    ap.add_argument("--lattice-base", choices=("box", "whole", "auto"), default=None,
                    help="solve(lattice_base=...), r3.10k: the graver powers' base set")
    ap.add_argument("--graver-whole-order3", action=argparse.BooleanOptionalAction, default=None,
                    help="solve(graver_whole_order3=...), r3.10k: with --goal proof, order 3 on "
                         "the whole rung while order 2 is short")
    ap.add_argument("--incremental", action=argparse.BooleanOptionalAction, default=None,
                    help="incremental elimination across rungs: each null space continues the "
                         "last one of its order (r3.10a; the default since r3.10f); "
                         "--no-incremental starts every null space afresh")
    ap.add_argument("--incremental-step", type=float, default=None,
                    help="with --incremental: the largest share of new columns that still "
                         "continues (default 0.3)")
    ap.add_argument("--incremental-mb", type=float, default=None,
                    help="with --incremental: the most memory (MB) the state kept between rungs "
                         "may take (default 2048)")
    ap.add_argument("--no-numpy-rows", action="store_true",
                    help="identity rows in plain Python, one entry at a time (before r3.8c; the same rows)")
    ap.add_argument("--timeout", type=float, default=0, help="seconds; 0 = none")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    if a.examples:
        label, spec = examples([a.examples])[0]
    elif a.n is not None and a.id:
        label, spec = classes(a.n, [a.id])[0]
    else:
        ap.error("give n and a glsm_id prefix, or --examples NAME")
    kw = dict(ladder_order=a.ladder, box_max=a.box_max, goal=a.goal, last_resort=a.last_resort)
    if a.ladder_growth is not None:
        kw["ladder_growth"] = a.ladder_growth
    if a.lattice:
        kw["lattice_powers"] = (() if a.lattice == "none" else
                                tuple((b, int(k)) for b, k in (x.split(":") for x in a.lattice.split(","))))
    if a.lattice_max:
        kw["lattice_max"] = a.lattice_max
    if a.max_unknowns:
        kw["max_unknowns"] = a.max_unknowns
    for key in ("certify", "graver_order", "lattice_growth", "cz_seed", "mum_chart", "novelty_first",
                "graver_source", "graver_radius", "graver_whole", "lattice_base",
                "graver_whole_order3", "chart", "chart_hop", "chart_fallback", "census_max_points",
                "census_max_nodes", "macaulay_max", "macaulay_degree"):
        if getattr(a, key) is not None:
            kw[key] = getattr(a, key)
    if a.macaulay is not None:
        kw["macaulay"] = False if a.macaulay == "off" else a.macaulay
    if a.chart_number is not None:
        kw["basis"] = a.chart_number

    from _common import import_pf
    pf, pfp, mm = import_pf()
    if a.charts is not None:
        charts(pf, label, spec, a.charts)
        return
    workers = "auto" if a.workers == "auto" else int(a.workers)
    if mm is not None:
        inc = {}
        if a.incremental is not None:
            inc["incremental"] = a.incremental
        if a.incremental is not False:
            if a.incremental_step is not None:
                inc["incremental_step"] = a.incremental_step
            if a.incremental_mb is not None:
                inc["incremental_mb"] = a.incremental_mb
        mm.enable(rows="identity", workers=workers, prime_bits=a.prime_bits,
                  **({"numpy_rows": False} if a.no_numpy_rows else {}),
                  **({"confirm": a.confirm} if a.confirm else {}), **inc)
    if workers == 0:
        try:
            import flint
            flint.ctx.threads = 1
        except Exception:                                   # noqa: BLE001
            pass
    print(f"solve_one: {label}  {kw}  timeout {a.timeout:g}s  {time.strftime('%Y-%m-%d %H:%M:%S')}")

    if a.timeout:
        def _alarm(signum, frame):
            raise _Timeout()
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(a.timeout))
    prof = None
    if a.profile is not None:
        import cProfile
        prof = cProfile.Profile()
    t0 = time.perf_counter()
    try:
        if prof is not None:
            prof.enable()
        I = pfp.solve(verbose=True, **spec, **kw)
        if prof is not None:
            prof.disable()
    except _Timeout:
        print(f"\nTIMEOUT after {time.perf_counter() - t0:.0f} s -- the rungs above are what ran")
        if prof is not None:                          # the profile of what ran is worth having
            prof.disable()
            profile_report(prof, label, a.profile)
        _leave(124)
    except KeyboardInterrupt:
        # also the time limit when the alarm arrives inside a FLINT call (55ba90d91e04's
        # 6 h run on 1 Nov printed this, not TIMEOUT)
        print(f"\ninterrupted after {time.perf_counter() - t0:.0f} s -- the rungs above are what ran")
        if prof is not None:
            prof.disable()
            profile_report(prof, label, a.profile)
        _leave(130)
    signal.alarm(0)
    cz = I.setup["cz"]
    print(f"\n{label}: {'proven' if cz['complete'] else 'NOT proven'} ({cz['route']}"
          f"{', short' if cz.get('filled') is False else ''}) in {time.perf_counter() - t0:.1f} s; "
          f"closing rung '{cz.get('closing_rung')}', escalation {cz.get('last_resort')}, "
          f"orders {sorted(g.order for g in cz['basis'])}, z-degrees {sorted(g.z_degree for g in cz['basis'])}, "
          f"{sum(len(g) for g in cz['basis'])} terms; fingerprint {cz.get('fingerprint')}")
    for e in I.setup.get("ladder", ()):
        dims = " ".join(f"S{k} {v[0]}/{v[1]}" for k, v in sorted(e.get("dims", {}).items()))
        print(f"    {e['rung']:<26} {e['monomials']:4d} mon  orders {e.get('searched_orders')!s:<8} "
              f"{dims:<22} {e['seconds']:8.1f} s")
    if cz.get("n_certified") is not None:
        print(f"certification ({cz.get('certify')}): {cz['n_certified']} operators certified, "
              f"{cz.get('n_uncertified', 0)} found but not certified (C(z)-combinations of certified ones)")
    total = getattr(getattr(I, "mm", None), "total", None)
    if total:
        print("multimodular:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in total.items()})
    if cz.get("novelty_first"):
        print("novelty-first:", cz["novelty_first"])
    if cz.get("graver_whole"):
        print("graver_whole (r3.10k):", cz["graver_whole"])
    if a.coef_sizes:
        coef_sizes(I)
    if prof is not None:
        profile_report(prof, label, a.profile)


def profile_report(prof, label: str, top: int) -> None:
    """Time by source file (built-in and C functions -- FLINT, numpy -- by name) and the `top`
    functions with the most time of their own."""
    import io
    import pstats
    from _common import OUTPUTS
    st = pstats.Stats(prof)
    byfile, total = {}, 0.0
    for (fn, _, name), (_, _, tt, _, _) in st.stats.items():
        key = name[:70] if fn == "~" else Path(fn).name
        byfile[key] = byfile.get(key, 0.0) + tt
        total += tt
    print(f"\nprofile: {total:.1f} s in all; own time by file, and by C function:")
    for f, t in sorted(byfile.items(), key=lambda x: -x[1])[:15]:
        print(f"  {t:8.1f} s  {100 * t / max(total, 1e-9):5.1f}%  {f}")
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(top)
    print("\n".join(s.getvalue().splitlines()[4:]))
    logs = Path(OUTPUTS) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / f"{label}.pstats"
    prof.dump_stats(str(path))
    print(f"-> {path}")


def _bits(g) -> int:
    """Bits of the largest coefficient of an operator (integer after normalization; a fraction
    counts its larger part)."""
    from fractions import Fraction
    out = 0
    for c in g._t.values():
        q = Fraction(int(c)) if not isinstance(c, Fraction) else c
        out = max(out, abs(q.numerator).bit_length(), q.denominator.bit_length())
    return out


def coef_sizes(I) -> None:
    """Primes per null space; coefficient bits of the C(z)-basis against the other generators."""
    hist = getattr(getattr(I, "mm", None), "history", None) or []
    print(f"\nprimes per null space ({len(hist)}): {[s.get('primes') for s in hist]}")
    basis = {id(g) for g in I.setup["cz"].get("unreduced_basis") or ()}
    nb = sorted(_bits(g) for g in I._gens if id(g) in basis)
    rest = sorted(_bits(g) for g in I._gens if id(g) not in basis)
    print(f"largest coefficient, bits -- the {len(nb)} basis operators: {nb}")
    print(f"the {len(rest)} other generators (kept for the gauge): "
          + (f"{rest[:10]} ... {rest[-10:]}" if len(rest) > 20 else f"{rest}"))
    nf = I.setup["cz"].get("novelty_first") or {}
    if nf.get("residue_generators_dropped"):
        print(f"(novelty-first: {nf['residue_generators_dropped']} more were kept modulo two primes "
              f"only and dropped; their sizes were never computed)")
    if nb and rest:
        print(f"one 61-bit prime rebuilds coefficients up to ~30 bits: basis max {nb[-1]}, others max {rest[-1]}")


def charts(pf, label, spec, k) -> None:
    """The MUM-chart census of a class (mum_bases), timed; no solve."""
    if "points" in spec:
        from cytools import Polytope
        p = Polytope(spec["points"])
        t = p.triangulate()
        cy = t.cy() if hasattr(t, "cy") else t.get_cy()
        Q, rays = pf.cytools_data(cy)
    else:
        Q, rays = spec["charges"], spec["mori_rays"]
    neg = tuple(spec.get("negative") or (0,))
    t0 = time.perf_counter()
    first = pf.mum_bases(Q, rays, negative=neg, limit=1)
    t1 = time.perf_counter()
    print(f"{label}: h11 = {len(first[0][1]) if first else '?'}; the first MUM chart (the scan's chart 0) "
          f"in {t1 - t0:.2f} s; enumerating the census ...")
    allc = pf.mum_bases(Q, rays, negative=neg)
    t2 = time.perf_counter()
    print(f"census: {len(allc)} charts in {t2 - t1:.1f} s (finite; refining any of them gives more)")
    best, degrees = None, None
    if hasattr(pf, "min_degree_mum_chart"):
        lim = getattr(pf, "MIN_DEGREE_LIMIT", 200)
        best, degrees = pf.min_degree_mum_chart(allc[:lim], neg)
        rays_S = pf.support_rays(allc[0][1], neg)
        print(f"the support cone: {len(rays_S)} rays, of degrees {[sum(r) for r in rays_S]} in chart 0; "
              f"--mum-chart min_degree takes chart {best} (of the first {min(lim, len(allc))}): total "
              f"degree {degrees[best]} against {degrees[0]} in chart 0")
    for i, (X, L) in enumerate(allc[:k]):
        deg = (f"; support rays of total degree {degrees[i]}"
               + (", the smallest" if i == best else "")) if degrees and i < len(degrees) else ""
        print(f"  chart {i}: l_0 = {[row[0] for row in L]}, rows {[list(row) for row in L]}{deg}")
        print(f"           nef basis {[list(x) for x in X]}")
    if best is not None and best >= k:
        X, L = allc[best]
        print(f"  chart {best} (smallest degree): l_0 = {[row[0] for row in L]}, rows {[list(row) for row in L]}")
        print(f"           nef basis {[list(x) for x in X]}")


if __name__ == "__main__":
    main()
