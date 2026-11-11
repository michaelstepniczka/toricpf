"""bench_ladder.py -- the fixed against the cost-ordered ladder on a few classes.

    python bench_ladder.py 4 c57f67d59c3e 1695ab87805a e693b3088fdb --box-max 10
    python bench_ladder.py 4 @ids.txt --modes cost --growth 0.25,0.5           # ids from a file
    python bench_ladder.py --examples FIVE_RAY,H4DEG,X30 --modes fixed,cost     # stored models
    python bench_ladder.py 4 @slow.txt --modes fixed,cost --lattice-step 1,2 --box-max 0
                                                     # the lattice step against the cost ladder
    python bench_ladder.py 4 14866d03a0de --modes fixed --prime-bits 61,31
                                                     # the size of the primes of the null spaces
    python bench_ladder.py 4 14866d03a0de --modes fixed --novelty-first off,on
                                                     # without novelty-first against with it
    python bench_ladder.py 5 @slow_h5.txt --modes fixed --numpy-rows off,on
                                                     # the identity rows with numpy (r3.8c) or not
    python bench_ladder.py 5 @slow_h5.txt --modes fixed --confirm canonical,product
                                                     # how a reconstruction is confirmed (r3.9)
    python bench_ladder.py 4 f7be6f970af0 --modes fixed,cost --graver-source scan,4ti2
                                                     # the Graver set: the box scan or 4ti2 (r3.9f)
    python bench_ladder.py 5 @slow_h5.txt --modes fixed,cost --incremental off,on,0.6
                                                     # incremental elimination (r3.10): off, on
                                                     # (step 0.3), on with step 0.6
    python bench_ladder.py 5 @slow_h5.txt --modes cost --box-max 4 --chart-hop off,graver
                                                     # the chart hop (r3.10j); a run that hopped is
                                                     # compared by its basis moved back

For each class (by glsm_id prefix, looked up in ../outputs/h11_{n}/glsm_classes.json and the
ledgers) or stored example, and each mode, one solve() in a fresh process with a time limit,
with the scan's backend settings (multimodular, identity rows, one process; --workers auto
for all cores inside each solve) and its ladder (--box-max 0 as in generate_pf.py and solve()
since 1.0.0rc1; it was 3).  Prints one line per run as it finishes and a table at the
end; every run is also appended to --out (JSON lines), so a stopped benchmark keeps what it
measured.  Columns: status, closing rung, rungs searched / skipped, the order-3 escalation,
seconds, operators certified / found, the seconds of the certificates and of the null spaces'
elimination and reconstruction, the most primes one null space needed, the fingerprint (the
C(z)-span of the basis: it must agree between runs that both close), and the z-degrees of the
basis.  --prime-bits makes each size of prime a mode of its own (61: 2^61 - 1 first, the
default; 31: 2^31 - 1 first; any 20..62); --novelty-first off,on does the same for
solve(novelty_first=...), --numpy-rows off,on for the identity rows with numpy or one
entry at a time (r3.8c), and --confirm canonical,product for how a reconstruction is confirmed
modulo one more prime (r3.9): the runs of a class that differ only there must return the same
basis, operator for operator (checked at the end: 'basis hash').  --graver-source scan,4ti2
(r3.9f) takes the Graver monomials from the box scan or from 4ti2's whole Graver basis: other
rungs, so another presentation, but the same ideal (the fingerprints are compared, as always).
--incremental off,on,STEP (r3.10) continues each null space from the last one of its order (a
number: on, with that incremental_step); the same operators, so the same basis hash, is
required between off and every on; 'ext' is the seconds of the extensions, 'cont' how many null
spaces continued one.  Without --incremental the solves take the default, which is on since
r3.10f.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUTPUTS, h11_dir, last_records  # noqa: E402

# the h11 = 4 model of the development note (Stage 8/9), not in toricpf.examples
H4DEG = {"charges": [[0, 0, 1, 0, 1, 0, 0, 0, -2], [-2, 1, 1, -1, 0, 0, -1, 2, 0],
                     [0, 0, -1, 1, 0, 0, 0, -1, 1], [-2, -1, 0, 0, -1, 1, 2, 0, 1]]}
H4DEG["mori_rays"] = H4DEG["charges"]


def classes(n: int, specs, out_dir=OUTPUTS) -> list:
    """[(label, {'points': vertices})] for glsm_id prefixes, from glsm_classes.json (or the
    ledgers when the class has a record)."""
    d = h11_dir(n, out_dir)
    reps = {}
    cls = d / "glsm_classes.json"
    if cls.exists():
        for e in json.loads(cls.read_text())["classes"]:
            rep = next(p for p in e["polytopes"] if p["index"] == e["representative"])
            reps[e["glsm_id"]] = rep["vertices"]
    for gid, r in last_records(sorted(d.glob("records*.jsonl"))).items():
        if gid not in reps and r.get("polytopes"):
            rep = next((p for p in r["polytopes"] if p["index"] == r.get("representative")),
                       r["polytopes"][0])
            reps[gid] = rep["vertices"]
    out = []
    for s in specs:
        hits = [g for g in reps if g.startswith(s)]
        if len(hits) != 1:
            raise SystemExit(f"{s}: {len(hits)} classes of h11 = {n} match ({', '.join(hits[:5])})")
        out.append((hits[0], {"points": reps[hits[0]]}))
    return out


def examples(names) -> list:
    from _common import import_pf
    pf, _, _ = import_pf()
    import importlib
    EX = importlib.import_module(pf.__name__.rsplit(".", 1)[0] + ".examples").EXAMPLES
    out = []
    for name in names:
        if name == "H4DEG":
            out.append((name, dict(H4DEG)))
            continue
        ex = EX[name]
        out.append((name, {"charges": ex.get("mum_charges") or ex["charges"],
                           "mori_rays": ex["mori_rays"], "negative": tuple(ex.get("negative") or (0,))}))
    return out


def run_one(spec: dict, kw: dict, workers, prime_bits: int = 61, numpy_rows=None,
            confirm=None, incremental=None) -> dict:
    """In a child process: one solve(); the JSON summary on stdout.  incremental: None (the
    default: on since r3.10f), or the keywords incremental, incremental_step, incremental_mb of
    enable()."""
    from _common import import_pf
    pf, pfp, mm = import_pf()
    if mm is not None:                                  # as the scan's workers do
        mm.enable(rows="identity", workers=workers, prime_bits=prime_bits,
                  **({} if numpy_rows is None else {"numpy_rows": numpy_rows}),
                  **({} if confirm is None else {"confirm": confirm}),
                  **(incremental or {}))
    if workers == 0:
        try:
            import flint
            flint.ctx.threads = 1
        except Exception:                               # noqa: BLE001
            pass
    t0 = time.perf_counter()
    I = pfp.solve(verbose=False, **spec, **kw)
    cz = I.setup["cz"]
    B = cz["basis"]
    fam = {}
    for e in I.setup.get("ladder", ()):
        name = e["rung"]
        f = ("box" if "box" in name else "last resort" if "last rung" in name
             else name.split(" deg")[0].lstrip("+ ").split(",")[0])
        fam[f] = round(fam.get(f, 0) + e["seconds"], 1)
    nf = cz.get("novelty_first") or {}
    hop = I.setup.get("chart_choice") or {}                 # --chart-hop (r3.10j): did it hop?
    hop = hop if hop.get("method") == "hop" else None
    return {"status": "proven" if cz["complete"] else "not proven", "filled": cz.get("filled"),
            # the presentation itself, hashed: novelty-first must not change it
            "basis_hash": hashlib.sha1("\n".join(str(g) for g in B).encode()).hexdigest()[:12],
            "nf_dropped": nf.get("residue_generators_dropped"),
            "route": cz["route"], "closing_rung": cz.get("closing_rung"),
            "certified": cz.get("n_certified"), "uncertified": cz.get("n_uncertified"),
            "fingerprint": cz.get("fingerprint"),
            "mum_chart": (cz.get("params") or {}).get("mum_chart"),     # the chart taken
            "certify_seconds": round(float((getattr(getattr(I, "mm", None), "total", None) or {})
                                           .get("certify seconds") or 0), 1),
            "mm": {k: v for k, v in ((getattr(getattr(I, "mm", None), "total", None) or {}).items())
                   if k in ("t eliminate", "t rows", "t reconstruct", "max primes", "null spaces",
                            "nf null spaces", "nf residue rows", "nf rows made exact",
                            "confirmed by product", "t extend", "incremental continued",
                            "rows carried")},
            "hop": ({k: hop.get(k) for k in ("at_rung", "index", "considered", "moved",
                                             "degrees_before", "degrees_after", "seconds_before")}
                    if hop else None),
            "fingerprint_first_chart": hop.get("fingerprint_first_chart") if hop else None,
            "rungs": len(I.setup.get("ladder", ())), "skipped": len(cz.get("skipped_rungs") or ()),
            "last_resort": cz.get("last_resort"), "seconds": round(time.perf_counter() - t0, 1),
            "orders": [g.order for g in B], "z_degrees": sorted(g.z_degree for g in B),
            "n_terms": sum(len(g) for g in B), "dims": {str(k): list(v) for k, v in cz["dims"].items()},
            "per_family": fam}


def _f(x) -> str:
    return "-" if x is None else f"{float(x):.1f}"


def _cert(res) -> str:
    c, u = res.get("certified"), res.get("uncertified")
    return "cert -" if c is None else f"cert {c}/{c + (u or 0)}"


def _mm(res) -> str:
    m = res.get("mm") or {}
    if not m:
        return ""
    inc = (f" ext {_f(m.get('t extend'))}s cont {m.get('incremental continued', 0)}"
           if "t extend" in m else "")
    return (f"elim {_f(m.get('t eliminate'))}s recon {_f(m.get('t reconstruct'))}s "
            f"primes {m.get('max primes', '-')}{inc}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, nargs="?", help="h11 of the classes named next")
    ap.add_argument("ids", nargs="*", help="glsm_id prefixes, or @FILE with one per line")
    ap.add_argument("--examples", default=None, help="comma list of toricpf.examples names, or H4DEG")
    ap.add_argument("--modes", default="fixed,cost", help="ladder orders to compare")
    ap.add_argument("--growth", default=None, help="comma list of ladder_growth values for 'cost' "
                    "(each one is a mode of its own)")
    ap.add_argument("--lattice-step", default=None,
                    help="comma list of lattice_step values for 'fixed' (each one is a mode of its "
                         "own), e.g. 1,2 -- the r3.5 scans ran with 2, the r3.6 scan with 1")
    ap.add_argument("--box-max", type=int, default=0)
    ap.add_argument("--goal", choices=("basis", "proof"), default="basis")
    ap.add_argument("--last-resort", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--lattice", default=None,
                    help="e.g. markov:2,graver:2,graver:3 (the default) or markov:2,graver:2")
    ap.add_argument("--max-unknowns", type=int, default=None)
    ap.add_argument("--certify", default=None,
                    help="comma list of certification modes to compare, e.g. basis,all (default: "
                         "solve's default, basis)")
    ap.add_argument("--graver-order", choices=("degree", "anticanonical"), default=None)
    ap.add_argument("--lattice-growth", type=float, default=None)
    ap.add_argument("--mum-chart", default=None,
                    help="comma list of MUM-chart methods (each a mode of its own): census, "
                         "min_degree, direct, cones (default: solve's, min_degree)")
    ap.add_argument("--chart-hop", default=None,
                    help="comma list of off/graver/markov (each a mode of its own): "
                         "solve(chart_hop=...), r3.10j; a run that hopped is compared by its "
                         "basis's fingerprint moved back into the first chart")
    ap.add_argument("--novelty-first", default=None,
                    help="comma list of off/on (each a mode of its own): solve(novelty_first=...); "
                         "on is the default since r3.8b.3")
    ap.add_argument("--numpy-rows", default=None,
                    help="comma list of off/on (each a mode of its own): the identity rows with "
                         "numpy (on, the default since r3.8c) or one entry at a time")
    ap.add_argument("--confirm", default=None,
                    help="comma list of canonical/product (each a mode of its own): how a "
                         "reconstruction is confirmed modulo one more prime (r3.9; product "
                         "is the default since r3.10c)")
    ap.add_argument("--graver-source", default=None,
                    help="comma list of scan/4ti2/4ti2-box/scan-exact (each a mode of its own): "
                         "solve(graver_source=...), the Graver monomials from the box scan "
                         "(default) or 4ti2 (r3.9f), 4ti2's elements in the box or the exact scan "
                         "(r3.10k)")
    ap.add_argument("--incremental", default=None,
                    help="comma list of off/on/STEP (each a mode of its own): incremental "
                         "elimination across rungs (r3.10a; on by default since r3.10f); a "
                         "number is on with that incremental_step (default 0.3)")
    ap.add_argument("--incremental-mb", type=float, default=None,
                    help="with --incremental: the most memory (MB) the state kept between rungs "
                         "may take (default 2048)")
    ap.add_argument("--prime-bits", default=None,
                    help="comma list of prime sizes for the null spaces (each one a mode of its own), "
                         "e.g. 61,31 (default 61: 2^61 - 1 first)")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per run")
    ap.add_argument("--workers", default="0", help="multimodular workers inside one solve: 0 or auto")
    ap.add_argument("--out", default=None, help="JSON lines of the runs (default outputs/bench_ladder.jsonl)")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)      # the child's job (JSON)
    a = ap.parse_args()

    if a.one:                                           # child process
        job = json.loads(a.one)
        try:
            res = run_one(job["spec"], job["kw"], "auto" if job["workers"] == "auto" else int(job["workers"]),
                          int(job.get("prime_bits") or 61), job.get("numpy_rows"),
                          job.get("confirm"), job.get("incremental"))
        except Exception as e:                          # noqa: BLE001
            res = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        print("@@RESULT " + json.dumps(res, default=str))
        return

    cases = []
    if a.n is not None:
        ids = []
        for s in a.ids:
            ids += ([ln.split("#")[0].strip() for ln in Path(s[1:]).read_text().splitlines()]
                    if s.startswith("@") else [s])
        cases += classes(a.n, [s for s in ids if s])
    if a.examples:
        cases += examples([s.strip() for s in a.examples.split(",") if s.strip()])
    if not cases:
        ap.error("name some classes (n and glsm_ids) or --examples")
    modes = []                                          # (ladder order, growth, lattice step)
    for m in a.modes.split(","):
        m = m.strip()
        if m == "cost" and a.growth:
            modes += [("cost", float(g), None) for g in a.growth.split(",")]
        elif m == "fixed" and a.lattice_step:
            modes += [("fixed", None, int(s)) for s in a.lattice_step.split(",")]
        elif m:
            modes.append((m, None, None))
    base_kw = {"box_max": a.box_max, "goal": a.goal, "last_resort": a.last_resort}
    if a.lattice:
        base_kw["lattice_powers"] = (() if a.lattice == "none" else
                                     tuple((b, int(k)) for b, k in (x.split(":") for x in a.lattice.split(","))))
    if a.max_unknowns:
        base_kw["max_unknowns"] = a.max_unknowns
    if a.graver_order:
        base_kw["graver_order"] = a.graver_order
    if a.lattice_growth is not None:
        base_kw["lattice_growth"] = a.lattice_growth
    certs = [c.strip() for c in a.certify.split(",")] if a.certify else [None]
    pbits = [int(b) for b in a.prime_bits.split(",")] if a.prime_bits else [None]
    charts = [c.strip() for c in a.mum_chart.split(",")] if a.mum_chart else [None]
    hops = ([None if c.strip() == "off" else c.strip() for c in a.chart_hop.split(",") if c.strip()]
            if a.chart_hop else ["-"])
    for c in hops:
        if c not in ("-", None, "graver", "markov"):
            ap.error(f"--chart-hop: {c!r} is none of off, graver, markov")
    nfs = ([{"on": True, "off": False}[c.strip()] for c in a.novelty_first.split(",")]
           if a.novelty_first else [None])
    nps = ([{"on": True, "off": False}[c.strip()] for c in a.numpy_rows.split(",")]
           if a.numpy_rows else [None])
    cfs = ([c.strip() for c in a.confirm.split(",") if c.strip()] if a.confirm else [None])
    for c in cfs:
        if c not in (None, "canonical", "product"):
            ap.error(f"--confirm: {c!r} is neither canonical nor product")
    gss = ([g.strip() for g in a.graver_source.split(",") if g.strip()] if a.graver_source else [None])
    for g in gss:
        if g not in (None, "scan", "4ti2", "4ti2-box", "scan-exact"):
            ap.error(f"--graver-source: {g!r} is none of scan, 4ti2, 4ti2-box, scan-exact")
    incs = [None]                                       # (tag, enable() keywords) or None
    if a.incremental:
        incs = []
        for c in (c.strip() for c in a.incremental.split(",")):
            if not c:
                continue
            if c == "off":
                incs.append(("off", {"incremental": False}))
                continue
            if c == "on":
                step = None
            else:
                try:
                    step = float(c)
                except ValueError:
                    ap.error(f"--incremental: {c!r} is neither off, on nor a number")
                if not 0 <= step <= 1:
                    ap.error(f"--incremental: the step {c} is not between 0 and 1")
            kw_ = {"incremental": True}
            if step is not None:
                kw_["incremental_step"] = step
            if a.incremental_mb is not None:
                kw_["incremental_mb"] = a.incremental_mb
            incs.append((c, kw_))
    out = Path(a.out) if a.out else Path(OUTPUTS) / "bench_ladder.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    for label, spec in cases:
        for (mode, growth, step), cert, pb, mc, nf, npr, cf, gs, inc, hop in itertools.product(
                modes, certs, pbits, charts, nfs, nps, cfs, gss, incs, hops):
            kw = dict(base_kw, ladder_order=mode)
            if growth is not None:
                kw["ladder_growth"] = growth
            if step is not None:
                kw["lattice_step"] = step
            if cert is not None:
                kw["certify"] = cert
            if mc is not None:
                kw["mum_chart"] = mc
            if nf is not None:
                kw["novelty_first"] = nf
            if gs is not None:
                kw["graver_source"] = gs
            if hop != "-":
                kw["chart_hop"] = hop
            tag = (mode + (f" g={growth:g}" if growth is not None else "")
                   + (f" s={step}" if step is not None else "") + (f" certify={cert}" if cert else "")
                   + (f" p{pb}" if pb is not None else "") + (f" {mc}" if mc is not None else "")
                   + (f" nf={'on' if nf else 'off'}" if nf is not None else "")
                   + (f" np={'on' if npr else 'off'}" if npr is not None else "")
                   + (f" cf={cf}" if cf is not None else "")
                   + (f" gs={gs}" if gs is not None else "")
                   + (f" inc={inc[0]}" if inc is not None else "")
                   + (f" hop={hop or 'off'}" if hop != "-" else ""))
            job = json.dumps({"spec": spec, "kw": kw, "workers": a.workers, "prime_bits": pb,
                              "numpy_rows": npr, "confirm": cf,
                              "incremental": None if inc is None else inc[1]})
            t0 = time.perf_counter()
            try:
                p = subprocess.run([sys.executable, __file__, "--one", job], capture_output=True,
                                   text=True, timeout=a.timeout, env=env)
                line = next((ln for ln in p.stdout.splitlines() if ln.startswith("@@RESULT ")), None)
                res = (json.loads(line[len("@@RESULT "):]) if line else
                       {"status": "crashed", "error": (p.stderr or "").strip().splitlines()[-1:]})
            except subprocess.TimeoutExpired:
                res = {"status": "timeout", "seconds": round(time.perf_counter() - t0, 1)}
            res.update(label=label, mode=tag, options=dict(kw, prime_bits=pb or 61,
                                                           **({} if npr is None else {"numpy_rows": npr}),
                                                           **({} if cf is None else {"confirm": cf}),
                                                           **({} if inc is None else
                                                              {"incremental": inc[0]})))
            rows.append(res)
            with open(out, "a") as f:
                f.write(json.dumps(res, default=str) + "\n")
            print(f"{label:<14} {tag:<12} {res['status']:<10} "
                  f"{(res.get('closing_rung') or res.get('error') or ''):<24} "
                  f"rungs {res.get('rungs', '-')}/skip {res.get('skipped', '-')}  "
                  f"esc {res.get('last_resort') or '-':<7} {res.get('seconds', '-')}s  "
                  f"{_cert(res)}  {_mm(res)}  fp {res.get('fingerprint') or '-'}  "
                  f"z-deg {res.get('z_degrees', '')}  {res.get('per_family', '')}", flush=True)
    print()
    hdr = (f"{'class':<14} {'mode':<14} {'status':<10} {'closing rung':<24} {'rungs':>5} {'skip':>4} "
           f"{'esc':<7} {'seconds':>8}  {'cert/found':>10} {'cert s':>7} {'rows s':>7} {'elim s':>7} "
           f"{'recon s':>7} {'primes':>6}  {'fingerprint':<16}  z-degrees / terms")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        m = r.get("mm") or {}
        print(f"{r['label']:<14} {r['mode']:<14} {r['status']:<10} {(r.get('closing_rung') or ''):<24} "
              f"{str(r.get('rungs', '-')):>5} {str(r.get('skipped', '-')):>4} {str(r.get('last_resort') or '-'):<7} "
              f"{str(r.get('seconds', '-')):>8}  {_cert(r).replace('cert ', ''):>10} "
              f"{str(r.get('certify_seconds', '-')):>7} {_f(m.get('t rows')):>7} {_f(m.get('t eliminate')):>7} "
              f"{_f(m.get('t reconstruct')):>7} "
              f"{str(m.get('max primes', '-')):>6}  {str(r.get('fingerprint') or '-'):<16}  "
              f"{r.get('z_degrees', '')} / {r.get('n_terms', '')}")
    fps = {}                                    # fingerprints compare within one chart
    for r in rows:
        if r.get("status") == "proven" and r.get("fingerprint"):
            key = (r["label"], r.get("mum_chart") or (r.get("options") or {}).get("mum_chart")
                   or "census")
            # a run that hopped: its basis moved back into the chart it started in (r3.10j)
            fps.setdefault(key, set()).add(r.get("fingerprint_first_chart") or r["fingerprint"])
    split = [f"{lab} ({mc})" for (lab, mc), f in fps.items() if len(f) > 1]
    if split:
        print(f"\nDIFFERENT FINGERPRINTS between modes (look at these): {', '.join(split)}")
    pairs = {}                                  # novelty-first off/on: the same basis expected
    for r in rows:
        o = r.get("options") or {}
        if r.get("status") == "proven" and o.get("novelty_first") is not None:
            key = (r["label"], r["mode"].replace(" nf=on", "").replace(" nf=off", ""))
            pairs.setdefault(key, {})[bool(o["novelty_first"])] = r.get("basis_hash")
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}
    if pairs:
        bad = [f"{lab} [{m}]" for (lab, m), v in pairs.items() if v[True] != v[False]]
        print("\nnovelty-first: " + (f"THE BASIS DIFFERS between off and on: {', '.join(bad)}" if bad
                                     else f"the same basis with and without it ({len(pairs)} pairs)"))
    pairs = {}                                  # numpy rows off/on: the same basis expected
    for r in rows:
        o = r.get("options") or {}
        if r.get("status") == "proven" and o.get("numpy_rows") is not None:
            key = (r["label"], r["mode"].replace(" np=on", "").replace(" np=off", ""))
            pairs.setdefault(key, {})[bool(o["numpy_rows"])] = r.get("basis_hash")
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}
    if pairs:
        bad = [f"{lab} [{m}]" for (lab, m), v in pairs.items() if v[True] != v[False]]
        print("\nnumpy rows: " + (f"THE BASIS DIFFERS between off and on: {', '.join(bad)}" if bad
                                  else f"the same basis with and without them ({len(pairs)} pairs)"))
    pairs = {}                                  # confirm canonical/product: the same basis expected
    for r in rows:
        o = r.get("options") or {}
        if r.get("status") == "proven" and o.get("confirm") is not None:
            key = (r["label"], r["mode"].replace(" cf=canonical", "").replace(" cf=product", ""))
            pairs.setdefault(key, {})[o["confirm"]] = r.get("basis_hash")
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}
    if pairs:
        bad = [f"{lab} [{m}]" for (lab, m), v in pairs.items() if v["canonical"] != v["product"]]
        print("\nconfirm: " + (f"THE BASIS DIFFERS between canonical and product: {', '.join(bad)}" if bad
                               else f"the same basis either way ({len(pairs)} pairs)"))
    groups = {}                                 # incremental off / on: the same basis expected
    for r in rows:
        inc = (r.get("options") or {}).get("incremental")
        if r.get("status") == "proven" and inc is not None:
            key = (r["label"], r["mode"].replace(f" inc={inc}", ""))
            groups.setdefault(key, {})[inc] = r.get("basis_hash")
    groups = {k: v for k, v in groups.items() if "off" in v and len(v) > 1}
    if groups:
        bad = [f"{lab} [{m}] {t}" for (lab, m), v in groups.items() for t, hsh in v.items()
               if hsh != v["off"]]
        print("\nincremental: " + (f"THE BASIS DIFFERS from off: {', '.join(bad)}" if bad
                                   else f"the same basis off and on ({len(groups)} classes x modes)"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
