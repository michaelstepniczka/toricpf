"""_common.py -- what the scripts in this folder share: paths, the import of the PF modules,
reading the polytope lists, atomic writes, and the append-only ledger.

The scripts are meant to be run from this folder (`./generate_pf.sh ...` changes into it), but
every path here is resolved from this file, so they work from anywhere.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
DATA = REPO / "data"
OUTPUTS = REPO / "outputs"


# ---------------------------------------------------------------- the PF modules

ROLES = ("pf_ideal", "pf_ideal_polytope", "pf_multimodular")
_SKIP = ("__main__", "conftest", "tests", "test")


def _package_modules(package: str):
    """(the module that defines PFIdeal, the one that defines solve(points=, charges=, mori_rays=),
    the one that defines certify_fast or None) among the modules of the package, whatever the
    package calls them."""
    import inspect
    import pkgutil
    pkg = importlib.import_module(package)
    mods, failed = [pkg], []
    for info in pkgutil.walk_packages(getattr(pkg, "__path__", []), package + ".",
                                      onerror=lambda name: None):
        parts = info.name.split(".")[1:]
        if any(q in _SKIP or q.startswith("test_") for q in parts):
            continue
        try:
            mods.append(importlib.import_module(info.name))
        except Exception as e:           # noqa: BLE001 -- an optional dependency, say
            failed.append(f"{info.name} ({type(e).__name__}: {e})")

    def home(name, test=lambda obj: True):
        for m in mods:
            obj = getattr(m, name, None)
            if obj is not None and getattr(obj, "__module__", None) == m.__name__ and test(obj):
                return m
        return None

    def is_solve(f):
        try:
            return {"points", "charges", "mori_rays"} <= set(inspect.signature(f).parameters)
        except (TypeError, ValueError):
            return False

    found = home("PFIdeal"), home("solve", is_solve), home("certify_fast")
    if found[0] is None or found[1] is None:
        raise ImportError(f"no module of the package {package} defines PFIdeal and solve(points=, "
                          f"charges=, mori_rays=); its modules: {', '.join(m.__name__ for m in mods)}"
                          + (f"; failed to import: {'; '.join(failed)}" if failed else ""))
    return found


def import_pf():
    """(pf_ideal, pf_ideal_polytope, pf_multimodular or None), by role: the module that defines
    PFIdeal, the one that defines solve(), and the one that defines certify_fast (the
    multimodular path).  Looked for in this order:
      * TORICPF_MODULES="a,b,c" names them (c may be left out);
      * the package toricpf, whatever it calls its modules: the one in REPO/src first, the
        checkout these scripts belong to (so the scripts of a git worktree run the worktree's
        code, not the installed package of the main checkout), else the installed one;
      * the loose files pf_ideal.py, pf_ideal_polytope.py, pf_multimodular.py in REPO/src or REPO."""
    src = REPO / "src"
    if (src / "toricpf").is_dir():
        if str(src) in sys.path:
            sys.path.remove(str(src))
        sys.path.insert(0, str(src))
    for p in (src, REPO):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.append(str(p))
    names = [s.strip() for s in os.environ.get("TORICPF_MODULES", "").split(",") if s.strip()]
    if names:
        mods = [importlib.import_module(n) for n in names[:3]]
        return tuple(mods + [None] * (3 - len(mods)))
    try:
        return _package_modules("toricpf")
    except ModuleNotFoundError as e:
        if e.name != "toricpf":
            raise
    try:
        pf, pfp = importlib.import_module("pf_ideal"), importlib.import_module("pf_ideal_polytope")
    except ModuleNotFoundError as e:
        if e.name not in ("pf_ideal", "pf_ideal_polytope"):
            raise                                    # e.g. flint missing: say so
        raise ModuleNotFoundError(f"cannot find the Picard-Fuchs code: no package toricpf, and no "
                                  f"{e.name}.py in {REPO / 'src'} or {REPO}", name=e.name) from e
    try:
        mm = importlib.import_module("pf_multimodular")
    except ModuleNotFoundError as e:
        if e.name != "pf_multimodular":
            raise
        mm = None
    return pf, pfp, mm


def _dist_version(dist: str):
    """The installed version of a distribution, without importing it (CYTools has no
    __version__; importing sympy or CYTools only to ask would cost seconds), or None."""
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:                                       # pragma: no cover
        return None
    try:
        return version(dist)
    except PackageNotFoundError:
        return None


def _git(*args):
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=5)
    return r.stdout.strip() if r.returncode == 0 else None


def environment(mods=None) -> dict:
    """Versions and code, recorded with every result: Python and the platform; python-flint,
    numpy, sympy (it decides how `basis` would be printed factored) and CYTools (it decides the
    triangulation, the Mori cone and kappa); toricpf's version; the commit of this checkout, its
    `git describe` and whether src/ or scripts/ had uncommitted changes; and a hash of every
    module of the package (src_sha), which identifies the code whatever the version says.
    1.0.0rc1 (the records are published): no host name and no paths, and one version key for
    toricpf where four (pf_ideal, pf_ideal_polytope, pf_multimodular, toricpf) said the same."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        out["flint"] = getattr(importlib.import_module("flint"), "__version__", "?")
    except ImportError:
        out["flint"] = None
    np = sys.modules.get("numpy")
    out["numpy"] = getattr(np, "__version__", None) if np else _dist_version("numpy")
    out["sympy"] = _dist_version("sympy")
    out["cytools"] = _dist_version("cytools")
    top = next((sys.modules.get(m.__name__.split(".")[0]) for m in (mods or ()) if m is not None),
               None)
    out["toricpf"] = getattr(top, "__version__", None) if top is not None else None
    try:
        out["git"] = _git("rev-parse", "--short", "HEAD")
        out["git_describe"] = _git("describe", "--tags", "--always", "--dirty")
        # the commit does not identify the code when the tree has uncommitted changes (the
        # r3.5 and r3.6 records both say 370bcd7 / 0.1.1.dev4): say so, and hash the source
        # files, which does; scripts/ too, since generate_pf.py writes the records
        st = _git("status", "--porcelain", "--", "src", "scripts")
        out["git_dirty"] = bool(st) if st is not None else None
    except (OSError, subprocess.SubprocessError):
        out["git"] = None
    pkg = Path(top.__file__).parent if getattr(top, "__file__", None) else None
    if pkg is not None and pkg.name == "toricpf":
        files = sorted(pkg.glob("*.py"))                     # every module, linalg.py included
    else:                                                    # loose files: the ones imported
        files = sorted({Path(f) for m in (mods or ()) if m is not None
                        for f in [getattr(m, "__file__", None)] if f})
    if files:
        h = hashlib.sha1()
        for f in files:
            try:
                h.update(f.read_bytes())
            except OSError:
                h.update(str(f).encode())
        out["src_sha"] = h.hexdigest()[:12]
    return out


def stale_version(mods=None):
    """A warning (a sentence) when the installed toricpf does not name the code of this
    checkout -- hatch-vcs writes the version at install time, so an editable install keeps
    reporting the version of its last install (seven commits of the h11 = 5 ledger say
    0.1.1.dev4+g13ce04c11); None when it does, or when git cannot tell."""
    top = next((sys.modules.get(m.__name__.split(".")[0]) for m in (mods or ()) if m is not None),
               None)
    v = getattr(top, "__version__", None)
    try:
        head = _git("rev-parse", "--short=7", "HEAD")
        tag = _git("describe", "--tags", "--exact-match", "HEAD")
        desc = _git("describe", "--tags", "--always") or head
    except (OSError, subprocess.SubprocessError):
        return None
    if not v or head is None:
        return None
    fix = ("reinstall it from this checkout (pip install -e . --no-deps) so that the records name "
           "the code that ran")
    if v == "0+unknown":
        return f"toricpf is not installed from this checkout (version {v}, the checkout is at {desc}): {fix}"
    if "+g" in v:
        h = v.split("+g", 1)[1].split(".")[0]
        if not (head.startswith(h) or h.startswith(head)):
            return f"toricpf {v} is installed, but the checkout is at {desc}: {fix}"
        return None
    norm = lambda t: t.lower().lstrip("v").replace("-", "").replace("_", "")   # noqa: E731
    public = v.split("+", 1)[0]          # a tag with uncommitted changes: 1.0.0rc1+d20261112
    if tag is None or norm(tag) != norm(public):
        return f"toricpf {v} is installed, but the checkout is at {desc}: {fix}"
    return None


def derived_environment(mods, script, source=None) -> dict:
    """The environment of a run that starts from another record's operators (a targeted solve
    with known_ops): this run's code and machine, the script, and the commit that found the
    known operators as known_ops_from.  Until 4 Nov such scripts copied the input record's
    environment, so their records named the code that found the known operators (b0c4c97 on the
    h11 = 5 proofs of 3 Nov) rather than the code that ran."""
    out = dict(environment(mods), script=script)
    out["known_ops_from"] = ((source or {}).get("environment") or {}).get("git")
    return out


# ---------------------------------------------------------------- polytope lists

def polys_file(n: int, data_dir=DATA) -> Path:
    """data_dir/polys{n}, or polys{n}.txt (the names of data/'s lists)."""
    for name in (f"polys{n}", f"polys{n}.txt"):
        p = Path(data_dir) / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"no polys{n} or polys{n}.txt in {Path(data_dir).resolve()} "
                            f"(data/README.md gives the format)")


def _value(s: str):
    if s in ("True", "False"):
        return s == "True"
    try:
        return int(s)
    except ValueError:
        return s


FORMATS = """the formats read:
  * data/'s blocks: a line '# h11=4 h21=52 ... favorable=True index=17', then one
    vertex per line (integers separated by spaces);
  * PALP / Kreuzer-Skarke: a line '4 5  M:6 5 N:126 5 H:1,101 [-200]', then the matrix, one
    line per coordinate (or one per vertex);
  * vertex lists in brackets, one polytope per line, or several per line, or one list of
    polytopes for the whole file: JSON, Python lists or tuples, numpy's repr or str
    (array([...]), np.int64(1), with or without commas)."""

_PALP_HEADER = re.compile(r"^\s*(\d+)\s+(\d+)\b.*\b[MN]:")
_TOKEN = re.compile(r"(?P<call>[A-Za-z_][\w.]*\s*\()|(?P<name>[A-Za-z_][\w.]*)"
                    r"|(?P<num>[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)|(?P<open>[\[(])|(?P<close>[\])])")


def _int(s: str) -> int:
    if re.fullmatch(r"[-+]?\d+", s):
        return int(s)
    x = float(s)
    if x != int(x):
        raise ValueError(f"vertex coordinate {s} is not an integer")
    return int(x)


def _nested(text: str) -> list:
    """The bracketed lists in `text` as nested Python lists of ints, whatever the punctuation:
    '[ ]' and '( )' make lists, 'name(' ... ')' (array(, np.int64() is transparent, names and
    everything else are skipped."""
    text = re.sub(r"dtype\s*=\s*[\w.]+", " ", text)
    top, stack = [], []                        # stack entries: a list, or None for 'name('
    for m in _TOKEN.finditer(text):
        kind, tok = m.lastgroup, m.group()
        if kind == "call":
            stack.append(None)
        elif kind == "open":
            stack.append([])
        elif kind == "close":
            if not stack:
                raise ValueError(f"unbalanced {tok!r} at character {m.start()}")
            done = stack.pop()
            if done is not None:
                parent = next((s for s in reversed(stack) if s is not None), None)
                (parent if parent is not None else top).append(done)
        elif kind == "num":
            parent = next((s for s in reversed(stack) if s is not None), None)
            if parent is not None:                  # numbers outside brackets: not vertices
                parent.append(_int(tok))
    if any(s is not None for s in stack):
        raise ValueError("unbalanced brackets: the file ends inside a list")
    return top


def _vertex_matrices(x):
    """The integer matrices (lists of equally long integer lists) in a nested list, in order;
    a matrix with 4 rows of another length is read as columns of vertices."""
    if (isinstance(x, list) and len(x) >= 2 and all(isinstance(r, list) and r and
                                                     all(isinstance(v, int) for v in r) for r in x)
            and len({len(r) for r in x}) == 1):
        if len(x[0]) != 4 and len(x) == 4:
            x = [list(c) for c in zip(*x)]
        yield [tuple(v) for v in x]
    elif isinstance(x, list):
        for y in x:
            yield from _vertex_matrices(y)


def _read_blocks(path, lines):
    meta, verts, count = None, [], 0
    for no, ln in lines:
        if ln.startswith("#"):
            if meta is not None:
                yield meta, verts
            count += 1
            meta = {"index": count}
            meta.update({k: _value(v) for k, v in
                         (kv.split("=", 1) for kv in ln[1:].split() if "=" in kv)})
            verts = []
        else:
            try:
                verts.append(tuple(int(x) for x in ln.split()))
            except ValueError:
                raise ValueError(f"{path}, line {no}: {ln[:100]!r} is not a vertex (integers "
                                 f"separated by spaces); {FORMATS}") from None
    if meta is not None:
        yield meta, verts


def _read_palp(path, lines):
    i, count = 0, 0
    while i < len(lines):
        no, head = lines[i]
        m = _PALP_HEADER.match(head)
        if not m:
            raise ValueError(f"{path}, line {no}: expected a PALP header like '4 5  M:... N:...', "
                             f"found {head[:100]!r}")
        r, c = int(m.group(1)), int(m.group(2))
        rows = [[int(x) for x in ln.split()] for _, ln in lines[i + 1:i + 1 + r]]
        if len(rows) != r or any(len(row) != c for row in rows):
            raise ValueError(f"{path}, line {no}: the header promises {r} lines of {c} integers")
        verts = rows if c == 4 and r != 4 else [list(col) for col in zip(*rows)]
        count += 1
        yield {"index": count, "header": head}, [tuple(v) for v in verts]
        i += 1 + r


def read_polys(path):
    """Yield (meta, vertices) for each polytope in a list, in any of FORMATS.  meta always has
    'index' (the header line's, else the 1-based position in the file); the header's other fields
    (h21, favorable, ...) are kept, converted to int / bool where they look like one.  Without
    a 'favorable' field, glsm_classes.py asks CYTools."""
    text = Path(path).read_text()
    lines = [(no, ln.strip()) for no, ln in enumerate(text.splitlines(), 1) if ln.strip()]
    if not lines:
        return
    body = [(no, ln) for no, ln in lines if not ln.startswith("#")]
    if body and _PALP_HEADER.match(body[0][1]):
        yield from _read_palp(path, body)
    elif any(ch in ln for _, ln in body for ch in "[("):
        try:
            mats = list(_vertex_matrices(_nested("\n".join(ln for _, ln in body))))
        except ValueError as e:
            raise ValueError(f"{path}: {e}; {FORMATS}") from None
        if not mats:
            raise ValueError(f"{path}: no vertex lists found; the first line is "
                             f"{body[0][1][:100]!r}; {FORMATS}")
        for i, verts in enumerate(mats, 1):
            yield {"index": i}, verts
    else:
        yield from _read_blocks(path, lines)


def file_fingerprint(path) -> dict:
    p = Path(path)
    st = p.stat()
    return {"path": str(p.resolve()), "size": st.st_size,
            "sha1": hashlib.sha1(p.read_bytes()).hexdigest()}


# ---------------------------------------------------------------- GLSM ids

def glsm_id(glsm) -> str:
    """A short stable name for a canonical GLSM (12 hex digits of its sha1)."""
    s = json.dumps([[int(x) for x in row] for row in glsm], separators=(",", ":"))
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def h11_dir(n: int, out_dir=OUTPUTS) -> Path:
    d = Path(out_dir) / f"h11_{n}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- safe writing

def atomic_write(path, data) -> Path:
    """Write the whole file or nothing: a temporary file in the same folder, fsync, rename."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def write_json(path, obj) -> Path:
    return atomic_write(path, json.dumps(obj, indent=1, default=str) + "\n")


def read_jsonl(path) -> list:
    """The records of a JSON-lines file; a line that does not parse (a write cut short when a
    run was killed) is skipped."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def last_records(paths, keep=None) -> dict:
    """{glsm_id: the most recent record of that class} over several ledgers: the latest
    'finished_ts' wins, and within one file a later line wins over an earlier one.  With
    keep, only the records for which keep(record) is true count (1.0.0rc3: the newest record
    of each class made with the default options, for results_table.py)."""
    out = {}
    for p in paths:
        for r in read_jsonl(p):
            if keep is not None and not keep(r):
                continue
            k = r.get("glsm_id")
            old = out.get(k)
            if old is None or float(r.get("finished_ts") or 0) >= float(old.get("finished_ts") or 0):
                out[k] = r
    return out


def cz_target(h: int, k: int) -> int:
    """The number of C(z)-independent directions of I_PF of order <= k (Theorem 'cz'): C(h+k, k)
    minus the dimension of the quotient through order k (1, h+1, 2h+1, then 2h+2)."""
    from math import comb
    return comb(h + k, k) - (1, h + 1, 2 * h + 1, 2 * h + 2)[min(k, 3)]


PROOF_ROUTES = ("filtration", "rank")


def proof_problems(r: dict, soft: bool = False) -> list:
    """r3.11.76: why a record that says "proven" cannot be trusted, as phrases; [] for a sound
    one and for any record that is not proven.
    - it became proven from its checkpoint after an error (generate_pf.py before r3.11.76);
    - its rank bound is below 2h+2, or an order holds more operators than the target of
      Theorem 'cz', or its target is not the theorem's (a false operator, or the
      hypotheses failing -- solve() stops on these since r3.11.76);
    - operators it lists were not certified.
    1.0.0rc1 (a review of the release): also a record that carries no proof -- `proven` not
    true; no operators (basis_terms) or no charges; charges or operators of another h11 than
    the record's (its h11, else the number of rows of its charges); a route other than
    "filtration" or "rank"; a filtration that is not filled (an order 2 or 3 -- 2, 3 and 4 at
    h11 = 1 -- below Theorem 'cz''s target, or filled false); a rank route without the bound
    2h+2.  These three tools take such a record as proven otherwise: merge_ledgers.py,
    audit_proofs.py and scan_report.py.
    With soft=True also a rank certificate on the filled filtration other than 2h+2 (usually a
    point where the symbol ranks drop: rerun)."""
    if r.get("status") != "proven":
        return []
    out = []
    if r.get("proven") is not True:
        out.append("its status is proven but proven is not true")
    if (r.get("partial") or {}).get("killed") == "error":
        out.append("proven from a checkpoint after an error")
    Q, terms = r.get("charges"), r.get("basis_terms")
    h = r.get("h11")
    if h is None and Q:
        h = len(Q)
    if isinstance(h, bool) or not isinstance(h, int) or h < 1:
        out.append(f"h11 {h!r} is not a positive integer")
        h = None
    if not Q:
        out.append("no charges")
    elif h is not None and len(Q) != h:
        out.append(f"{len(Q)} rows of charges for h11 = {h}")
    elif r.get("glsm") and len(r["glsm"][0]) != len(Q[0]):
        out.append(f"charges with {len(Q[0])} columns for a class with {len(r['glsm'][0])}")
    if not terms:
        out.append("no operators (basis_terms)")
    elif h is not None and any(len(t[0]) != h or len(t[1]) != h for op in terms for t in op):
        out.append(f"operators in other than {h} variables")
    route = r.get("route")
    if route not in PROOF_ROUTES:
        out.append(f"route {route!r}, neither 'filtration' nor 'rank'")
    rb = r.get("rank_bound")
    dims = r.get("dims") or {}
    if h is not None:
        if isinstance(rb, int) and rb < 2 * h + 2:
            out.append(f"rank bound {rb} < 2h+2 = {2 * h + 2}")
        for k, v in dims.items():
            try:
                k, found, target = int(k), int(v[0]), int(v[1])
            except (TypeError, ValueError, IndexError):
                continue
            if found > target or target != cz_target(h, k):
                out.append(f"S_{k} {found}/{target}, Theorem 'cz' says {cz_target(h, k)}")
        if route == "filtration":
            short = []
            for k in ((2, 3, 4) if h == 1 else (2, 3)):
                v = dims.get(str(k), dims.get(k))
                try:
                    found = int(v[0])
                except (TypeError, ValueError, IndexError):
                    found = None
                if found is None or found < cz_target(h, k):
                    short.append(f"S_{k} {'?' if found is None else found}/{cz_target(h, k)}")
            if short:
                out.append("route 'filtration' but the filtration is not filled: " + " ".join(short))
            elif r.get("filled") is False:
                out.append("route 'filtration' but filled is false")
        elif route == "rank" and rb != 2 * h + 2:
            out.append(f"route 'rank' without the bound 2h+2 = {2 * h + 2} (rank bound {rb})")
    if (r.get("not_certified") or 0) > 0:
        out.append(f"{r['not_certified']} operators not certified")
    if soft and r.get("confirm_mismatch") is not None:
        out.append(f"rank certificate {r['confirm_mismatch']} on the filled filtration")
    return out


# 1.0.0rc3: which run made a record.  DEFAULT_OPTIONS: the values other than None in the options
# a run of generate_pf.py with no flags records (None stands for solve()'s own default);
# tests/test_scripts.py checks them against generate_pf.py's parser.  BOOKKEEPING_OPTIONS change
# neither what a run searches nor how it proves: its time limit, its progress logs, and whether a
# class killed at the limit keeps what it had found (partial records, on by default).
# OUTSIDE_OPTIONS: the keys that tools outside this package add to the options they copy from the
# record they start from (the development package's targeted and look-ahead solves); such tools
# also name themselves in the environment (`script`, from derived_environment) or add their own
# checkout's commit (`dev_git`).
DEFAULT_OPTIONS = {"method": "multimodular", "rows": "identity", "geometry": "fm", "box_max": 0,
                   "k_max": 6, "macaulay": "diagnostic", "chart": "auto", "goal": "basis"}
BOOKKEEPING_OPTIONS = frozenset({"timeout", "progress_logs", "partial_records"})
OUTSIDE_OPTIONS = frozenset({"targeted", "lookahead"})
PROVENANCES = ("default", "options", "outside")


def provenance(rec: dict) -> str:
    """How a record was made, for the results table and the published tables:
    - "outside": by a tool that is not part of this package (its options carry a key of
      OUTSIDE_OPTIONS, or its environment names a script other than generate_pf.py or a
      development checkout).  Such a proof is made of the same certificates and counts, and
      verify_records.py re-proves it from the record like any other;
    - "options": by generate_pf.py with an option other than its default (a larger size cap,
      --box-max, another chart or ladder, ...);
    - "default": by generate_pf.py with its default options, whatever its --timeout (and
      whether it kept progress logs and partial records).
    An option is at its default when it is None or equals DEFAULT_OPTIONS' value.  The
    defaults are this version's: a record of an earlier revision, whose defaults differed
    (Normaliz's geometry, say), may read "options"."""
    opts = rec.get("options") or {}
    env = rec.get("environment") or {}
    if (OUTSIDE_OPTIONS.intersection(opts) or env.get("script") not in (None, "generate_pf.py")
            or any(str(k).startswith("dev_") for k in env)):
        return "outside"
    if any(v is not None and k not in BOOKKEEPING_OPTIONS and v != DEFAULT_OPTIONS.get(k)
           for k, v in opts.items()):
        return "options"
    return "default"


def code_version(rec: dict) -> str:
    """A label for the code that wrote a record: its commit, '+dirty' when the source tree had
    uncommitted changes, and the hash of the source files the worker imported (records from
    r3.7 on).  Older records carry the commit only, which did not identify the code: the r3.5
    and r3.6 scans both say 370bcd7, run on uncommitted trees."""
    env = rec.get("environment") or {}
    git = env.get("git") or "?"
    if env.get("src_sha"):
        return f"{git}{'+dirty' if env.get('git_dirty') else ''} src {env['src_sha']}"
    return f"{git} (no source hash: before r3.7)"


class Ledger:
    """An append-only JSON-lines file with one writer.

    The writer holds an exclusive lock (fcntl.flock on '<file>.lock') for as long as it is
    open, so a second run on the same file stops instead of interleaving lines.  Each record
    is one line, written with a single write, flushed and fsynced; a line cut short by a kill
    is removed when the ledger is next opened.  Several processes therefore never write one
    file: the workers send their records to the one process that owns the ledger."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = self._f = None

    def __enter__(self):
        self._lock = open(self.path.with_name(self.path.name + ".lock"), "w")
        try:
            import fcntl
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:                                  # not on macOS / Linux
            pass
        except OSError:
            self._lock.close()
            raise SystemExit(f"{self.path} is being written by another run (its lock is held)")
        self._repair()
        self._f = open(self.path, "a", encoding="utf-8")
        return self

    def _repair(self):
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with open(self.path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) == b"\n":
                return
            f.seek(0)
            data = f.read()
            cut = data.rfind(b"\n") + 1
            f.truncate(cut)
        print(f"{self.path.name}: removed an incomplete last line ({len(data) - cut} bytes)")

    def append(self, rec: dict):
        self._f.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())

    def __exit__(self, *exc):
        if self._f:
            self._f.close()
        if self._lock:
            self._lock.close()                               # releases the flock
        return False


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# ---------------------------------------------------------------- signals

def stop_on_signals():
    """Make kill (TERM) and a closed terminal (HUP) act like Ctrl-C: raise KeyboardInterrupt
    in the main thread, so that worker processes are stopped and files closed.  A signal that
    is already ignored stays ignored, so a run started with nohup survives a closed terminal."""
    import signal

    def _raise(signum, frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        s = getattr(signal, name, None)
        if s is not None and signal.getsignal(s) != signal.SIG_IGN:
            signal.signal(s, _raise)


def ignore_signals():
    """In a worker process: leave Ctrl-C and a closed terminal to the parent, which stops the
    workers itself (a worker killed by the signal would be recorded as crashed)."""
    import signal
    for name in ("SIGINT", "SIGHUP"):
        s = getattr(signal, name, None)
        if s is not None:
            signal.signal(s, signal.SIG_IGN)
