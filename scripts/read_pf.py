"""read_pf.py -- the Picard-Fuchs records without the package: the standard library only.

    python read_pf.py outputs/h11_4                    # the classes by status, for each h11
    python read_pf.py outputs/h11_4 --class 3f2a9c1b   # one class (an id or a prefix): its
                                                       #   chart and its operators
    python read_pf.py outputs --check 8                # every operator of every class against
                                                       #   the fundamental period, through total
                                                       #   degree 8 (exact integers)
    python read_pf.py records_h11_5.jsonl.gz --check 6 --class 0f63

A path is a ledger (records*.jsonl, or the same gzipped), a folder of ledgers (h11_4/, every
records*.jsonl and records*.jsonl.gz in it, shards included) or a folder of such folders
(outputs/). When a class has several records the most recent one counts (the latest
finished_ts; within one file a later line wins), as everywhere in the package. The fields and
the conventions are in docs/DATA.md.

    import sys; sys.path.insert(0, "scripts")
    from read_pf import load, operators, Period, residual
    recs = load("outputs/h11_4")              # {glsm_id: its most recent record}
    r = recs["3f2a9c1b0d4e"]
    ops = operators(r)                        # [{(z-exponents, theta-exponents): int}, ...]
    P = Period(r["charges"], r["negative"])   # the fundamental period at z = 0
    residual(ops[0], P, 8)                    # {}: L varpi_0 vanishes through total degree 8

THE CONVENTIONS. z_0, ..., z_(h-1) are the coordinates of the record's chart: z_a belongs to row
a of `charges`, whose column 0 is the origin's. theta_a = z_a d/dz_a, and a term [a, b, "k"] of
`basis_terms` is the operator k z^a theta^b, z to the left of theta. The fundamental period at
the MUM point z = 0 is

    varpi_0(z) = sum over n in N^h of c(n) z^n,
    c(n) = prod_(j in negative) (-l_j . n)!  /  prod_(i not in negative) (l_i . n)!,

with l_j . n = sum_a charges[a][j] n_a, and c(n) = 0 when some l_i . n < 0 (i not in negative)
or some l_j . n > 0 (j in negative); in the record's chart that support lies in N^h. Since
theta^b z^n = n^b z^n, the coefficient of z^m in L varpi_0 is the sum over the terms [a, b, k]
of k (m - a)^b c(m - a). The operators of a record annihilate varpi_0 to all orders (the
package proves each by a certificate); --check tests it through a degree, as a reader's check
of the data and of these conventions.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from math import factorial, prod
from pathlib import Path

# ---------------------------------------------------------------- records


def ledger_files(paths) -> list:
    """The ledgers named by `paths`: files as given; for a folder its records*.jsonl(.gz), or,
    when it has none, those of its h11_* folders."""
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(p.glob("records*.jsonl")) + sorted(p.glob("records*.jsonl.gz"))
            if not found:
                found = (sorted(p.glob("h11_*/records*.jsonl"))
                         + sorted(p.glob("h11_*/records*.jsonl.gz")))
            out += found
        elif p.exists():
            out.append(p)
        else:
            raise FileNotFoundError(p)
    return out


def read_jsonl(path):
    """The records of one ledger, in order; a line that does not parse (a write cut short when
    a run was killed) is skipped."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def load(*paths, keep=None) -> dict:
    """{glsm_id: the most recent record of that class} over the ledgers that `paths` name: the
    latest finished_ts wins, and within one file a later line wins. With keep, only the records
    for which keep(record) is true count."""
    out = {}
    for p in ledger_files(paths):
        for r in read_jsonl(p):
            if keep is not None and not keep(r):
                continue
            k = r.get("glsm_id")
            old = out.get(k)
            if old is None or float(r.get("finished_ts") or 0) >= float(old.get("finished_ts") or 0):
                out[k] = r
    return out


def find(recs: dict, prefix: str) -> dict:
    """The record whose glsm_id starts with `prefix` (it must be unique)."""
    hits = [k for k in recs if k and k.startswith(prefix)]
    if len(hits) != 1:
        raise KeyError(f"{prefix!r} matches {len(hits)} classes" + (f": {sorted(hits)[:5]}" if hits else ""))
    return recs[hits[0]]


# ---------------------------------------------------------------- operators


def operators(record) -> list:
    """The record's basis as [{(a, b): c}]: a the z-exponents, b the theta-exponents (tuples of
    ints), c an int; the operator is sum c z^a theta^b, z to the left of theta."""
    out = []
    for g in record.get("basis_terms") or ():
        L = {}
        for a, b, c in g:
            k = (tuple(int(x) for x in a), tuple(int(x) for x in b))
            L[k] = L.get(k, 0) + int(c)
        out.append({k: c for k, c in L.items() if c})
    return out


def order(L: dict) -> int:
    return max((sum(b) for a, b in L), default=0)


def z_degree(L: dict) -> int:
    return max((sum(a) for a, b in L), default=0)


def _monomial(name: str, e) -> str:
    return "*".join(f"{name}{i}" + (f"^{k}" if k > 1 else "") for i, k in enumerate(e) if k)


def to_str(L: dict, z: str = "z", theta: str = "θ") -> str:
    """L expanded, grouped by its z-monomials, z to the left of theta:
    'θ0^2 - z0*(3*θ0^2 + θ0*θ1)'. theta='t' for plain ASCII."""
    groups = {}
    for (a, b), c in L.items():
        groups.setdefault(a, []).append((b, c))
    parts = []
    for a in sorted(groups, key=lambda a: (sum(a), tuple(-x for x in a))):
        terms = sorted(groups[a], key=lambda t: (-sum(t[0]), tuple(-x for x in t[0])))
        poly = []
        for b, c in terms:
            m = _monomial(theta, b)
            mag = abs(c)
            body = (f"{mag}*{m}" if mag != 1 else m) if m else str(mag)
            poly.append(("-" if c < 0 else "+", body))
        zm = _monomial(z, a)
        if not zm:
            parts += poly
        elif len(terms) == 1:
            (b, c), = terms
            mag = abs(c)
            body = "*".join(x for x in (str(mag) if mag != 1 else "", zm, _monomial(theta, b)) if x)
            parts.append(("-" if c < 0 else "+", body))
        else:
            # a single sign outside the bracket when every term is negative
            if all(s == "-" for s, _ in poly):
                inner = " + ".join(body for _, body in poly)
                parts.append(("-", f"{zm}*({inner})"))
            else:
                inner = poly[0][1] if poly[0][0] == "+" else "-" + poly[0][1]
                inner += "".join(f" {s} {body}" for s, body in poly[1:])
                parts.append(("+", f"{zm}*({inner})"))
    if not parts:
        return "0"
    s, body = parts[0]
    out = ("-" if s == "-" else "") + body
    return out + "".join(f" {s} {body}" for s, body in parts[1:])


# ---------------------------------------------------------------- the period


class Period:
    """The fundamental period at the MUM point z = 0 of a chart: c(n) on demand, exactly.

    `charges`: the h x (number of columns) charge matrix of the record, column 0 the origin's
    (entries <= 0, every row summing to 0 for a hypersurface); `negative`: the equation columns
    ([0] for a hypersurface)."""

    def __init__(self, charges, negative=(0,)):
        rows = [tuple(int(x) for x in r) for r in charges]
        neg = sorted({int(j) for j in negative})
        if not rows or not rows[0]:
            raise ValueError("empty charge matrix")
        if neg == [0] and any(sum(r) for r in rows):
            raise ValueError("the charge rows do not sum to zero: not a CY charge matrix with "
                             "its origin column first")
        if any(r[j] > 0 for r in rows for j in neg):
            raise ValueError(f"the equation columns {neg} must be <= 0")
        self.rows = rows
        self.h = len(rows)
        self.ncol = len(rows[0])
        self.negative = neg
        self.positive = [j for j in range(self.ncol) if j not in neg]
        self._c = {}

    def coeff(self, n) -> int:
        n = tuple(int(x) for x in n)
        v = self._c.get(n)
        if v is None:
            dots = [sum(r[j] * x for r, x in zip(self.rows, n)) for j in range(self.ncol)]
            if any(dots[j] < 0 for j in self.positive) or any(dots[j] > 0 for j in self.negative):
                v = 0
            else:
                num = prod(factorial(-dots[j]) for j in self.negative)
                den = prod(factorial(dots[j]) for j in self.positive)
                v, rest = divmod(num, den)
                if rest:
                    raise ValueError(f"non-integral coefficient at n = {n}: check the charges")
            self._c[n] = v
        return v

    def series(self, degree: int) -> dict:
        """{n: c(n)} for the n in N^h of total degree <= degree with c(n) != 0."""
        return {n: c for n in monomials(self.h, degree) if (c := self.coeff(n))}


def monomials(h: int, degree: int):
    """The exponent vectors in N^h of total degree <= degree, degree by degree."""
    for d in range(degree + 1):
        yield from _compositions(d, h)


def _compositions(d: int, h: int):
    if h == 1:
        yield (d,)
        return
    for first in range(d, -1, -1):
        for rest in _compositions(d - first, h - 1):
            yield (first,) + rest


def residual(L: dict, period: Period, degree: int) -> dict:
    """{m: the coefficient of z^m in L varpi_0} for the m of total degree <= degree where it is
    not zero: {} when L annihilates the period through that degree."""
    by_a = {}
    for (a, b), c in L.items():
        if len(a) != period.h or len(b) != period.h:
            raise ValueError(f"a term has {len(a)} z- and {len(b)} theta-exponents; the chart has "
                             f"{period.h} rows")
        if min(a) < 0 or min(b) < 0:
            raise ValueError(f"negative exponent in the term {a}, {b}")
        if c:
            by_a.setdefault(a, []).append((b, c))
    out = {}
    for n, cn in period.series(degree).items():
        dn = sum(n)
        for a, terms in by_a.items():
            if dn + sum(a) > degree:
                continue
            v = 0
            for b, c in terms:
                t = c
                for x, e in zip(n, b):
                    if e:
                        t *= x ** e
                v += t
            if v:
                m = tuple(x + y for x, y in zip(n, a))
                out[m] = out.get(m, 0) + v * cn
    return {m: v for m, v in out.items() if v}


def check(record, degree: int) -> list:
    """[(operator number from 1, the first m where L varpi_0 does not vanish, how many)] over the
    record's operators; [] when each annihilates varpi_0 through `degree`."""
    P = Period(record["charges"], record.get("negative") or (0,))
    bad = []
    for i, L in enumerate(operators(record), 1):
        res = residual(L, P, degree)
        if res:
            first = min(res, key=lambda m: (sum(m), m))
            bad.append((i, first, len(res)))
    return bad


# ---------------------------------------------------------------- the command line


def summary(recs: dict) -> list:
    """One line per h11: the classes by status, the short ones, c3."""
    by_h = {}
    for r in recs.values():
        by_h.setdefault(r.get("h11"), []).append(r)
    lines = []
    for h in sorted(by_h, key=lambda x: (x is None, x)):
        rs = by_h[h]
        st = Counter(r.get("status") for r in rs)
        short = sum(1 for r in rs if r.get("status") == "proven" and r.get("filled") is False)
        c3 = Counter(r.get("c3") for r in rs if r.get("c3") is not None)
        npoly = sum(len(r.get("polytopes") or ()) for r in rs)
        parts = [f"{st[s]} {s}" for s in ("proven", "not proven", "timeout", "crashed", "error") if st[s]]
        parts += [f"{v} {s}" for s, v in sorted(st.items(), key=lambda kv: str(kv[0]))
                  if s not in ("proven", "not proven", "timeout", "crashed", "error")]
        line = f"h11 = {h}: {len(rs)} classes"
        line += f" ({npoly} polytopes)" if npoly else ""
        line += ": " + ", ".join(parts)
        line += f"; short {short}" if short else ""
        if c3:
            line += "; c3: " + ", ".join(f"{k} in {v}" for k, v in sorted(c3.items()))
        lines.append(line)
    return lines


def describe(r: dict) -> str:
    """One class: its status, chart, polytopes and operators, readable."""
    ops = operators(r)
    head = f"GLSM {r.get('glsm_id')}  h11={r.get('h11')}  {r.get('status')}"
    if r.get("route"):
        head += f" ({r['route']})"
    if r.get("status") == "proven" and r.get("filled") is False:
        head += "  short"
    head += f"  {len(ops)} operators"
    if ops:
        head += f", orders {[order(L) for L in ops]}"
    if r.get("c3") is not None:
        head += f", c3 = {r['c3']}"
    lines = [head,
             f"  glsm       {json.dumps(r.get('glsm'))}",
             f"  chart      {json.dumps(r.get('charges'))}   (row a: z_a; column 0 the origin)",
             f"  negative   {json.dumps(r.get('negative'))}"]
    polys = r.get("polytopes") or ()
    if polys:
        lines.append(f"  polytopes  {len(polys)}: " + "; ".join(
            f"#{p.get('index')} h21={p.get('h21')}" for p in polys[:8]) + (" ..." if len(polys) > 8 else ""))
    for i, L in enumerate(ops, 1):
        lines.append(f"  op {i:<3}     order {order(L)}, z-degree {z_degree(L)}, {len(L)} terms")
        lines.append(f"             {to_str(L)}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="ledgers, output folders, or a folder of them")
    ap.add_argument("--class", dest="cls", help="one class: a glsm_id or a unique prefix")
    ap.add_argument("--check", type=int, metavar="D",
                    help="apply every operator to the period through total degree D")
    a = ap.parse_args(argv)
    recs = load(*a.paths)
    if not recs:
        print("no records")
        return 1
    if a.cls:
        recs = {a.cls: find(recs, a.cls)}
    if a.check is None:
        if a.cls:
            print(describe(next(iter(recs.values()))))
        else:
            print("\n".join(summary(recs)))
        return 0
    failed = n_ops = n_cls = deep = 0
    for gid in sorted(recs, key=lambda k: (recs[k].get("h11") or 0, k)):
        r = recs[gid]
        if not r.get("basis_terms") or not r.get("charges"):
            continue
        n_cls += 1
        n_ops += len(r["basis_terms"])
        deep += sum(1 for L in operators(r) if z_degree(L) > a.check)
        bad = check(r, a.check)
        if bad:
            failed += 1
            for i, m, k in bad:
                print(f"{r.get('glsm_id')}: operator {i} does not annihilate the period: "
                      f"z^{list(m)} and {k - 1} more coefficients through degree {a.check}")
        elif a.cls:
            print(f"{r.get('glsm_id')}: {len(r['basis_terms'])} operators annihilate the period "
                  f"through degree {a.check}")
    print(f"{n_cls} classes, {n_ops} operators checked through total degree {a.check}: "
          + ("all annihilate the period" if not failed else f"{failed} classes FAIL")
          + (f" ({deep} operators have terms of z-degree above {a.check}, which this degree does"
             " not reach)" if deep else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
