"""lattice_support.py -- the Graver length of the bases in a ledger: for every operator of a
proven basis, the least k such that its z-support lies in the k-th Minkowski power of the Graver
monomial set of its chart -- the direct test of the conjecture 'bounded degree in the Graver
monomials' (pf_note, Conjecture graver), independent of the closing rung, which only bounds it
from above (the ladder is cumulative).

    python lattice_support.py 4 e693b3088fdb c57f67d59c3e      # per operator: which set holds its support
    python lattice_support.py 4 --all                           # the tally over the ledger; the classes of length >= 3
    python lattice_support.py 4 --all --out ../outputs_r36 --kmax 4 --bound 5
    python lattice_support.py 4 f7be6f970af0 --graver 4ti2      # the whole Graver basis (r3.9f)

Three things are reported per class:
  * FOUND ON (records since r3.6.2, `found_on`): the rung each operator of the unreduced basis
    was found on -- the exact answer to 'which power did this class need', since a search on
    a rung returns operators supported on that rung's monomials.  The class's ladder length
    is the largest power among them (box / last-resort / Macaulay provenance is named as
    such).  The recorded `basis` is the REDUCED presentation, and Reduce divides by
    coordinates, so its supports can leave the rung's monomial set: the two support-based
    lengths below are lengths of that presentation, not of what the ladder needed.
  * the GRAVER length of the recorded basis: the least k with support <= G^(k), G the Graver
    monomial set (0 included);
  * the LADDER length of the recorded basis: the least k with support <= Mori + Markov +
    Markov^(k) + G^(k), the cumulative set of the ladder's rungs up to the k-th powers.
The last two differ when an operator uses a Mori or Markov monomial that is not a Graver
monomial -- which happens: a Mori monomial (z^c for a Mori ray with coordinates c in the chart;
z_i when the chart's rows are the Mori rays) need not be a Graver monomial of its chart (a Mori
ray need not be conformally minimal), and a 4ti2 Markov basis element can lie outside the
TRUNCATED Graver set the package computes (graver_monomials: coefficient vectors with
|m_a| <= bound, default 3, in the chart basis -- the same set the scan uses).  --bound raises
the truncation for this test (the box has (2b+1)^h elements: seconds at h = 4).  Per class the
flags say whether the Mori monomials and the Markov monomials lie in G, and where the Markov
set came from: 4ti2, or the Graver set standing in for it (no 4ti2, or 4ti2 failed) -- only
then is 'Markov = Graver' by construction rather than a fact about the class.

Needs only the records (charges = the chart the operators are written in, mori_coords,
basis_terms) and the package's monomial sets: graver_monomials (pure Python, truncated) and
markov_monomials (4ti2; equal to the Graver set when 4ti2 is not installed).  Nothing is written.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUTPUTS, h11_dir, import_pf, last_records  # noqa: E402


def _recs(n, out_dir):
    return last_records(sorted(h11_dir(n, out_dir).glob("records*.jsonl")))


def _setup(r, pf, bound, graver: str = "scan") -> dict:
    """The chart's monomial-set setup, as mum_setup builds it, from a record; the Graver set
    at the given truncation bound (graver="scan"), or 4ti2's whole Graver basis
    (graver="4ti2", r3.9f; the scan, with a warning, without 4ti2), the Markov set from 4ti2
    when available."""
    Q = [tuple(int(x) for x in row) for row in r["charges"]]
    h = len(Q)
    mori = frozenset({(0,) * h} | {tuple(int(x) for x in c) for c in (r.get("mori_coords") or ())})
    G = pf.graver_monomials_4ti2(Q, bound) if graver == "4ti2" else pf.graver_monomials(Q, bound)
    setup = {"charges": Q, "mori_monomials": mori, "markov_monomials": None,
             "graver_monomials": frozenset(G), "graver_source": graver}
    have_4ti2 = bool((pf.four_ti_2_available() or {}).get("markov_exe"))
    setup["markov_source"] = "4ti2" if have_4ti2 else "Graver set (no 4ti2)"
    try:
        setup["markov_monomials"] = frozenset(pf.markov_monomials(Q, bound))
    except Exception as e:                                      # noqa: BLE001  (4ti2 aborting, say)
        setup["markov_monomials"] = setup["graver_monomials"]
        setup["markov_error"] = f"{type(e).__name__}: {e}"
        setup["markov_source"] = "Graver set (4ti2 failed)"
    return setup


def _supports(r) -> list:
    """One set of z-exponents per basis operator (basis_terms: [[a, b, c], ...] per operator)."""
    return [frozenset(tuple(int(x) for x in a) for a, _b, _c in terms) for terms in r.get("basis_terms") or ()]


def _least(S, sets, kmax):
    return next((k for k, P in enumerate(sets, start=1) if S <= P), kmax + 1)


def lengths(r, pf, pfp, *, kmax: int = 4, bound: int = 3, graver: str = "scan") -> dict:
    """Per operator the least power containing its support (kmax + 1 when none up to kmax
    does): 'graver' (G^(k)), 'ladder' (Mori + Markov + Markov^(k) + G^(k)), 'markov'
    (Markov^(k)); 'box' the z-degree; the flags 'mori_in_graver', 'markov_in_graver', and
    'markov_source' (4ti2, or the Graver set standing in for it)."""
    setup = _setup(r, pf, bound, graver)
    sups = _supports(r)
    G, M, T = setup["graver_monomials"], setup["markov_monomials"], None
    T = setup["mori_monomials"] | M
    # the powers truncated at the largest degree of a support: exact for the membership
    # tests (degrees add, and 0 is in every base set), and what keeps 4ti2's Graver set,
    # of degree up to 45 at h11 = 4, from blowing up the higher powers
    top = max((sum(a) for S in sups for a in S), default=0)
    PG = [pfp.lattice_power_set(setup, "graver", k, top) for k in range(1, kmax + 1)]
    PM = [pfp.lattice_power_set(setup, "markov", k, top) for k in range(1, kmax + 1)]
    PL = [T | PM[k] | PG[k] for k in range(kmax)]
    return {"graver": [_least(S, PG, kmax) for S in sups],
            "markov": [_least(S, PM, kmax) for S in sups],
            "ladder": [_least(S, PL, kmax) for S in sups],
            "box": [max((sum(a) for a in S), default=0) for S in sups],
            "mori_in_graver": setup["mori_monomials"] <= G,
            "markov_in_graver": M <= G,
            "markov_is_graver": M == G,
            "markov_source": setup["markov_source"],
            "markov_error": setup.get("markov_error"),
            "sizes": (len(setup["mori_monomials"]), len(M), len(G))}


def _fmt_k(k, kmax):
    return f">{kmax}" if k > kmax else str(k)


_POWER = re.compile(r"^\+ (\w+)\^(\d+)")


def rung_power(name):
    """The lattice power of a rung name: 1 for Mori / Markov / Graver (and a GKZ seed), k for
    markov^k / graver^k, else the family as a word ('box', 'last resort', 'macaulay', ...)."""
    if not name or name == "?":
        return "?"
    if name == "GKZ seed" or name.startswith("Mori") or name == "+ Markov" or name.startswith("+ Graver"):
        return 1
    m = _POWER.match(name)
    if m:
        return int(m.group(2))
    if "box" in name:
        return "box"
    if "last" in name:
        return "last resort"
    return name


def exact_length(found_on):
    """(ladder length from the rungs, or a word when a box / last-resort / Macaulay operator
    is in the basis; the count of operators per rung)."""
    powers = [rung_power(n) for n in found_on]
    words = sorted({p for p in powers if not isinstance(p, int)})
    ints = [p for p in powers if isinstance(p, int)]
    return (words[0] if words else (max(ints) if ints else 0)), Counter(found_on)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, help="h11")
    ap.add_argument("ids", nargs="*", help="glsm_id prefixes")
    ap.add_argument("--all", action="store_true", help="every proven class of the ledger: the tally")
    ap.add_argument("--out", default=str(OUTPUTS), help="the outputs folder (default ../outputs)")
    ap.add_argument("--kmax", type=int, default=4, help="largest power tested (default 4)")
    ap.add_argument("--bound", type=int, default=3,
                    help="truncation of the Graver set, |m_a| <= bound in the chart basis (default 3, the scan's)")
    ap.add_argument("--graver", choices=("scan", "4ti2"), default="scan",
                    help="the Graver set: the scan of the box |m_a| <= bound (default) or 4ti2's whole "
                         "Graver basis (r3.9f)")
    a = ap.parse_args()
    gname = "4ti2" if a.graver == "4ti2" else f"bound {a.bound}"
    pf, pfp, _ = import_pf()
    R = _recs(a.n, a.out)
    ids = []
    for p in a.ids:
        hits = sorted(g for g in R if g.startswith(p))
        if not hits:
            print(f"{p}: no record in {a.out}")
        ids += hits
    if a.all:
        ids += [g for g, r in sorted(R.items()) if r.get("proven") and r.get("basis_terms") and g not in ids]
    if not ids:
        ap.error("name some glsm_id prefixes, or --all")

    tally, long_ones, flags, exact, n_exact = Counter(), [], Counter(), Counter(), 0
    for g in ids:
        r = R[g]
        if not r.get("basis_terms"):
            print(f"{g}: no basis in the record ({r.get('status')})")
            continue
        L = lengths(r, pf, pfp, kmax=a.kmax, bound=a.bound, graver=a.graver)
        gl = max(L["graver"], default=0)
        ll = max(L["ladder"], default=0)
        ml = max(L["markov"], default=0)
        tally[(ll, gl)] += 1
        xl, where = (None, None)
        if r.get("found_on"):
            xl, where = exact_length(r["found_on"])
            exact[xl] += 1
            n_exact += 1
        if not L["mori_in_graver"]:
            flags[f"Mori monomials not all in the Graver set ({gname})"] += 1
        if not L["markov_in_graver"]:
            flags[f"Markov monomials not all in the Graver set ({gname})"] += 1
        if L["markov_source"] != "4ti2":
            flags[f"Markov set = {L['markov_source']}"] += 1
        elif L["markov_is_graver"]:
            flags[f"4ti2's Markov set equals the Graver set ({gname})"] += 1
        long = (xl == "box" or (isinstance(xl, int) and xl >= 3)) if xl is not None else (ll >= 3 or gl >= 3)
        if long:
            long_ones.append((g, xl, where, ll, gl, ml, max(L["box"], default=0), r.get("closing_rung"), L))
        if not a.all or len(ids) <= 12:
            m0, m1, m2 = L["sizes"]
            print(f"{g}: {r.get('status')} ({r.get('route')}{', short' if r.get('filled') is False else ''}), "
                  f"closing rung '{r.get('closing_rung')}'; "
                  + (f"found on {dict(where)} -> ladder length {xl} (exact); " if xl is not None
                     else "found_on not recorded (pre-r3.6.2 record); ")
                  + f"the recorded presentation: ladder length {_fmt_k(ll, a.kmax)}, "
                  f"Graver length {_fmt_k(gl, a.kmax)}, Markov length {_fmt_k(ml, a.kmax)}, box degree "
                  f"{max(L['box'], default=0)}; sets: Mori {m0}, Markov {m1}, Graver({gname}) {m2}; "
                  f"Mori monomials in Graver: {L['mori_in_graver']}, Markov in Graver: {L['markov_in_graver']}"
                  + (f" (Markov set = {L['markov_source']})" if L["markov_source"] != "4ti2" else
                     " (4ti2's Markov set equals the Graver set)" if L["markov_is_graver"] else "")
                  + (f"  [{L['markov_error']}]" if L.get("markov_error") else ""))
            fo = r.get("found_on") or []
            for i, S in enumerate(_supports(r)):
                print(f"    op {i + 1:2d}: order {r['orders'][i]}, {len(S):3d} z-monomials, z-degree {L['box'][i]}; "
                      f"ladder^{_fmt_k(L['ladder'][i], a.kmax)}, graver^{_fmt_k(L['graver'][i], a.kmax)}, "
                      f"markov^{_fmt_k(L['markov'][i], a.kmax)}"
                      + (f"; the unreduced basis element {i + 1} was found on '{fo[i]}'" if i < len(fo) else ""))
    if a.all:
        N = sum(tally.values())
        if n_exact:
            print(f"\n{N} proven classes of h11 = {a.n} in {a.out}; ladder length from the rungs the unreduced "
                  f"bases were found on ({n_exact} records carry it) -> classes")
            for k, c in sorted(exact.items(), key=lambda kv: (not isinstance(kv[0], int), str(kv[0]))):
                print(f"  {k}: {c}")
        print(f"\n{N} proven classes, the recorded (reduced) presentations, Graver set "
              + ("from 4ti2 (whole)" if a.graver == "4ti2" else f"truncated at |m_a| <= {a.bound}")
              + ": (ladder length, Graver length) -> classes"
              + ("" if n_exact == N else "  [Reduce can shift supports out of the rung's set: use the exact "
                 "count above where available]"))
        for (ll, gl), c in sorted(tally.items()):
            print(f"  ({_fmt_k(ll, a.kmax)}, {_fmt_k(gl, a.kmax)}): {c}")
        if flags:
            print("  flags: " + "; ".join(f"{k}: {v}" for k, v in flags.items()))
        if long_ones:
            print("classes beyond the square (exact where recorded, else by the recorded presentation):")
            for g, xl, where, ll, gl, ml, bd, rung, L in long_ones:
                print(f"  {g}: " + (f"found on {dict(where)} -> {xl}; " if xl is not None else "")
                      + f"presentation: ladder {_fmt_k(ll, a.kmax)}, Graver {_fmt_k(gl, a.kmax)}, Markov "
                      f"{_fmt_k(ml, a.kmax)}; box degree {bd}; closed on '{rung}'; Mori monomials in "
                      f"Graver {L['mori_in_graver']}, Markov in Graver {L['markov_in_graver']}")


if __name__ == "__main__":
    main()
