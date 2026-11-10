"""compare_mathematica.py -- operators from another program (e.g. your Mathematica runs) against
toricpf's answer for the same model.

    python compare_mathematica.py --charges "[[-4,0,0,1,1,1,1],[0,1,1,0,0,0,-2]]" --ops octic.m
    python compare_mathematica.py --points "[[1,0,0,0],...]" --ops five_ray.m   # CYTools, chart 0
    python compare_mathematica.py --charges ... --mori-rays ... --ops ops.m --index-base 1

--ops is a text file with the operators in Mathematica InputForm, either one list {L1, L2, ...}
or one operator per line, in the commuting variables z1..zh and theta1..thetah (z to the LEFT of
theta, theta_i = z_i d/dz_i; Subscript[\\[Theta], i] and \\[Phi]/\\[Zeta] are read too; see
PFOperator.from_string).  They must be written in the chart of --charges (rows = the
coordinates z_i); solve() works in a MUM chart, and the operators are moved into it.

Reported: whether each operator annihilates the period (an all-orders certificate), the
holonomic-rank bound of their ideal, and, order by order, dim S_k of theirs, of ours and of
the sum: equal triples mean the two sets generate the same ideal over C(z) through order k.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))   # this checkout's toricpf

import toricpf  # noqa: E402
from toricpf.ideal import PFOperator, chart_change_matrix  # noqa: E402


def split_list(text):
    """Top-level comma-separated items of a Mathematica list (or one item per line)."""
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
        items, depth, cur = [], 0, []
        for ch in s:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            if ch == "," and depth == 0:
                items.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        items.append("".join(cur))
        return [x.strip() for x in items if x.strip()]
    return [line.strip() for line in s.splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ops", required=True, help="file with the operators (Mathematica InputForm)")
    ap.add_argument("--charges", help="charge matrix (JSON), the chart the operators are written in")
    ap.add_argument("--mori-rays", help="Mori-cone rays (JSON; default: the rows of --charges)")
    ap.add_argument("--negative", default="[0]", help="equation columns (JSON), [0] for a hypersurface")
    ap.add_argument("--points", help="polytope points (JSON; needs CYTools) instead of --charges")
    ap.add_argument("--index-base", type=int, default=1, help="z1/theta1 (1) or z0/theta0 (0)")
    ap.add_argument("--z", default="z")
    ap.add_argument("--theta", default="theta")
    a = ap.parse_args()

    if a.points:
        # census chart 0, the chart operator files for --points were written in before the
        # release made min_degree's chart solve()'s default
        I = toricpf.solve(points=json.loads(a.points), mum_chart="census", verbose=False)
        Q_theirs = I.setup["charges"]
        print("--points: the operators are read in census chart 0:")
        for r in Q_theirs:
            print("   ", list(r))
    else:
        Q_theirs = [tuple(r) for r in json.loads(a.charges)]
        rays = json.loads(a.mori_rays) if a.mori_rays else Q_theirs
        I = toricpf.solve(charges=Q_theirs, mori_rays=rays,
                          negative=tuple(json.loads(a.negative)), verbose=False)
    h = len(I.setup["charges"])
    theirs = [PFOperator.from_string(s, h, index_base=a.index_base, z=a.z, theta=a.theta)
              for s in split_list(open(a.ops).read())]
    Q_ours = I.setup["charges"]
    if [tuple(r) for r in Q_theirs] != [tuple(r) for r in Q_ours]:
        N = chart_change_matrix(Q_theirs, Q_ours)
        theirs = [g.change_chart(N).strip_content().normalized() for g in theirs]
        print("moved into the MUM chart of solve():", [list(r) for r in Q_ours])
    ours = I.setup["cz"]["basis"]
    print(f"ours: {len(ours)} operators, orders {sorted(g.order for g in ours)}, "
          f"{'PROVEN' if I.setup['cz']['complete'] else 'NOT proven'} over C(z)")
    print(f"theirs: {len(theirs)} operators, orders {sorted(g.order for g in theirs)}")
    for i, g in enumerate(theirs):
        print(f"  [{i}] order {g.order}, z-degree {g.z_degree}: "
              f"{'annihilates' if I.certify(g).ok else 'does NOT annihilate'} the period")
    print("rank bound of theirs:", I.holonomic_rank_bound(ops=theirs)[0], f"(2h+2 = {2 * h + 2})")
    kmax = max(3, max(g.order for g in theirs + ours))
    for k, (dt, do, ds) in I.compare_cz(theirs, ours, kmax=kmax).items():
        print(f"  order <= {k}: dim S_k theirs {dt}, ours {do}, sum {ds}"
              + ("   same" if dt == do == ds else "   DIFFERENT"))


if __name__ == "__main__":
    main()
