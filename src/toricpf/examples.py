"""
toricpf.examples -- every stored model, as plain data, and the Kreuzer-Skarke lists in data/.

    from toricpf.examples import EXAMPLES, operators, ks_polytopes
    ex = EXAMPLES["OCTIC"]
    toricpf.solve(charges=ex["charges"], mori_rays=ex["mori_rays"])

EXAMPLES[name] is a dict with "name" (a description), "charges" (the GLSM charge matrix:
origin column first, or the equation columns first for a complete intersection) and
"mori_rays" (relation vectors, same columns), and where they apply "vertices" / "points" (the
polytope in the N lattice; "points" in the order of the charge columns), "mum_charges" (a MUM
chart), "negative" (the equation columns of a complete intersection), "kappa" (triple
intersection numbers) and "operators" (strings; operators(name) parses them).

Kreuzer-Skarke hypersurfaces
  QUINTIC        P^4[5], h11 = 1, with its operator
  OCTIC          P(1,1,2,2,2)[8], h11 = 2, with the published pair (CDFKM; HKTY Appendix A),
                 written in the chart mum_charges
  P1FOUR         (P^1)^4[2,2,2,2], h11 = 4: the published four-moduli model (HKTY)
  FIVE_RAY       h11 = 4, h21 = 52: a Mori cone with five rays (not simplicial)
  X30            the resolution of X_30 in P(1,2,2,10,15), h11 = 4: a simplicial Mori cone of
                 index 2; the 11 operators found in the LLL chart, and kappa
  H5             P(1,2,3,12,18)[36], h11 = 5: one MUM chart, with ten operators
  THIN5          h11 = 5 with a thin MUM-chart support, with ten operators and four FALSE ones
Complete intersections, not in the Kreuzer-Skarke list
  HULEK_VERRILL  two (1,1,1,1,1) hypersurfaces in (P^1)^5, h11 = 5 (and a scrambled basis)
  P5_33          two cubics in P^5, h11 = 1, with its operator

SIMPLICIAL holds products of toric surfaces and P^1-bundles whose Mori cones are simplicial and
unimodular; simplicial_test(name) runs the "z-degree <= 1 in the Mori coordinates" test on one.
ks_polytopes(h11) reads data/polys{h11}.txt (format in data/README.md).

    python -m toricpf.examples "P2 x F2"        # simplicial_test on one or more models
"""
import ast
import sys
import time
from pathlib import Path

from .ideal import GLSMPeriod, PFIdeal, PFOperator, graver_monomials, lattice_basis_is_markov

EXAMPLES = {}

EXAMPLES["FIVE_RAY"] = dict(
    name="five-ray h11=4 example (note, Section 'The example')",
    vertices=[(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 1, 2), (-2, -2, -3, -2)],
    points=[(0, 0, 0, 0), (-2, -2, -3, -2), (0, 0, 1, 0), (0, 0, 1, 2), (0, 1, 0, 0),
            (1, 0, 0, 0), (-1, -1, -1, -1), (-1, -1, -1, 0), (0, 0, 1, 1)],
    charges=[[0, 0, 0, 1, 0, 0, 1, -1, -1],
             [0, 0, 1, 0, 0, 0, -1, 1, -1],
             [0, 1, 0, 0, 0, 0, -1, -1, 1],
             [-4, 0, 1, 0, 1, 1, 0, 1, 0]],
    mori_rays=[(0, 1, 1, 0, 0, 0, -2, 0, 0), (0, 0, 1, 1, 0, 0, 0, 0, -2),
               (-4, 0, 0, -1, 1, 1, 0, 1, 2), (0, 0, -1, 0, 0, 0, 1, -1, 1),
               (-4, -1, 0, 0, 1, 1, 2, 1, 0)],
    # a MUM chart: rows r4, r3 - r1, r2, r1 (dual to the nef classes K3, K1, K4, K2)
    mum_charges=[[0, 0, -1, 0, 0, 0, 1, -1, 1],
                 [-4, -1, -1, -1, 1, 1, 2, 1, 2],
                 [0, 0, 1, 1, 0, 0, 0, 0, -2],
                 [0, 1, 1, 0, 0, 0, -2, 0, 0]],
    # a chart satisfying (a) but not (b): the rays r1, r2, r3, r4
    bad_charges=[[0, 1, 1, 0, 0, 0, -2, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0, -2],
                 [-4, 0, 0, -1, 1, 1, 0, 1, 2], [0, 0, -1, 0, 0, 0, 1, -1, 1]],
    kappa=None,
    operators=None,
)

_X30_OPS = r"""
(θ1 - 2*θ2)*(θ0 + θ1 + θ2 - θ3) - z1*(2*θ1 + θ2 - θ3)*(2*θ1 + θ2 - θ3 + 1)
(θ0 - θ1 + 2*θ2 + θ3)*(θ0 + θ1 + θ2 - θ3) - z0*(2*θ0 - θ3)*(2*θ0 - θ3 + 1) + z1*(2*θ1 + θ2 - θ3)*(2*θ1 + θ2 - θ3 + 1)
-(5*θ0*θ2 - θ0*θ3 - 2*θ1^2 + 2*θ1*θ2 + 4*θ1*θ3 + 4*θ2^2 - 3*θ2*θ3 - θ3^2) - 2*z1*(2*θ1 + θ2 - θ3)*(2*θ1 + θ2 - θ3 + 1) - 3*z3*(3*θ3 + 2)*(θ0 + θ1 + θ2 - θ3) + 6*z0*z3*(2*θ0 - θ3)*(3*θ3 + 2)
-z0*(10*θ0*θ2 - 2*θ0*θ3 - 4*θ1^2 + 4*θ1*θ2 + 2*θ1*θ3 + 8*θ2^2 - 9*θ2*θ3 + θ3^2) + 3*z3*(3*θ2 - 2*θ3 - 1)*(θ0 + θ1 + θ2 - θ3) - 4*z0*z1*(2*θ1 + θ2 - θ3)*(2*θ1 + θ2 - θ3 + 1) - 3*z0*z3*(4*θ0*θ1 + 4*θ0*θ2 - 8*θ0*θ3 - 4*θ0 - 8*θ1*θ3 - 2*θ1 - 8*θ2*θ3 - 2*θ2 + 7*θ3^2 + 3*θ3) + 3*z1*z3*(2*θ1 + θ2 - θ3)*(2*θ1 + θ2 - θ3 + 1)
-z0*(10*θ0*θ2 - 2*θ0*θ3 - 2*θ1^2 + 2*θ1*θ2 + 7*θ1*θ3 + 4*θ2^2 - 4*θ2*θ3 - 2*θ3^2) - 2*z0*z1*(10*θ0*θ2 - 2*θ0*θ3 + 8*θ1*θ2 - 2*θ1*θ3 + 2*θ1 + 9*θ2^2 - 11*θ2*θ3 + θ2 + 2*θ3^2 - θ3) - 6*z0*z3*(3*θ3 + 2)*(θ0 + θ1 + θ2 - θ3) + 3*z1*z3*(θ2 - 3*θ3 - 2)*(θ0 + θ1 + θ2 - θ3) + 12*z0^2*z3*(2*θ0 - θ3)*(3*θ3 + 2) - 8*z0*z1^2*(2*θ1 + θ2 - θ3)*(2*θ1 + θ2 - θ3 + 1) - 6*z0*z1*z3*(2*θ0*θ2 - 6*θ0*θ3 - 4*θ0 - 4*θ2*θ3 - θ2 + 3*θ3^2 + 2*θ3)
(θ0 + θ3)*(5*θ2 - θ3) + 3*z3*(3*θ3 + 2)*(θ0 + θ1 + θ2 - θ3) - 6*z0*z3*(2*θ0 - θ3)*(3*θ3 + 2) - 6*z1*z3*(3*θ3 + 2)*(2*θ1 + θ2 - θ3) + 36*z1*z3^2*(3*θ3 + 5)*(θ0 + θ1 + θ2 - θ3) - 72*z0*z1*z3^2*(3*θ3 + 5)*(2*θ0 - 4*θ3 - 1)
θ2^2*(θ0 + θ1 + θ2 - θ3) - 2*z1*θ2^2*(2*θ1 + θ2 - θ3) + z2*(θ1 - 2*θ2)*(θ1 - 2*θ2 - 1)*(5*θ2 - θ3 + 4)
6*θ2^2*(θ0 + θ1 + θ2 - θ3) - 7*z1*θ2^2*(2*θ1 + θ2 - θ3) + z2*(θ1 - 2*θ2)*(θ1 - 2*θ2 - 1)*(5*θ1 + 20*θ2 - 6*θ3 + 14)
10*θ0^2*θ2 - 2*θ0^2*θ3 + 5*θ0*θ2*θ3 - θ0*θ3^2 + 4*θ1^3 - 10*θ1^2*θ3 - 12*θ1*θ2^2 + 10*θ1*θ2*θ3 + 4*θ1*θ3^2 - 8*θ2^3 + 20*θ2^2*θ3 - 13*θ2*θ3^2 + θ3^3 + 2*z1*(2*θ1 + θ2 - θ3)*(2*θ1 + θ2 - θ3 + 1)*(2*θ0 - 2*θ1 - 2*θ2 + 3*θ3 - 2) - 3*z3*(3*θ3 + 1)*(3*θ3 + 2)*(θ0 + θ1 + θ2 - θ3)
(θ0 + θ3)*(2*θ0 - θ3)*(5*θ2 - θ3) - 3*z3*(3*θ3 + 1)*(3*θ3 + 2)*(θ0 + θ1 + θ2 - θ3) + 6*z1*z3*(3*θ3 + 1)*(3*θ3 + 2)*(2*θ1 + θ2 - θ3)
5*z0*θ2^2*(4*θ0 + 2*θ1 + 2*θ2 - 3*θ3) - 72*z0*z1*θ2^2*(θ0 + θ1 + θ2 - θ3) - 5*z0*z2*(30*θ0*θ2^2 - 26*θ0*θ2*θ3 + 20*θ0*θ2 + 4*θ0*θ3^2 - 4*θ0*θ3 + 6*θ1^2*θ3 - 4*θ1^2 - 6*θ1*θ2^2 - 5*θ1*θ2*θ3 + 2*θ1*θ2 - 3*θ1*θ3^2 + 2*θ1*θ3 + 12*θ2^3 - 29*θ2^2*θ3 + 12*θ2^2 + 19*θ2*θ3^2 - 14*θ2*θ3 - 2*θ3^3 + 2*θ3^2) + 15*z2*z3*(3*θ2 - 2*θ3)*(3*θ2 - 2*θ3 - 1)*(θ0 + θ1 + θ2 - θ3) + 64*z0*z1^2*θ2^2*(2*θ1 + θ2 - θ3) + 2*z0*z1*z2*(56*θ1^2*θ3 - 44*θ1^2 + 150*θ1*θ2^2 - 4*θ1*θ2*θ3 + 196*θ1*θ2 - 50*θ1*θ3^2 + 24*θ1*θ3 + 44*θ1 - 425*θ2^3 + 209*θ2^2*θ3 - 491*θ2^2 - 55*θ2*θ3^2 + 132*θ2*θ3 - 138*θ2 + 15*θ3^3 - 25*θ3^2 + 10*θ3) - 15*z0*z2*z3*(36*θ0*θ2^2 - 48*θ0*θ2*θ3 - 12*θ0*θ2 + 16*θ0*θ3^2 + 8*θ0*θ3 + 9*θ1*θ3^2 + 9*θ1*θ3 + 2*θ1 - 72*θ2^2*θ3 - 18*θ2^2 + 51*θ2*θ3^2 + 3*θ2*θ3 - 4*θ2 - 14*θ3^3 - 6*θ3^2)
"""

EXAMPLES["X30"] = dict(
    name="X_30 in P(1,2,2,10,15), resolved: simplicial Mori cone of index 2",
    vertices=[(-15, -10, -2, -2), (0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 0, 0), (1, 0, 0, 0)],
    points=[(0, 0, 0, 0), (-15, -10, -2, -2), (0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 0, 0),
            (1, 0, 0, 0), (-7, -5, -1, -1), (-9, -6, -1, -1), (-3, -2, 0, 0)],
    charges=[[0, 1, 0, 0, 0, 1, -2, 0, 0],
             [0, 1, 0, 0, 0, 0, 0, -2, 1],
             [0, 1, 1, 1, 0, 0, 0, -1, -2],
             [-3, -1, 0, 0, 1, 1, 1, 1, 0]],
    mori_rays=[(0, 0, 2, 2, 0, -1, 2, 0, -5), (-3, -2, 0, 0, 1, 0, 3, 1, 0),
               (0, 1, 0, 0, 0, 0, 0, -2, 1), (0, 0, 0, 0, 0, 1, -2, 2, -1)],
    # Kahler rays K1..K4 in the coordinates dual to the LLL rows, (K1+K4)/2 integral;
    # a MUM chart = dual basis of {K1, K2, K3, (K1+K4)/2} (mum_setup, basis 0)
    mum_charges=[[0, 0, -1, -1, 0, 1, -2, 1, 2],
                 [0, 1, 0, 0, 0, 0, 0, -2, 1],
                 [-3, -2, 0, 0, 1, 0, 3, 1, 0],
                 [0, 0, 2, 2, 0, -1, 2, 0, -5]],
    kappa={(0, 0, 0): 7, (0, 0, 1): 2, (0, 0, 2): 1, (0, 0, 3): 5, (0, 1, 1): 4, (0, 1, 2): 2,
           (0, 1, 3): 10, (0, 2, 2): 1, (0, 2, 3): 5, (0, 3, 3): 25, (1, 1, 1): 3, (1, 1, 2): 1,
           (1, 1, 3): 8, (1, 2, 2): 1, (1, 2, 3): 4, (1, 3, 3): 20, (2, 2, 2): 0, (2, 2, 3): 2,
           (2, 3, 3): 10, (3, 3, 3): 50},
    operators=[s for s in _X30_OPS.strip().splitlines()],
    operators_index_base=0,
)


EXAMPLES["OCTIC"] = dict(
    name="X_8 in P(1,1,2,2,2): the classic two-moduli model (CDFKM; HKTY Appendix A)",
    vertices=[(1, 0, 0, 0), (-1, -2, -2, -2), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)],
    points=[(0, 0, 0, 0), (1, 0, 0, 0), (-1, -2, -2, -2), (0, 1, 0, 0), (0, 0, 1, 0),
            (0, 0, 0, 1), (0, -1, -1, -1)],
    # mirror family  p = x1^8 + x2^8 + x3^4 + x4^4 + x5^4 - 8 psi x1x2x3x4x5 - 2 phi (x1x2)^4
    # columns: (a0; a1..a5, a6) with a0 the interior point, a6 the extra point (x1x2)^4.
    # HKTY's own labelling, l^(1) first: their c(n1,n2) = (4n1)!/((n1!)^3 (n2!)^2 (n1-2n2)!)
    charges=[[-4, 0, 0, 1, 1, 1, 1],      # z1 = a3a4a5a6/a0^4 = -phi / 2^11 psi^4
             [0, 1, 1, 0, 0, 0, -2]],     # z2 = a1a2/a6^2   =  1 / 2^2 phi^2
    mori_rays=[(-4, 0, 0, 1, 1, 1, 1), (0, 1, 1, 0, 0, 0, -2)],
    # the same chart with the two coordinates swapped (z0 = exceptional), in which the
    # operators below are written -- the unique MUM chart up to this relabelling
    mum_charges=[[0, 1, 1, 0, 0, 0, -2], [-4, 0, 0, 1, 1, 1, 1]],
    operators_index_base=0,
    # L1 is literally the GKZ box of the exceptional charge; L2 is the order-3
    # factor of the order-4 box of l^(1), which it makes redundant
    operators=["theta0^2 - z0*(2*theta0 - theta1)*(2*theta0 - theta1 + 1)",
               "theta1^2*(2*theta0 - theta1)"
               " + 8*z1*(2*theta1 + 1)*(4*theta1 + 1)*(4*theta1 + 3)"],
)


EXAMPLES["H5"] = dict(
    name="P(1,2,3,12,18)[36]: h11 = 5, one MUM chart, Mori cone the orthant (note, Ex. 'h5')",
    vertices=[(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (-18, -12, -3, -2)],
    # the MUM chart solve() finds; the Mori rays are its rows (unit vectors in the chart)
    charges=[[-6, -1, 0, 0, 2, 3, 1, 1, 0, 0],
             [0, 0, 0, 0, 0, 0, 1, -1, -1, 1],
             [0, 0, 0, 1, 0, 0, 0, 0, 1, -2],
             [0, 0, 1, 0, 0, 0, 0, 1, -1, -1],
             [0, 1, 0, 0, 0, 0, -2, 0, 1, 0]],
    mori_rays=[(-6, -1, 0, 0, 2, 3, 1, 1, 0, 0), (0, 0, 0, 0, 0, 0, 1, -1, -1, 1),
               (0, 0, 0, 1, 0, 0, 0, 0, 1, -2), (0, 0, 1, 0, 0, 0, 0, 1, -1, -1),
               (0, 1, 0, 0, 0, 0, -2, 0, 1, 0)],
    operators_index_base=0,
    # the C(z)-minimal set of a solve() run with 4ti2 (Markov rung, 12 z-monomials):
    # ten order-2 operators, c_3 = 0, rank bound 12, all certified
    operators=[
        "(theta0 - theta4)*(theta1 - theta2 + theta3 - theta4) - z4*(theta0 + theta1 - 2*theta4)*(theta0 + theta1 - 2*theta4 - 1)",
        "theta3*(theta0 - theta1 + theta3) + z3*(theta1 - 2*theta2 - theta3)*(theta1 - theta2 + theta3 - theta4)",
        "theta2*(theta1 - theta2 + theta3 - theta4) + z2*(theta1 - 2*theta2 - theta3)*(theta1 - 2*theta2 - theta3 - 1)",
        "(theta0 + theta1 - 2*theta4)*(theta1 - 2*theta2 - theta3) + z1*(theta0 - theta1 + theta3)*(theta1 - theta2 + theta3 - theta4)",
        "theta0*(theta1 - 2*theta2 - theta3) - 12*z0*z1*z4*(6*theta0 + 1)*(6*theta0 + 5)",
        "theta3*(theta0 + theta1 - 2*theta4) + z1*theta3*(theta0 - theta1 + theta3) - z1*z3*(theta1 - theta2 + theta3 - theta4)*(theta2 + 2*theta3 - theta4 + 1)",
        "theta2*(theta0 + theta2 - theta3 - theta4) + z2*(theta1 - 2*theta2 - theta3)*(theta0 + 2*theta2 + theta3 - 2*theta4 + 1) + z1*z2*(theta0 - theta1 + theta3)*(theta2 + 2*theta3 - theta4)",
        "theta0*(theta1 - 2*theta2 - theta3) + 432*z0*(theta0 - theta4)*(theta1 - 2*theta2 - theta3) + 12*z0*z1*z4*(36*theta0*theta3 - 72*theta0*theta4 - 36*theta0 - 36*theta1^2 + 36*theta1*theta3 + 72*theta1*theta4 - 72*theta3*theta4 - 5)",
        "theta2*(theta1 - theta4) - z1*theta2*(theta1 - theta2 + theta3 - theta4) + z1*z2*(theta1 - 2*theta2 - theta3)*(2*theta2 - theta4 + 1) + z1^2*z2*z4*(theta0 - theta1 + theta3)*(2*theta1 - theta3 - 2*theta4 + 1)",
        "theta3*(theta0 + theta1 + theta3 - 2*theta4) + z1*theta3*(theta0 - theta1 + theta3) - z3*(theta2 - theta3)*(theta1 - 2*theta2 - theta3) - 2*z4*theta3*(theta0 + theta1 - 2*theta4) - z1*z3*(4*theta3 - theta4 + 2)*(theta1 - theta2 + theta3 - theta4) - 2*z1*z4*theta3*(theta0 - theta1 + theta3) + z1*z3*z4*(-2*theta0*theta2 + 3*theta0*theta3 + theta0 + 7*theta1*theta3 - 2*theta1*theta4 + 3*theta1 - 2*theta2^2 - 2*theta2*theta3 + 4*theta2*theta4 - 2*theta2 + 4*theta3^2 - 12*theta3*theta4 + 2*theta3 + 2*theta4^2 - 4*theta4)",
    ],
)


EXAMPLES["THIN5"] = dict(
    name="h11 = 5 with a thin MUM-chart support: n_0 = k first at |n| = 26k (note, Ex. 'thin')",
    vertices=[(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (-1, 0, -1, 0), (-3, -3, -2, 0), (0, 0, 0, 1),
              (-4, -4, -3, -1)],
    # the MUM chart solve() finds; the Mori rays are its rows
    charges=[[-1, 0, 0, 0, 1, -2, 0, 1, 1, 0],
             [0, 0, 1, 0, 0, 0, 0, 0, 1, -2],
             [0, 0, 0, 0, 0, 1, 0, 0, -2, 1],
             [-3, 1, 0, 0, 0, -2, 1, 0, 3, 0],
             [0, 0, -1, 1, 0, 0, -1, 0, 0, 1]],
    mori_rays=[(-1, 0, 0, 0, 1, -2, 0, 1, 1, 0), (0, 0, 1, 0, 0, 0, 0, 0, 1, -2),
               (0, 0, 0, 0, 0, 1, 0, 0, -2, 1), (-3, 1, 0, 0, 0, -2, 1, 0, 3, 0),
               (0, 0, -1, 1, 0, 0, -1, 0, 0, 1)],
    # the support cone is simplicial and unimodular: support_chart() gives these rays
    support_rays=[(0, 1, 2, 1, 0), (0, 1, 2, 1, 1), (0, 3, 4, 2, 2), (0, 5, 7, 3, 3), (1, 7, 10, 4, 4)],
    operators_index_base=0,
    # PROVEN: ten order-2 operators generate I_PF over C(z) (c_3 = 0, rank 12; their
    # z^0-parts span (I_0)_2, Hilbert function (1,5,5,1,0) with no completion).  The
    # last three came from the Graver rung after the search was deepened past |N| = 88.
    operators=['theta4*(2*theta1 - theta2 - theta4) + z4*(theta1 - theta4)*(theta3 - theta4)', '(2*theta0 - theta2 + 2*theta3)*(2*theta1 - theta2 - theta4) - z2*(theta0 + theta1 - 2*theta2 + 3*theta3)*(theta0 + theta1 - 2*theta2 + 3*theta3 - 1)', '(theta1 - theta4)*(theta0 + theta1 - 2*theta2 + 3*theta3) - z1*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1)', 'theta4*(theta0 + theta1 - 2*theta2 + 3*theta3) - 2*z1*theta4*(2*theta1 - theta2 - theta4) - z1*z4*(theta2 - theta4)*(theta3 - theta4)', 'theta4*(2*theta0 - theta2 + 2*theta3) - 2*z2*theta4*(theta0 + theta1 - 2*theta2 + 3*theta3) + 3*z1*z2*theta4*(2*theta1 - theta2 - theta4) + z1*z2*z4*(theta3 - theta4)*(theta0 + 3*theta3 - theta4)', '(theta1 - theta4)*(2*theta1 - 3*theta2 + 4*theta3) - 2*z1*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + z1*z2*(2*theta1 - theta2 - theta4)*(theta0 + theta1 - 2*theta2 + 3*theta3)', 'theta0^2 - z0*(2*theta0 - theta2 + 2*theta3)*(2*theta0 - 2*theta1 + 3*theta2 + 2*theta3 + 1) + z0*z2*(theta0 + theta1 - 2*theta2 + 3*theta3)*(6*theta2 - 8*theta3 - theta4 + 4) - z0*z1*z2*(2*theta1 - theta2 - theta4)*(2*theta1 + 5*theta2 - 12*theta3 + 4) - z0*z1*z2*z4*(theta3 - theta4)*(4*theta3 - theta4)', '-(-theta0*theta2 + theta0*theta4 - 2*theta1^2 + 4*theta1*theta2 - 12*theta1*theta3 + 2*theta1*theta4 + 3*theta2*theta3 - 4*theta2*theta4 + 9*theta3*theta4) - 2*z0*(2*theta0*theta2 - 2*theta0*theta4 + 4*theta1^2 - 6*theta1*theta2 + 8*theta1*theta3 - 4*theta1*theta4 - theta2^2 + 2*theta2*theta3 + 7*theta2*theta4 - 10*theta3*theta4) - 2*z1*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) - 18*z3*(2*theta1 - theta2 - theta4)*(2*theta0 - theta2 + 2*theta3 - 4*theta4) + 8*z0*z1*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + z0*z2*(theta0 + theta1 - 2*theta2 + 3*theta3)*(3*theta2 - 4*theta3 - 2*theta4 + 2) - 9*z2*z3*(11*theta0*theta2 - 4*theta0*theta3 - 10*theta0*theta4 + 6*theta0 + 4*theta1^2 - 3*theta1*theta2 + 4*theta1*theta3 - 2*theta1*theta4 + 2*theta1 - 10*theta2^2 + 25*theta2*theta3 + 16*theta2*theta4 - 6*theta2 - 12*theta3^2 - 30*theta3*theta4 + 10*theta3 - 4*theta4^2) - 18*z3*z4*(theta1 - theta4)*(2*theta1 - 3*theta2 + 4*theta4) - 2*z0*z1*z2*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + 54*z1*z2*z3*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + 36*z1*z3*z4*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + 9*z2^2*z3*(4*theta2 + 9*theta4 + 6)*(theta0 + theta1 - 2*theta2 + 3*theta3) + 9*z2*z3*z4*(theta1 - theta4)*(2*theta1 - 3*theta2 + 4*theta4) - 9*z1*z2^2*z3*(2*theta1 - theta2 - theta4)*(theta1 + 4*theta2 + 19*theta4 + 8) - 9*z1*z2*z3*z4*(2*theta1 - theta2 - theta4)*(6*theta1 - 5*theta2 + 2*theta4 + 2) + 9*z1*z2^2*z3*z4*(3*theta0*theta2 - theta0*theta4 + 4*theta0 + theta1^2 - theta1*theta2 - theta1*theta4 + theta1 - 2*theta2^2 + 11*theta2*theta4 - 2*theta2 + 7*theta3*theta4 + 14*theta3 - 10*theta4^2 - 2*theta4 + 2)', '2*(theta0*theta2 - 9*theta0*theta4 - 3*theta2*theta3 + 9*theta3*theta4) - 4*z0*(theta2 - 9*theta4)*(2*theta0 - theta2 + 2*theta3) + 36*z3*(2*theta0*theta2 - 22*theta0*theta4 + 36*theta1*theta4 - theta2^2 + 2*theta2*theta3 - 11*theta2*theta4 - 14*theta3*theta4 - 16*theta4^2) + 2*z0*z2*(theta0 + theta1 - 2*theta2 + 3*theta3)*(3*theta2 - 4*theta3 - 26*theta4 + 2) - 18*z2*z3*(11*theta0*theta2 - 4*theta0*theta3 - 74*theta0*theta4 + 6*theta0 + 3*theta1*theta2 - 4*theta1*theta3 + 6*theta1*theta4 + 2*theta1 - 10*theta2^2 + 25*theta2*theta3 + 40*theta2*theta4 - 6*theta2 - 12*theta3^2 - 86*theta3*theta4 + 10*theta3 - 6*theta4^2) - 144*z3*z4*(theta1 - theta4)*(2*theta1 - 3*theta2 + 4*theta4) - 4*z0*z1*z2*(2*theta1 - theta2 - theta4)*(2*theta2 - 4*theta3 - 17*theta4 + 1) + 36*z1*z2*z3*(2*theta1 - theta2 - theta4)*(2*theta2 - 4*theta3 + 15*theta4 + 1) - 72*z1*z3*z4*(2*theta1 - theta2 - theta4)*(2*theta0 - 8*theta1 + 3*theta2 + 6*theta4 - 4) + 9*z2^2*z3*(8*theta2 + 95*theta4 + 12)*(theta0 + theta1 - 2*theta2 + 3*theta3) + 27*z2*z3*z4*(theta1 - theta4)*(2*theta1 - 3*theta2 + 4*theta4) + 16*z0*z1*z2*z4*(theta3 - theta4)*(4*theta3 - theta4) + 18*z1*z2^2*z3*(6*theta0*theta2 - 50*theta0*theta4 + 8*theta0 - 9*theta1*theta2 - 249*theta1*theta4 - 14*theta1 + 18*theta2*theta3 + 204*theta2*theta4 + 4*theta2 - 150*theta3*theta4 + 24*theta3 + 100*theta4^2 + 8*theta4 + 4) - 18*z1*z2*z3*z4*(24*theta0*theta2 - 34*theta0*theta4 + 24*theta1^2 - 32*theta1*theta2 - 4*theta1*theta4 + 10*theta1 - 6*theta2^2 + 67*theta2*theta4 - 9*theta2 + 32*theta3^2 - 62*theta3*theta4 + 8*theta3 - 33*theta4^2 - 3*theta4) + 9*z1*z2^2*z3*z4*(53*theta0*theta2 - 65*theta0*theta4 + 16*theta0 + 2*theta1^2 + 23*theta1*theta2 - 61*theta1*theta4 + 6*theta1 - 66*theta2^2 + 231*theta2*theta4 - 20*theta2 - 98*theta3*theta4 + 20*theta3 - 105*theta4^2 - 4*theta4 - 4) - 18*z1^2*z2^2*z3*z4*(2*theta1 - theta2 - theta4)*(15*theta2 - 47*theta4 - 3) - 54*z1^2*z2^3*z3*z4*(3*theta2 + theta4 + 4)*(theta0 + theta1 - 2*theta2 + 3*theta3) - 36*z1^2*z2^2*z3*z4^2*(theta3 - theta4)*(8*theta3 - theta4 + 2) - 36*z1^3*z2^3*z3*z4^3*(theta3 - theta4)*(theta3 - theta4 - 1)', '7*theta0*theta2 - 13*theta0*theta4 + 6*theta1^2 - 12*theta1*theta2 + 36*theta1*theta3 - 6*theta1*theta4 - 21*theta2*theta3 + 12*theta2*theta4 + 18*theta3^2 - 15*theta3*theta4 - 2*z0*(14*theta0*theta2 - 26*theta0*theta4 + 12*theta1^2 - 18*theta1*theta2 + 24*theta1*theta3 - 12*theta1*theta4 - 7*theta2^2 + 14*theta2*theta3 + 31*theta2*theta4 - 50*theta3*theta4) - 6*z1*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) - 18*z3*(4*theta0^2 + 6*theta0*theta2 + 8*theta0*theta3 + 14*theta0*theta4 + 2*theta0 - 24*theta1*theta4 - 4*theta2^2 + 6*theta2*theta3 + 5*theta2*theta4 - theta2 + 4*theta3^2 + 14*theta3*theta4 + 2*theta3 + 12*theta4^2) + 24*z0*z1*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + z0*z2*(theta0 + theta1 - 2*theta2 + 3*theta3)*(21*theta2 - 28*theta3 - 32*theta4 + 14) + 9*z2*z3*(7*theta0*theta2 - 20*theta0*theta3 + 106*theta0*theta4 + 6*theta0 - 6*theta1^2 + 24*theta1*theta2 - 32*theta1*theta3 + 12*theta1*theta4 + 10*theta1 - 26*theta2^2 + 77*theta2*theta3 - 95*theta2*theta4 - 18*theta2 - 60*theta3^2 + 178*theta3*theta4 + 26*theta3 + 12*theta4^2) - 54*z3*z4*(theta1 - theta4)*(2*theta1 - 3*theta2 + 4*theta4) - 2*z0*z1*z2*(2*theta1 - theta2 - theta4)*(6*theta1 + 5*theta2 - 16*theta3 - 19*theta4 + 7) + 18*z1*z2*z3*(2*theta1 - theta2 - theta4)*(6*theta1 - 13*theta2 + 20*theta3 - 14*theta4 - 2) + 108*z1*z3*z4*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + 9*z2^2*z3*(12*theta2 + 43*theta4 + 18)*(theta0 + theta1 - 2*theta2 + 3*theta3) + 27*z2*z3*z4*(theta1 - theta4)*(2*theta1 - 3*theta2 + 4*theta4) + 6*z0*z1*z2*z4*(theta3 - theta4)*(4*theta3 - theta4) - 9*z1*z2^2*z3*(3*theta0*theta2 + 53*theta0*theta4 + 4*theta0 + 4*theta1^2 + 32*theta1*theta2 + 236*theta1*theta4 + 58*theta1 - 26*theta2^2 + 9*theta2*theta3 - 211*theta2*theta4 - 44*theta2 + 159*theta3*theta4 + 12*theta3 - 93*theta4^2 - 24*theta4 - 4) - 9*z1*z2*z3*z4*(8*theta0*theta2 - 20*theta0*theta4 - 12*theta0 + 36*theta1^2 - 48*theta1*theta2 - 6*theta1*theta4 + 12*theta1 + 11*theta2^2 + 27*theta2*theta4 + 48*theta3^2 - 72*theta3*theta4 - 12*theta3 - 2*theta4^2 - 6*theta4) + 9*z1*z2^2*z3*z4*(25*theta0*theta2 - 35*theta0*theta4 + 4*theta0 + 3*theta1^2 + 2*theta1*theta2 - 33*theta1*theta4 - 7*theta1 - 22*theta2^2 + 116*theta2*theta4 + 10*theta2 - 59*theta3*theta4 + 2*theta3 - 50*theta4^2 - 6*theta4 + 2) - 18*z1^2*z2^2*z3*z4*(2*theta1 - theta2 - theta4)*(3*theta2 - 25*theta4 - 9) - 27*z1^2*z2^3*z3*z4*(3*theta2 + theta4 + 4)*(theta0 + theta1 - 2*theta2 + 3*theta3) - 18*z1^2*z2^2*z3*z4^2*(theta3 - theta4)*(9*theta3 - theta4 + 3) - 18*z1^3*z2^3*z3*z4^3*(theta3 - theta4)*(theta3 - theta4 - 1)'],
    # returned by the Graver rung of the first driver: they vanish on every row to |n| ~ 60
    # and are FALSE -- first nonzero coefficient of L w0 at |N| = 82, 83, 82, 82
    false_operators=['(theta1 - theta4)*(theta3 - theta4) - 3*z1*z2^2*z3*(3*theta0^2 + 9*theta0*theta3 + 3*theta0 + 9*theta3^2 + 9*theta3 + 2)', 'theta0*theta2 - 9*theta0*theta4 - 2*theta1*theta4 - 3*theta2*theta3 + theta2*theta4 + 9*theta3*theta4 + theta4^2 - 2*z0*(theta2 - 9*theta4)*(2*theta0 - theta2 + 2*theta3) + 4*z1*theta4*(2*theta1 - theta2 - theta4) + 18*z3*(theta2 - 13*theta4)*(2*theta0 - theta2 + 2*theta3) + z0*z2*(theta0 + theta1 - 2*theta2 + 3*theta3)*(3*theta2 - 4*theta3 - 26*theta4 + 2) - 9*z2*z3*(11*theta0*theta2 - 4*theta0*theta3 - 46*theta0*theta4 + 6*theta0 + 3*theta1*theta2 - 4*theta1*theta3 + 16*theta1*theta4 + 2*theta1 - 10*theta2^2 + 25*theta2*theta3 - theta2*theta4 - 6*theta2 - 12*theta3^2 - 14*theta3*theta4 + 10*theta3) - 2*z0*z1*z2*(2*theta1 - theta2 - theta4)*(2*theta2 - 4*theta3 - 17*theta4 + 1) + 18*z1*z2*z3*(20*theta0*theta4 + 4*theta1*theta2 - 8*theta1*theta3 + 58*theta1*theta4 + 2*theta1 - 2*theta2^2 + 4*theta2*theta3 - 49*theta2*theta4 - theta2 + 40*theta3*theta4 - 25*theta4^2 - theta4) + 36*z1*z3*z4*(theta2 - theta4)*(2*theta0 - theta2 + 2*theta3) + 18*z2^2*z3*(2*theta2 + 23*theta4 + 3)*(theta0 + theta1 - 2*theta2 + 3*theta3) + 8*z0*z1*z2*z4*(theta3 - theta4)*(4*theta3 - theta4) + 9*z1*z2^2*z3*(6*theta0*theta2 - 38*theta0*theta4 + 8*theta0 - 9*theta1*theta2 - 225*theta1*theta4 - 14*theta1 + 18*theta2*theta3 + 174*theta2*theta4 + 4*theta2 - 114*theta3*theta4 + 24*theta3 + 94*theta4^2 + 8*theta4 + 4) - 18*z1*z2*z3*z4*(15*theta0*theta2 - 20*theta0*theta4 + 3*theta1*theta2 - 6*theta1*theta4 + 2*theta1 - 12*theta2^2 + 40*theta2*theta4 - 3*theta2 + 16*theta3^2 - 31*theta3*theta4 + 4*theta3 - 17*theta4^2) - 324*z1^2*z2^2*z3*theta4*(2*theta1 - theta2 - theta4) + 36*z1^2*z2*z3*z4*(2*theta1 - theta2 - theta4)*(2*theta2 - 5*theta4 + 1) + 3*z1*z2^2*z3*z4*(72*theta0*theta2 - 87*theta0*theta4 + 18*theta0 + 39*theta1*theta2 - 90*theta1*theta4 + 6*theta1 - 96*theta2^2 + 321*theta2*theta4 - 24*theta2 - 9*theta3^2 - 129*theta3*theta4 + 12*theta3 - 144*theta4^2 - 6*theta4 - 8) + 6*z1^2*z2^2*z3*z4*(18*theta0*theta2 - 24*theta0*theta4 + 12*theta0 - 45*theta1*theta2 + 141*theta1*theta4 + 12*theta1 + 9*theta2^2 + 15*theta2*theta4 - 15*theta2 + 18*theta3^2 - 36*theta3*theta4 + 36*theta3 - 108*theta4^2 - 3*theta4 + 4) - 27*z1^2*z2^3*z3*z4*(3*theta2 + theta4 + 4)*(theta0 + theta1 - 2*theta2 + 3*theta3) - 18*z1^2*z2^2*z3*z4^2*(theta3 - theta4)*(8*theta3 - theta4 + 2) - 18*z1^3*z2^3*z3*z4^3*(theta3 - theta4)*(theta3 - theta4 - 1)', '-(-theta0*theta2 + theta0*theta4 - 2*theta1^2 + 4*theta1*theta2 - 10*theta1*theta3 + 2*theta1*theta4 + 3*theta2*theta3 - 5*theta2*theta4 + 7*theta3*theta4 + theta4^2) - 2*z0*(2*theta0*theta2 - 2*theta0*theta4 + 4*theta1^2 - 6*theta1*theta2 + 8*theta1*theta3 - 4*theta1*theta4 - theta2^2 + 2*theta2*theta3 + 7*theta2*theta4 - 10*theta3*theta4) - 2*z1*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + 18*z3*(theta2 - theta4)*(2*theta0 - theta2 + 2*theta3) + 8*z0*z1*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + z0*z2*(theta0 + theta1 - 2*theta2 + 3*theta3)*(3*theta2 - 4*theta3 - 2*theta4 + 2) - 9*z2*z3*(11*theta0*theta2 - 4*theta0*theta3 + 6*theta0 + 3*theta1*theta2 - 4*theta1*theta3 - 2*theta1*theta4 + 2*theta1 - 10*theta2^2 + 25*theta2*theta3 + 3*theta2*theta4 - 6*theta2 - 12*theta3^2 - 4*theta3*theta4 + 10*theta3) - 2*z0*z1*z2*(2*theta1 - theta2 - theta4)*(2*theta1 - theta2 - theta4 + 1) + 18*z1*z2*z3*(2*theta1 - theta2 - theta4)*(2*theta2 - 4*theta3 - theta4 + 1) + 18*z2^2*z3*(2*theta2 + 3*theta4 + 3)*(theta0 + theta1 - 2*theta2 + 3*theta3) + 3*z1*z2^2*z3*(18*theta0*theta2 - 18*theta0*theta3 - 6*theta0*theta4 + 12*theta0 - 27*theta1*theta2 - 63*theta1*theta4 - 42*theta1 + 54*theta2*theta3 + 54*theta2*theta4 + 12*theta2 - 36*theta3^2 - 18*theta3*theta4 + 36*theta3 + 30*theta4^2 + 24*theta4 + 4) + 3*z1*z2^2*z3*z4*(9*theta0*theta4 + 6*theta0 - 9*theta3^2 + 39*theta3*theta4 + 24*theta3 - 12*theta4^2 - 6*theta4 + 4)', '-(-3*theta0*theta2 + theta0*theta4 - 6*theta1*theta3 + 4*theta1*theta4 + 9*theta2*theta3 + theta2*theta4 - 18*theta3^2 + 3*theta3*theta4 - 5*theta4^2) - 2*z0*(3*theta2 - theta4)*(2*theta0 - theta2 + 2*theta3) - 4*z1*theta4*(2*theta1 - theta2 - theta4) - 18*z3*(2*theta0 - theta2 + 2*theta3)*(2*theta0 + 8*theta2 + 2*theta3 - 9*theta4 + 1) + 3*z0*z2*(3*theta2 - 4*theta3 + 2)*(theta0 + theta1 - 2*theta2 + 3*theta3) + 9*z2*z3*(51*theta0*theta2 - 36*theta0*theta3 + 30*theta0*theta4 + 30*theta0 - 6*theta1^2 + 36*theta1*theta2 - 48*theta1*theta3 + 34*theta1*theta4 + 18*theta1 - 66*theta2^2 + 177*theta2*theta3 - 66*theta2*theta4 - 42*theta2 - 108*theta3^2 + 98*theta3*theta4 + 66*theta3) - 2*z0*z1*z2*(2*theta1 - theta2 - theta4)*(6*theta2 - 12*theta3 + theta4 + 3) - 18*z1*z2*z3*(20*theta0*theta4 - 12*theta1^2 + 48*theta1*theta2 - 72*theta1*theta3 + 86*theta1*theta4 + 12*theta1 - 21*theta2^2 + 36*theta2*theta3 - 79*theta2*theta4 - 6*theta2 + 72*theta3*theta4 - 36*theta4^2 - 6*theta4) - 36*z1*z3*z4*(theta2 - theta4)*(2*theta0 - theta2 + 2*theta3) - 18*z2^2*z3*(2*theta2 + 15*theta4 + 3)*(theta0 + theta1 - 2*theta2 + 3*theta3) - 2*z0*z1*z2*z4*(theta3 - theta4)*(4*theta3 - theta4) - 9*z1*z2^2*z3*(27*theta0*theta2 - 18*theta0*theta3 + 9*theta0*theta4 + 24*theta0 + 4*theta1^2 - 4*theta1*theta2 - 106*theta1*theta4 + 2*theta1 - 26*theta2^2 + 81*theta2*theta3 + 44*theta2*theta4 - 28*theta2 - 36*theta3^2 + 27*theta3*theta4 + 72*theta3 + 58*theta4^2 + 8*theta4 + 4) + 18*z1*z2*z3*z4*(11*theta0*theta2 - 10*theta0*theta4 + 6*theta0 + 3*theta1*theta2 - 6*theta1*theta4 + 2*theta1 - 10*theta2^2 + 31*theta2*theta4 - 6*theta2 - 8*theta3^2 + 5*theta3*theta4 + 10*theta3 - 19*theta4^2) + 324*z1^2*z2^2*z3*theta4*(2*theta1 - theta2 - theta4) - 36*z1^2*z2*z3*z4*(2*theta1 - theta2 - theta4)*(2*theta2 - 5*theta4 + 1) - 3*z1*z2^2*z3*z4*(24*theta0*theta2 + 9*theta0*theta4 + 42*theta0 + 24*theta1*theta2 + 36*theta1 - 48*theta2^2 + 72*theta2*theta4 - 72*theta2 - 9*theta3^2 + 111*theta3*theta4 + 132*theta3 - 84*theta4^2 - 6*theta4 + 4) - 6*z1^2*z2^2*z3*z4*(18*theta0*theta2 - 24*theta0*theta4 + 12*theta0 - 27*theta1*theta2 - 9*theta1*theta4 - 42*theta1 + 81*theta2*theta4 + 12*theta2 + 18*theta3^2 - 36*theta3*theta4 + 36*theta3 - 33*theta4^2 + 24*theta4 + 4) - 18*z1^2*z2^2*z3*z4^2*(theta3 + 1)*(theta3 - theta4)'],
)


def operators(name, term_order=None):
    """The stored operators of an example as PFOperator objects, in the chart of its charge
    rows (for OCTIC: mum_charges)."""
    ex = EXAMPLES[name]
    h = len(ex["charges"])
    return [PFOperator.from_string(s, h, index_base=ex.get("operators_index_base", 0),
                                   term_order=term_order) for s in (ex["operators"] or [])]

# ---- added with the package: the quintic, (P^1)^4 and two complete intersections ---------------

EXAMPLES["QUINTIC"] = dict(
    name="P^4[5]: the quintic, h11 = 1 (its period is the mirror quintic's)",
    vertices=[(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (-1, -1, -1, -1)],
    points=[(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (-1, -1, -1, -1)],
    charges=[[-5, 1, 1, 1, 1, 1]],
    mori_rays=[(-5, 1, 1, 1, 1, 1)],
    operators_index_base=0,
    operators=["theta0^4 - 5*z0*(5*theta0 + 1)*(5*theta0 + 2)*(5*theta0 + 3)*(5*theta0 + 4)"],
)

_P1FOUR = [[-2] + [int(j // 2 == a) for j in range(8)] for a in range(4)]
EXAMPLES["P1FOUR"] = dict(
    name="(P^1)^4[2,2,2,2], h11 = 4: the published four-moduli model (HKTY)",
    vertices=[(1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 0),
              (0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1)],
    points=[(0, 0, 0, 0), (1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 0),
            (0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1)],
    charges=_P1FOUR,
    mori_rays=[tuple(r) for r in _P1FOUR],
)

# the period: sum_n ((n_1 + ... + n_5)! / (n_1! ... n_5!))^2 z^n (Candelas, de la Ossa, Kuusela,
# McGovern); columns: the two equations, then the two coordinates of each P^1
_HV = [[-1, -1] + [int(j // 2 == a) for j in range(10)] for a in range(5)]
_U = [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, -1, 1]]
EXAMPLES["HULEK_VERRILL"] = dict(
    name="Hulek-Verrill: two (1,1,1,1,1) hypersurfaces in (P^1)^5, h11 = 5 (complete intersection)",
    charges=_HV,
    mori_rays=[tuple(r) for r in _HV],
    negative=(0, 1),
    # the same lattice in a deliberately scrambled basis, from which solve() must find the chart
    scrambled_charges=[[sum(_U[r][a] * _HV[a][j] for a in range(5)) for j in range(12)]
                       for r in range(5)],
)

EXAMPLES["P5_33"] = dict(
    name="P^5[3,3]: two cubics in P^5, h11 = 1 (complete intersection)",
    charges=[[-3, -3, 1, 1, 1, 1, 1, 1]],
    mori_rays=[(-3, -3, 1, 1, 1, 1, 1, 1)],
    negative=(0, 1),
    operators_index_base=0,
    operators=["theta0^4 - 9*z0*(3*theta0 + 1)^2*(3*theta0 + 2)^2"],
)

EXAMPLES = {k: EXAMPLES[k] for k in ("QUINTIC", "OCTIC", "P1FOUR", "FIVE_RAY", "X30", "H5", "THIN5",
                                     "HULEK_VERRILL", "P5_33")}


# ---- products of toric surfaces and P^1-bundles -------------------------------------------
# Calabi-Yau hypersurfaces in products of toric surfaces / P^1-bundles whose ambient Mori cone is simplicial
# and unimodular (the free sum of reflexive polygons and segments is a Kreuzer-Skarke polytope with a
# unique fine regular star triangulation), used to test "z-degree <= 1 in the Mori coordinates" against
# the Markov/Graver ansatz. Results (orders <= 4 for the degree-1 ansatz):
#
#     h11  model                               Markov rays   degree 1 ?        Graver ansatz
#      2   P1 x P3                             yes           yes (orders 2,3)
#      2   P_P3(O+O(a)), a = 1,2,3             yes           yes (orders 2,3)
#      3   P2 x F1, P1 x P1 x P2               yes           yes (order 2)
#      3   P_P2(O+O(a)) x P1, a = 1,2          yes           yes (order 2)
#      3   P(1,1,2,2)^ x P1                    yes           yes (order 2)
#      3   P2 x F2                             yes           NO: (1,3,4,2,0)   (1,3,3,1,0) with z_f z_C
#      3   P_P2(O+O(3)) x P1                   yes           NO: (1,3,3,2,0)   (1,3,3,1,0) at order 3
#      4   (P1)^4, F1 x P1 x P1, F1 x F1       yes           yes (order 2)
#      4   F2 x P1 x P1, F1 x F2, F2 x F2      yes           NO: (1,4,5,2,0)   (1,4,4,1,0) at order 2
#      4   dP7 x P2                            NO            NO: (1,4,7,7,6)   (1,4,4,1,0) at order 2
#      5   dP7 x P1 x P1                       NO            NO: (1,5,10,9,8)  (1,5,5,1,0) at order 2
#
# Every F2 = P_P1(O+O(2)) factor and P_P2(O+O(3)) (P^1-bundles P_B(O + O(-K_B)) with a K-trivial
# section) breaks degree 1 although the rays are a Markov basis; dP7 breaks the Markov property.
# (P1)^4 is the published four-moduli model: EXAMPLES["P1FOUR"].

# 2d and 3d factors: rays in cyclic / fan order and the Mori rays as relation vectors
# (origin coefficient first, then one coefficient per ray)
P1 = dict(rays=[(1,), (-1,)], mori=[(-2, 1, 1)])
P2 = dict(rays=[(1, 0), (0, 1), (-1, -1)], mori=[(-3, 1, 1, 1)])
P3 = dict(rays=[(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1)], mori=[(-4, 1, 1, 1, 1)])
F1 = dict(rays=[(1, 0), (0, 1), (-1, 1), (0, -1)], mori=[(-2, 0, 1, 0, 1), (-1, 1, -1, 1, 0)])
F2 = dict(rays=[(1, 0), (0, 1), (-1, 2), (0, -1)], mori=[(-2, 0, 1, 0, 1), (0, 1, -2, 1, 0)])
dP7 = dict(rays=[(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1)],
           mori=[(-1, 1, -1, 1, 0, 0), (-1, 0, 1, -1, 1, 0), (-1, 0, 0, 1, -1, 1)])
# resolved P(1,1,2,2) = P_P1(O + O + O(2)): rays e1, e2, e3, (-1,-2,-2), u = (0,-1,-1)
P1122 = dict(rays=[(-1, -2, -2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, -1)],
             mori=[(0, 1, 1, 0, 0, -2), (-3, 0, 0, 1, 1, 1)])


def bundle_over_Pn(n, a):
    """P(O + O(a)) over P^n: rays e_1..e_n, (-1,..,-1, a), e_{n+1}, -e_{n+1}; Mori rays: the
    line in the negative section and the fibre."""
    rays = [tuple(int(i == j) for j in range(n + 1)) for i in range(n)]
    rays += [tuple([-1] * n + [a]), tuple([0] * n + [1]), tuple([0] * n + [-1])]
    return dict(rays=rays, mori=[(-(n + 1 - a),) + (1,) * (n + 1) + (-a, 0), (-2,) + (0,) * (n + 1) + (1, 1)])


def product(*factors):
    """(charge matrix with origin column first, 4d points) of the product toric variety."""
    dims = [len(f["rays"][0]) for f in factors]
    assert sum(dims) == 4, "the product must be four-dimensional"
    pts, off = [], 0
    for f, d in zip(factors, dims):
        for r in f["rays"]:
            pts.append(tuple([0] * off + list(r) + [0] * (4 - off - d)))
        off += d
    Q, start = [], 0
    for f in factors:
        for m in f["mori"]:
            row = [m[0]] + [0] * len(pts)
            for i, x in enumerate(m[1:]):
                row[1 + start + i] = x
            Q.append(tuple(row))
        start += len(f["rays"])
    for r in Q:
        assert sum(r) == 0 and all(sum(r[j + 1] * pts[j][i] for j in range(len(pts))) == 0 for i in range(4))
    return Q, pts


SIMPLICIAL = {
    "P1 x P3": (P1, P3),
    "P_P3(O+O(1))": (bundle_over_Pn(3, 1),), "P_P3(O+O(2))": (bundle_over_Pn(3, 2),), "P_P3(O+O(3))": (bundle_over_Pn(3, 3),),
    "P2 x F1": (P2, F1), "P2 x F2": (P2, F2), "P1 x P1 x P2": (P1, P1, P2), "P(1,1,2,2)^ x P1": (P1122, P1),
    "P_P2(O+O(1)) x P1": (bundle_over_Pn(2, 1), P1), "P_P2(O+O(2)) x P1": (bundle_over_Pn(2, 2), P1),
    "P_P2(O+O(3)) x P1": (bundle_over_Pn(2, 3), P1),
    "(P1)^4": (P1, P1, P1, P1), "F1 x P1 x P1": (F1, P1, P1), "F1 x F1": (F1, F1),
    "F2 x P1 x P1": (F2, P1, P1), "F1 x F2": (F1, F2), "F2 x F2": (F2, F2), "dP7 x P2": (dP7, P2),
    "dP7 x P1 x P1": (dP7, P1, P1),
}


def simplicial_test(name, max_order=4, verbose=False):
    """Search with 'z-degree <= 1 in the Mori coordinates' and, if that does not close,
    with the Graver monomials; report the Corollary-'cz' counts and the rank bound at each
    stage.  'Closes' is the ideal over C(z): the rank bound 2h+2 (before 1.0.0rc2 it also
    asked the Hilbert function of the initial forms to be (1,h,h,1,0), a C[z] question)."""
    Q, pts = product(*SIMPLICIAL[name])
    h = len(Q)
    print(f"\n=== {name}: h11 = {h}, points {pts}")
    print("    Mori rays (charge matrix):", Q)
    print("    rays form a Markov basis:", lattice_basis_is_markov(Q))

    def verdict(I, label, t0):
        cnt = I.cz_generator_counts()
        bound = I.holonomic_rank_bound()[0]
        print(f"    {label}: {len(I)} generators {sorted(g.order for g in I)}, "
              f"order-2 {cnt['order2'][0]}/{cnt['order2'][1]}, "
              f"order-3 {cnt['order3'][0]}/{cnt['order3'][1]}, "
              f"rank {bound}/{2 * h + 2}  [{time.perf_counter() - t0:.0f}s]")
        return bound == 2 * h + 2

    t0 = time.perf_counter()
    I = PFIdeal(GLSMPeriod(Q))
    done = False
    for k in range(2, max_order + 1):
        I.search(k, 1, verbose=verbose)
        done = verdict(I, f"degree <= 1, orders 2..{k}", t0)
        if done:
            break
    assert not I.certify_all(), "a degree-1 generator does not annihilate the period"
    if done:
        return I
    mons = graver_monomials(Q, 2)
    J = PFIdeal(GLSMPeriod(Q))
    t0 = time.perf_counter()
    for k in range(2, max_order + 1):
        J.search(k, mons, verbose=verbose)
        if verdict(J, f"Graver ({len(mons)} monomials), orders 2..{k}", t0):
            break
    assert not J.certify_all(), "a Graver generator does not annihilate the period"
    used = sorted({a for g in J for a, _ in g.support}, key=lambda e: (sum(e), e))
    print("    z-monomials used:", used)
    print("    beyond Mori degree 1:", sorted(a for a in used if sum(a) > 1))
    return J


# ---- the Kreuzer-Skarke lists in data/ ---------------------------------------------------------

def _value(v):
    if v in ("True", "False"):
        return v == "True"
    try:
        return int(v)
    except ValueError:
        return v


def read_polys(path):
    """Yield one dict per polytope of a polysN.txt file: the fields of its header line and
    "vertices", a list of integer 4-vectors.  The format (data/README.md): a line
    "# key=value ..." starts a polytope and is followed by one vertex per line.  A line that
    holds a whole point list, [(1, 0, 0, 0), ...] as in data/'s lists, or [[1, 0, 0, 0], ...],
    is read as a polytope too.  The header
    fields vertices= and points= (counts) become n_vertices and n_points."""
    meta, verts = None, []

    def record():
        d = {("n_" + k if k in ("vertices", "points") else k): _value(v) for k, v in meta.items()}
        d["vertices"] = verts
        return d

    with open(path) as f:
        for i, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if meta is not None:
                    yield record()
                meta, verts = dict(kv.split("=", 1) for kv in s[1:].split() if "=" in kv), []
            elif s.startswith("["):
                if meta is not None:
                    yield record()
                    meta = None
                yield {"index": i + 1, "vertices": [[int(x) for x in v] for v in ast.literal_eval(s)]}
            else:
                if meta is None:
                    meta, verts = {}, []
                verts.append([int(x) for x in s.split()])
    if meta is not None:
        yield record()


def ks_polytopes(h11, data_dir=None, favorable_only=True):
    """The polytopes of polys{h11}.txt (see read_polys), without those a header marks
    favorable=False unless favorable_only=False.  data/'s lists carry no such mark, so for them
    every polytope comes back, and solve() raises ValueError on one that is not favorable
    (CYTools' Polytope(v).is_favorable(lattice="N") tells in advance).  data_dir defaults to the
    first of ./data, ../data and the repository's data/ that holds the file."""
    name = f"polys{h11}.txt"
    dirs = ([Path(data_dir)] if data_dir is not None else
            [Path.cwd() / "data", Path.cwd().parent / "data",
             Path(__file__).resolve().parents[2] / "data"])
    for d in dirs:
        if (d / name).is_file():
            return [p for p in read_polys(d / name)
                    if not favorable_only or p.get("favorable", True) is not False]
    raise FileNotFoundError(f"{name} is not in {', '.join(map(str, dirs))} (see data/README.md)")


if __name__ == "__main__":
    for _name in (sys.argv[1:] or SIMPLICIAL):
        simplicial_test(_name)
