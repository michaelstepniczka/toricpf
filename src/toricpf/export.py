"""toricpf.export -- operators from toricpf to two independent D-module systems, so that the
holonomic rank of what was found can be recomputed by software that shares no code with ours.

    import toricpf.export as ex
    open("octic.m2", "w").write(ex.to_macaulay2(ops, h))      # M2 < octic.m2
    open("octic.wl", "w").write(ex.to_mathematica(ops, h))    # wolframscript -file octic.wl

* Macaulay2, package Dmodules: the Weyl algebra QQ[z, dz] with theta_i = z_i*dz_i, the left
  ideal of the operators, `holonomicRank` (a Groebner basis over the Weyl algebra).
* Mathematica, Koutschan's HolonomicFunctions: OreAlgebra[Euler[z_i]], OreGroebnerBasis,
  AnnihilatorDimension (the dimension of the solution space over C(z)).
Both should print 2h + 2 for a C(z)-basis that solve() reports PROVEN.  The Groebner bases
are much heavier than our symbol-rank certificate: start with h <= 3, then the Mori-rung
models; at h = 5 expect minutes to hours.  Operators are normal ordered, z-monomials to the
left of theta-monomials, exactly as both systems read a product written left to right.
"""
from fractions import Fraction


def _terms(op):
    """[(z-exponent a, theta-exponent b, Fraction c)] of a PFOperator, or of a stored record
    [[a, b, "c"], ...]."""
    if isinstance(op, list):
        return [(tuple(a), tuple(b), Fraction(c)) for a, b, c in op]
    return [(tuple(a), tuple(b), Fraction(str(c))) for a, P in op.by_z().items()
            for b, c in P.items()]


def _mono(name_z, name_t, a, b):
    f = [f"{name_z}{i}" + (f"^{e}" if e > 1 else "") for i, e in enumerate(a) if e]
    f += [name_t(i) + (f"^{e}" if e > 1 else "") for i, e in enumerate(b) if e]
    return "*".join(f)


def _poly(terms, name_z, name_t, rat):
    out = []
    for a, b, c in terms:
        m = _mono(name_z, name_t, a, b)
        cs = rat(c)
        out.append(f"({cs})" + (f"*{m}" if m else ""))
    return " + ".join(out) if out else "0"


def to_macaulay2(ops, h, label="ideal"):
    """A Macaulay2 script printing the holonomic rank of the left ideal of `ops`."""
    zs = ", ".join(f"z{i}" for i in range(h))
    dzs = ", ".join(f"dz{i}" for i in range(h))
    weyl = ", ".join(f"z{i} => dz{i}" for i in range(h))
    rat = lambda c: f"{c.numerator}/{c.denominator}" if c.denominator != 1 else f"{c.numerator}"
    lines = [f"-- {label}: holonomic rank of {len(ops)} operators, h = {h} (expect {2 * h + 2})",
             'needsPackage "Dmodules";',
             f"W = QQ[{zs}, {dzs}, WeylAlgebra => {{{weyl}}}];"]
    lines += [f"th{i} = z{i}*dz{i};" for i in range(h)]
    polys = [_poly(_terms(g), "z", lambda i: f"th{i}", rat) for g in ops]
    lines.append("I = ideal(\n    " + ",\n    ".join(polys) + ");")
    lines.append('print("holonomic rank: " | toString holonomicRank I);')
    lines.append("exit 0")
    return "\n".join(lines) + "\n"


def to_mathematica(ops, h, label="ideal"):
    """A Wolfram Language script (HolonomicFunctions) printing the holonomic rank."""
    rat = lambda c: f"{c.numerator}/{c.denominator}" if c.denominator != 1 else f"{c.numerator}"
    alg = ", ".join(f"Euler[z{i}]" for i in range(h))
    polys = [_poly(_terms(g), "z", lambda i: f"Euler[z{i}]", rat) for g in ops]
    return "\n".join([
        f"(* {label}: holonomic rank of {len(ops)} operators, h = {h} (expect {2 * h + 2}) *)",
        "<< RISC`HolonomicFunctions`",
        f"alg = OreAlgebra[{alg}];",
        "ops = ToOrePolynomial[{\n    " + ",\n    ".join(polys) + "}, alg];",
        "gb = OreGroebnerBasis[ops];",
        'Print["holonomic rank: ", AnnihilatorDimension[gb]];',
    ]) + "\n"

