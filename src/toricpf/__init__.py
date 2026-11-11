"""toricpf -- Picard-Fuchs ideals of toric hypersurface Calabi-Yau threefolds about a point of
maximal unipotent monodromy, reconstructed from the fundamental period, with proofs.

    import toricpf
    I = toricpf.solve(points=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[-1,-1,-1,-1]])
    I.setup["cz"]["basis"]        # the proven generating set over C(z), also I.cz_minimal()

Modules (see README.md in this folder)
    toricpf.ideal         operators, ideals, the search, certificates, charts, GKZ, CYTools glue
    toricpf.driver        solve() and the older entry points (run_cytools, run_from_data, ...)
    toricpf.multimodular  the multimodular backend: solve(..., method="multimodular")
    toricpf.export        operators to Macaulay2 (Dmodules) and Mathematica (HolonomicFunctions)
    toricpf.analysis      after the proof (a provisional API): another basis (CYTools'), Yukawa
                          couplings, the discriminant locus, the genus-0 Gopakumar-Vafa
                          invariants, the Riemann symbol (h = 1)
    toricpf.examples      every stored model as data, and the polytope lists in data/
"""
from .ideal import (Ansatz, Certificate, CzBasis, GLSMPeriod, PFIdeal, PFOperator, TermOrder,
                    __version__, box_operator, certify_annihilation, from_cytools,
                    gkz_operators, mum_setup)
from .driver import run_cytools, run_from_data, run_from_operators, solve

__all__ = ["Ansatz", "Certificate", "CzBasis", "GLSMPeriod", "PFIdeal", "PFOperator", "TermOrder",
           "__version__", "box_operator", "certify_annihilation", "from_cytools", "gkz_operators",
           "mum_setup", "run_cytools", "run_from_data", "run_from_operators", "solve"]
