"""
toricpf.driver -- the Picard-Fuchs ideal of a toric hypersurface from its polytope,
with no assumption that the Mori cone is simplicial or unimodular.

Entry points:

    solve(points=...)                 # THE ONE TO USE: a proven generating set over C(z)
    run_cytools(points, ...)          # CYTools, one fixed ansatz, full report
    run_from_data(Q, mori_rays, ...)  # no CYTools: a charge matrix and the Mori-cone rays
    run_from_operators(Q, ops, Q_mum) # operators from an older run: certify, rank, chart

solve() is Algorithm 'Solve' of the note: the ladder of z-monomial sets, driven order by
order by the dimensions of Theorem 'cz' through a CzBasis, stopping on either proof of
completeness, certifying only the basis, and computing nothing for C[z] unless asked
(initial_forms=True, diagnostics=True).  The older entry points below go through:
  1. a MUM chart: h nef lattice classes spanning a unimodular simplicial subcone of the
     Kahler cone (mum_setup; rays, parallelepiped points, or a stellar descent);
  2. the period in that chart (GLSMPeriod, the closed form);
  3. the GKZ box operators of the Mori rays as certified seeds (seed_gkz);
  4. the search, order by order, with the Markov/Graver monomials or a z-degree bound
     -- either directly in the MUM chart (chart='mum') or in a dense chart followed by
     change_chart + saturate (chart='dense', for thin MUM supports);
  5. report(): C(z)-dimensions and minimal set, the holonomic-rank certificate (== 2h+2
     proves the ideal is I_PF over C(z)), Hilbert function (1,h,h,1,0), certify_all,
     and the comparison with the intersection ring when kappa is available.
"""

import json
import time
import warnings
from math import comb

from .ideal import (PFIdeal, PFOperator, GLSMPeriod, GradedSet, mum_setup, from_cytools, ansatz_size,
                    discriminant_meets_origin, box_monomials, setup_monomials, four_ti_2_info,
                    cytools_data, cytools_kappa, c3_from_kappa, dense_chart, support_density,
                    star_condition, kappa_is_concise, require_favorable,
                    chart_change_matrix, charges_with_origin, GRAVER_SOURCES, _lattice_monomials,
                    __version__)

GRAVER_WHOLE_MODES = ("off", "rung", "cut")     # solve(graver_whole=...), r3.10k (b)
LATTICE_BASES = ("box", "whole", "auto")        # solve(lattice_base=...), r3.10k (b')
MUM_CHARTS = ("census", "min_degree", "cones")   # solve(mum_chart=...)
# solve(mum_chart=None) takes min_degree's chart from this h11 on, for a polytope or a CalabiYau
# (a benchmark of 420 h11 = 5 classes, 3 Nov: every one proven, in 0.64 of chart 0's time, 0.75
# with the cost ladder).  1 since 4 Nov: every h11.  The h11 = 1-5 ledgers computed before that
# are in census chart 0, which mum_chart="census" (--mum-chart census) reproduces.
MIN_DEGREE_FROM_H11 = 1


HANDOVER_API = 1    # state["api"] for solve(handover=) hooks (1.0.0rc1); raised when the contract changes


def default_mum_chart(h, *, from_polytope, basis=0):
    """The chart solve(mum_chart=None) takes: "min_degree" for a polytope or CalabiYau
    (from_polytope) with h11 = h >= MIN_DEGREE_FROM_H11 (1: every h11) and basis 0, else
    "census".  With charges= the caller's own chart is kept (known_ops, rungs and basis= are in
    its coordinates, and the chart hop's second solve relies on it).  mum_chart="census"
    reproduces the h11 = 1-5 ledgers computed before 4 Nov, in census chart 0."""
    if from_polytope and not basis and h >= MIN_DEGREE_FROM_H11:
        return "min_degree"
    return "census"


def run_cytools(points, *, max_order=3, zdeg="markov", cap=True, basis=0, chart="mum",
                dense_zdeg=3, verbose=True):
    """points: the vertices (or all lattice points) of the reflexive 4-polytope, read in
    the N lattice as CYTools does (the fan polytope)."""
    from cytools import Polytope

    p = Polytope(points)
    if not p.is_favorable(lattice="N"):
        raise ValueError("non-favorable polytope: the toric divisors do not span H^2(X), so "
                         "the GLSM period only sees a sub-family; favorability is the one "
                         "assumption that remains")
    t = p.triangulate()                      # fine, regular, star
    cy = t.cy() if hasattr(t, "cy") else t.get_cy()
    print(f"h11 = {cy.h11()}, h21 = {cy.h21()}")
    I = from_cytools(cy, cap=cap, basis=basis, max_order=max_order, zdeg=zdeg, chart=chart,
                     dense_zdeg=dense_zdeg, verbose=verbose)
    describe_setup(I.setup)
    I.report(kappa=I.setup.get("kappa"))
    return I


def describe_setup(setup):
    n = setup.get("n_bases")
    ch = setup.get("chart_choice")
    print(f"{n} MUM chart(s) found; using" if n is not None and not ch else
          (f"MUM chart {ch['index']} of the first {ch['considered']} of the census, the one of "
           f"smallest degree: its support rays have total degree {ch['ray_degree']} against "
           f"{ch['ray_degree_chart0']} in chart 0:") if ch else
          "MUM chart (the first unimodular cone of the Kahler cone found; "
          "mum_setup(count=True) counts them all):")
    for row in setup["charges"]:
        print("    ", list(row))
    print("Mori rays in this chart:", setup["mori_coords"])
    m, g = setup.get("markov_monomials"), setup.get("graver_monomials")
    if m is not None or g is not None:      # lazy setups compute these only when reached
        print("Markov/Graver monomials:", "-" if m is None else len(m), "/",
              "-" if g is None else len(g))


def run_from_data(Q, mori_rays, *, max_order=3, zdeg="markov", basis=0, verbose=True, kappa=None):
    """Q: any lattice basis of relations (origin column first, rows summing to 0);
    mori_rays: Mori-cone generators as relation vectors (extremal or not)."""
    setup = mum_setup(Q, mori_rays, basis=basis)
    describe_setup(setup)
    print("principal discriminant meets z = 0 in this chart:", discriminant_meets_origin(setup["charges"])[0])
    I = PFIdeal.from_charges(setup["charges"], mori_rays=mori_rays)
    I.setup = setup
    seeds = I.seed_gkz(relations=mori_rays)
    print(f"seeded {len(seeds)} GKZ box operators (orders {[g.order for g in seeds]}); "
          f"Hilbert function of the GKZ ideal: {I.hilbert_function()}")
    zset = {"mori": setup["mori_monomials"], "graver": setup["graver_monomials"],
            "markov": setup["markov_monomials"]}.get(zdeg, zdeg)
    t0 = time.perf_counter()
    for k in range(2, max_order + 1):
        I.search(k, zset, verbose=verbose)
        print(f"      after order {k}: Hilbert {I.hilbert_function()}   [{time.perf_counter() - t0:.0f}s]")
    I.report(kappa=kappa)
    return I


def run_from_operators(Q, ops, Q_mum=None, *, mori_rays=None, kappa=None, index_base=0):
    """Operators from another run (strings or PFOperators) in the chart Q: certify them,
    prove the holonomic rank, extract the C(z)-minimal set; and, with Q_mum (or
    mori_rays, from which a MUM chart is built), move to the MUM chart, saturate and
    check the Hilbert function.  Returns (I, J) with J the MUM-chart ideal (or None)."""
    h = len(Q)
    I = PFIdeal.from_charges(Q)
    for op in ops:
        if isinstance(op, str):
            op = PFOperator.from_string(op, h, index_base=index_base)
        I.add(op)
    if kappa is not None:
        I.setup["kappa"] = kappa
    print("in the given chart:")
    I.report(kappa=kappa)
    J = None
    if Q_mum is None and mori_rays is not None:
        Q_mum = mum_setup(Q, mori_rays)["charges"]
    if Q_mum is not None:
        J = I.change_chart(Q_mum)
        print("\nin the MUM chart", [list(r) for r in Q_mum])
        print("Hilbert function before saturation:", J.hilbert_function())
        added = J.saturate(verbose=True)
        print(f"saturation added {len(added)} operator(s)")
        J.report(kappa=J.setup.get("kappa"))
    return I, J


# The backend solve() uses unless told otherwise: toricpf.multimodular with series-free rows,
# in one process (so that solves can run side by side).  Keywords of solve() override these,
# e.g. workers="auto", threads="auto" for one large solve; method="modular" is the original
# path.
SOLVE_DEFAULTS = {"rows": "identity"}


def _rank_check_due(h, B, proven_rung) -> bool:
    """Whether the ladder evaluates the rank bound after a rung: once order 2 is filled (the
    bound can close while S_3 is short, Theorem 'rank'), or -- r3.10g -- once order 3 is
    filled while order 2 is short.  S_3 = dim I_<=3 means the certified basis spans I_<=3
    over C(z); the ideal is generated in orders <= 3 (Corollary 'cz'), so the basis generates
    it and the bound is 2h + 2 at K = 3.  Before r3.10g such a class searched on for the
    missing order-2 operator, and a timeout lost the proof.  Only until a proof is in hand."""
    return h >= 2 and proven_rung is None and (B.filled(2) or B.filled(3))


def _multimodular_enabled() -> bool:
    """True after toricpf.multimodular.enable(...), whose settings then decide."""
    import sys
    mm = sys.modules.get("toricpf.multimodular")
    return mm is not None and mm._DEFAULTS.get("method") == "multimodular"


def _uses_series_rows(method, backend_options) -> bool:
    """Do the null spaces read series rows (depth = max|a| + unisolvence depth), where a
    thin support costs, or identity rows (depth-free)?"""
    if method == "multimodular":
        return backend_options.get("rows", "identity") == "series"
    if method is None:                      # multimodular.enable() decides
        import sys
        mm = sys.modules.get("toricpf.multimodular")
        return mm is None or mm._DEFAULTS.get("rows", "series") == "series"
    return True                             # 'modular', 'exact'


def choose_chart(Q_mum, *, negative=(0,), chart="auto", series_rows=False, thin_ratio=4):
    """(charge matrix to compute in, dense-chart data or None, reason).  chart='mum' keeps
    the MUM chart; 'dense' takes dense_chart(Q_mum) when it is a different chart; 'auto'
    takes it only when the null spaces use series rows AND the MUM support is thin: fewer
    than 1/thin_ratio of the dense chart's support points up to |n| <= 2h + 2.  With
    identity rows (the default of solve) the depth of the support costs nothing, and the
    dense chart does not in general lower the z-degrees of the generators, so 'auto' then
    stays in the MUM chart -- without computing the dense chart (r3.11.5).  Until r3.11.5 it
    was computed for the reason's text alone ("thin support, ... identity rows do not mind"),
    and its Fourier-Motzkin elimination over Q was most of a solve's setup at h11 = 7: about
    83% on 155bc7af8f68 (cProfile, sandbox, 4 Nov)."""
    h = len(Q_mum)
    if chart == "mum":
        return Q_mum, None, "MUM chart"
    if chart == "auto" and not series_rows:
        return Q_mum, None, "MUM chart (identity rows: the dense chart is not needed)"
    d = dense_chart(Q_mum, negative)
    if d is None or [list(r) for r in d[0]] == [list(r) for r in Q_mum]:
        return Q_mum, None, "MUM chart (it is the densest chart)"
    Qd, R = d
    dens_m, dens_d = support_density(Q_mum, 2 * h + 2, negative), support_density(Qd, 2 * h + 2, negative)
    if chart == "dense":
        return Qd, d, f"dense chart (support points to |n| <= {2 * h + 2}: {dens_d} against {dens_m} in the MUM chart)"
    if chart != "auto":
        raise ValueError("chart must be 'auto', 'mum' or 'dense'")
    if series_rows and dens_m * thin_ratio < dens_d:
        return Qd, d, (f"dense chart: series rows and a thin MUM support ({dens_m} support points to "
                       f"|n| <= {2 * h + 2} against {dens_d})")
    return Q_mum, None, ("MUM chart" + (f" (thin support, {dens_m} points to |n| <= {2 * h + 2} against "
                                        f"{dens_d} in the dense chart; identity rows do not mind)"
                                        if dens_m * thin_ratio < dens_d else ""))


def _minkowski(A, B, dmax):
    """{a + b : a in A, b in B, |a + b| <= dmax}."""
    return frozenset(tuple(x + y for x, y in zip(a, b)) for a in A for b in B
                     if sum(a) + sum(b) <= dmax)


def lattice_base_set(setup):
    """The base set of the graver powers, r3.10k (b'), by setup["lattice_base"]: "box" (the
    default) the Graver levels' set, whatever graver_source makes it; "whole" 4ti2's whole
    Graver basis; "auto" the whole basis only if the rung '+ Graver (whole)' added a
    C(z)-direction (the search sets setup["whole_found"]; the powers are built after that rung
    is searched, the ladders being generators).  Without 4ti2 the box's set.  Which one was
    used is kept in setup["lattice_base_used"], for the record."""
    mode = setup.get("lattice_base", "box")
    L = None
    if mode == "whole" or (mode == "auto" and setup.get("whole_found")):
        L = setup_monomials(setup, "graver_whole")
    setup["lattice_base_used"] = "box" if L is None else "whole"
    return setup_monomials(setup, "graver") if L is None else L


def graver_whole_rung(setup, cum, mode: str = "rung", need=None, max_unknowns=None):
    """r3.10k (b): the rung '+ Graver (whole)' -- 4ti2's whole Graver basis, everything of it
    not searched yet -- for after the box's Graver levels and before the lattice powers, as
    (name, cumulative set), or None.  need(zs) -> (order, unknowns) is what the search on zs
    would cost at the next order it searches; past max_unknowns the rung is skipped (mode
    "rung") or cut to the largest radius r for which the elements with max |m_a| <= r fit
    (mode "cut", named '+ Graver (whole, |m| <= r)').  It never caps the ladder: a skipped or
    cut rung leaves the lattice powers to go on as without it.

    setup["graver_whole_info"] says what happened: {"mode", "monomials": the whole set's,
    "new": those not searched before, "outcome": "searched" / "cut to radius r" /
    "skipped: N unknowns at order k" / "nothing new" / "no 4ti2"}."""
    info = {"mode": mode}
    setup["graver_whole_info"] = info
    whole = setup_monomials(setup, "graver_whole")
    if whole is None:
        info["outcome"] = "no 4ti2"
        return None
    cum = frozenset(cum)
    new = whole - cum
    info.update(monomials=len(whole), new=len(new))
    if not new:
        info["outcome"] = "nothing new"
        return None
    zs = cum | new

    def cost(s):
        return need(s) if need is not None else (None, 0)

    k, u = cost(zs)
    if max_unknowns is None or u <= max_unknowns:
        info["outcome"] = "searched"
        return "+ Graver (whole)", zs
    if mode == "cut":
        E, Q, best = setup["graver_elements"], setup["charges"], None
        for r in sorted({max(abs(x) for x in m) for m in E}):
            part = cum | _lattice_monomials(Q, [m for m in E if max(abs(x) for x in m) <= r])
            if cost(part)[1] > max_unknowns:
                break
            if part != cum:
                best = (r, part)
        if best is not None:
            info["outcome"] = f"cut to radius {best[0]}"
            info["searched"] = len(best[1] - cum)
            return f"+ Graver (whole, |m| <= {best[0]})", best[1]
    info["outcome"] = f"skipped: {u} unknowns at order {k}"
    return None


def lattice_power_set(setup, base: str, k: int, dmax=None):
    """The k-fold Minkowski power of the base monomial set ("mori", "markov" or "graver",
    0 included, so the power contains the base), truncated at total degree dmax (default:
    k times the maximal degree of the base); None when the base set is empty.  The Markov
    and Graver sets are computed on first use (setup_monomials); the graver base follows
    setup["lattice_base"] (lattice_base_set, r3.10k)."""
    L = (setup["mori_monomials"] if base == "mori" else
         lattice_base_set(setup) if base == "graver" else setup_monomials(setup, base))
    L = frozenset(L)
    if not L:
        return None
    h = len(next(iter(L)))
    L = L | {(0,) * h}
    top = dmax if dmax is not None else k * max(sum(a) for a in L)
    P = L
    for _ in range(k - 1):
        P = _minkowski(P, L, top)
    return P


def lattice_power_rungs(setup, cum=(), powers=(("markov", 2), ("graver", 2), ("graver", 3)), *, step: int = 1,
                        dmax=None, size_cap: int = 1000, on_cap=None):
    """The rungs 'degree k in the base set', for (base, k) in `powers`, base one of "mori",
    "markov", "graver": the k-fold Minkowski power of the base's monomial set (which contains
    0, so the powers are nested and contain the base), truncated at total degree d, with d
    rising from the smallest degree that adds a monomial to the cumulative set `cum`, in
    steps of `step`, up to dmax (default: k times the maximal degree of the base set).  The
    escalation of one power stops when the cumulative set would exceed size_cap monomials
    (on_cap(message) is called, if given) and the next power is tried.  Each power runs
    through all its degrees before the next power, so the cheaper base gets its chance to
    close the ideal on its own (r3.11.80 removed the "breadth" order, degree by degree across
    the powers: with nested bases it was in effect the largest power alone).  Yields (name,
    frozenset) pairs, cumulative, in the coordinates of setup["charges"].

    Degree 1 in a Markov basis is the GKZ part exactly (Proposition 'markov box
    operators'); degree k in the Graver monomials is the support of products of k box
    operators of Graver elements, where the supplement has been found so far (degree 2 for
    the h11 = 4 model of the development note, degree 1 for every other stored model).
    That the supplement always lies in some power is a conjecture (note, Conjecture
    'graver'); the boxes after these rungs are what makes the ladder complete."""
    cum = frozenset(cum)
    sets = []                                   # (base, k, the truncated power P)
    for base, k in powers:
        P = lattice_power_set(setup, base, k, dmax)
        if P is not None:
            sets.append((base, k, P))
    if not sets:
        return
    fresh = sorted({sum(a) for _, _, P in sets for a in P if a not in cum})
    if not fresh:
        return
    degrees = list(range(fresh[0], fresh[-1] + 1, step))
    if degrees[-1] != fresh[-1]:
        degrees.append(fresh[-1])
    capped = set()
    for base, k, P, d in [(b, k, P, d) for (b, k, P) in sets for d in degrees]:
        if (base, k) in capped:
            continue
        nxt = cum | frozenset(a for a in P if sum(a) <= d)
        if nxt == cum:
            continue
        if len(nxt) > size_cap:
            capped.add((base, k))
            if on_cap:
                on_cap(f"  {base}^{k} deg<={d} would be {len(nxt)} monomials > lattice_max "
                       f"= {size_cap}: not tried (raise lattice_max, or box_max)")
            continue
        cum = nxt
        yield f"+ {base}^{k} deg<={d}", cum


class _RungFamily:
    """One column of the cost-ordered ladder: a lazily stepped sequence of nested monomial
    sets (name, frozenset), e.g. the boxes |a| <= 1, 2, ..., or graver^2 degree by degree,
    with its own merge threshold `growth`."""

    def __init__(self, kind: str, steps, growth: float, lattice: bool = False):
        self.kind, self.lattice, self.growth = kind, lattice, growth
        self._steps, self._buf, self._done = iter(steps), [], False

    def peek(self, i: int):
        """The i-th step not yet taken, or None past the end."""
        while len(self._buf) <= i and not self._done:
            try:
                self._buf.append(next(self._steps))
            except StopIteration:
                self._done = True
        return self._buf[i] if i < len(self._buf) else None

    def take(self, i: int):
        """Discard the steps up to and including the i-th (they were searched or absorbed)."""
        del self._buf[:i + 1]

    def cut(self, i: int):
        """Discard every step from the i-th on (they would exceed a cap)."""
        del self._buf[i:]
        self._done = True


def _levels(setup, mons, key: str):
    """The monomials of a set in nested levels of a grading: total degree |a| ("degree"), or
    the anticanonical degree -l_0.a of the curve class ("anticanonical", the key of the
    fixed ladder's Graver batches).  Yields (level label, cumulative set)."""
    Q0 = setup["charges"]
    h = len(Q0)
    if key == "degree":
        def grade(a):
            return sum(a)
        label = "deg"
    else:
        def grade(a):
            return -sum(Q0[i][0] * a[i] for i in range(h))
        label = "ac"
    cum = set()
    for g in sorted({grade(a) for a in mons}):
        cum |= {a for a in mons if grade(a) == g}
        yield f"{label}<={g}", frozenset(cum)


def cost_ordered_rungs(setup, *, lattice_powers=(("markov", 2), ("graver", 2), ("graver", 3)),
                       lattice_dmax=None, lattice_max: int = 1000, box_max: int = 0,
                       growth: float = 0.25, lattice_growth: float = 0.5,
                       graver_order: str = "degree", on_cap=None, whole_rung=None):
    """The ladder with the toric part first and a priority queue for the rest.

    First, unconditionally: Mori degree <= 1; + Markov; the Graver monomials in levels of
    total degree (graver_order="degree") or of anticanonical degree -l_0.a
    ("anticanonical"), a level merged into the next when it would grow the cumulative set
    by less than the factor 1 + growth, the last level named "+ Graver".  89% of the h11 = 4
    classes close in this part, and its monomials are the conjecture's, so none of them is
    deferred behind a box or a power.  whole_rung (r3.10k (b)): a callable cum -> (name,
    cumulative set) or None, asked once after the levels -- solve's graver_whole_rung, 4ti2's
    whole Graver basis as one more rung of the toric part.

    Then the queue over the families that remain -- each lattice power (markov^2, graver^2,
    graver^3, ... degree by degree, merged below 1 + lattice_growth: their degree steps are
    many and small, and each one that fills nothing is a full null space) and the boxes
    |a| <= 1..box_max (merged below 1 + growth) -- always taking next the family step
    whose union with the monomials searched so far is the smallest: every candidate is
    searched at the same order, so size is cost, and no timing model is needed.  A step
    that adds no monomial is dropped; a lattice family whose next admissible step would
    exceed lattice_max ends there (on_cap(message), if given).  In every family (the Graver
    levels included) the last step is taken directly when all that is left beyond the
    threshold step is itself below the threshold, so that no near-duplicate rung follows.
    The merge rule bounds the number of null spaces: with growth rho the rungs below the
    closing one cost at most about 1/(1 - (1+rho)^-3) times the closing rung in all.

    Yields (name, frozenset) pairs, cumulative, in the chart's coordinates; the names are
    the fixed ladder's ("+ Graver deg<=d" / "+ Graver ac<=d" for the levels), so that
    closing_rung names the family that closed a class.  lattice_step does not apply
    here; the Markov and Graver sets are computed when their rung is built."""
    if growth < 0 or lattice_growth < 0:
        raise ValueError("ladder_growth and lattice_growth must be >= 0")
    if graver_order not in ("degree", "anticanonical"):
        raise ValueError("graver_order must be 'degree' or 'anticanonical'")
    mori = frozenset(setup["mori_monomials"])
    h = len(next(iter(mori)))

    cum = mori
    yield "Mori degree <= 1", cum
    cum = cum | frozenset(setup_monomials(setup, "markov"))
    yield "+ Markov", cum
    # the Graver monomials in levels, merged by growth; the last one is the whole set
    extra = frozenset(setup_monomials(setup, "graver")) - cum
    levels = [(lab, cum | F) for lab, F in _levels(setup, extra, graver_order)]
    levels = [(lab, F) for lab, F in levels if F != cum]
    full = levels[-1][1] if levels else cum
    for idx, (lab, F) in enumerate(levels):
        last = idx == len(levels) - 1
        # a level below the growth threshold is merged into the next; when the whole rest
        # of the set is below it, the set is taken at once (no near-duplicate last rung)
        if not last and (len(F) < (1 + growth) * len(cum) or len(full) < (1 + growth) * len(F)):
            continue
        cum = F
        yield ("+ Graver" if last else f"+ Graver {lab}"), cum
    if whole_rung is not None:
        r = whole_rung(cum)
        if r is not None:
            cum = frozenset(r[1])
            yield r[0], cum

    def lattice_steps(base, k):
        P = lattice_power_set(setup, base, k, lattice_dmax)
        if P is None:
            return
        F = frozenset()
        for d in sorted({sum(a) for a in P}):
            F2 = frozenset(a for a in P if sum(a) <= d)
            if F2 != F:
                F = F2
                yield f"+ {base}^{k} deg<={d}", F

    def box_steps():
        for D in range(1, box_max + 1):
            yield f"+ box |a| <= {D}", box_monomials(h, D)

    families = [_RungFamily(f"{b}^{k}", lattice_steps(b, k), lattice_growth, lattice=True)
                for b, k in lattice_powers]
    if box_max > 0:
        families.append(_RungFamily("box", box_steps(), growth))

    def head(fam):
        """(index, name, union) of the family's next eligible step, or None."""
        while True:                               # steps adding nothing: dropped for good
            step = fam.peek(0)
            if step is None:
                return None
            if cum | step[1] != cum:
                break
            fam.take(0)
        i, last_ok = 0, None
        while True:
            step = fam.peek(i)
            if step is None:                      # ran off the end: the last step is eligible
                return last_ok
            name, F = step
            nxt = cum | F
            if fam.lattice and len(nxt) > lattice_max:
                if on_cap:
                    on_cap(f"  {name.lstrip('+ ')} would be {len(nxt)} monomials > lattice_max "
                           f"= {lattice_max}: not tried (raise lattice_max, or box_max)")
                fam.cut(i)
                return last_ok
            if len(nxt) > len(cum):
                last_ok = (i, name, nxt)
                if len(nxt) >= (1 + fam.growth) * len(cum):
                    break
            i += 1
        # the candidate reaches the threshold; when all the family has left beyond it is
        # below the threshold again, its last admissible step is taken instead, so that no
        # near-duplicate rung (a full null space for a few monomials) follows it
        end, j = None, i + 1
        while True:
            step = fam.peek(j)
            if step is None:
                break
            nxt2 = cum | step[1]
            if fam.lattice and len(nxt2) > lattice_max:
                break                             # cut, with its message, when reached
            if len(nxt2) > len(last_ok[2]):
                end = (j, step[0], nxt2)
            j += 1
        if end is not None and len(end[2]) < (1 + fam.growth) * len(last_ok[2]):
            return end
        return last_ok

    while families:
        best, best_key = None, None
        for j, fam in enumerate(list(families)):
            hd = head(fam)
            if hd is None:
                families.remove(fam)
                continue
            key = (len(hd[2]), j)
            if best is None or key < best_key:
                best, best_key = (fam, hd), key
        if best is None:
            return
        fam, (i, name, nxt) = best
        fam.take(i)
        cum = nxt
        yield name, cum


def macaulay_level(macaulay) -> int:
    """0 (off), 1 (diagnostic), 2 (+ polynomial multipliers), 3 (+ rational multipliers)."""
    return {None: 0, False: 0, "off": 0, "diagnostic": 1, "polynomial": 2, "rational": 3,
            True: 3}.get(macaulay, 3)


# r3.11.76: the two consistency checks every solve gets for free, which no longer only warn
# (the "tripwires").  Certified annihilators of varpi_0 span at most the target of
# Theorem 'cz' in each order, and any set of them generates an ideal inside Ann(varpi_0), whose
# holonomic rank is 2h+2 (Lemma 'irreducible') -- so a proven upper bound below 2h+2 cannot
# occur.  Either failing means an operator that does not annihilate the period got in (a
# certificate fault, or a known operator not yet certified), or the hypotheses of Theorem 'cz'
# or of Lemma 'irreducible' fail for the input.  Nothing may be claimed then, so the solve
# stops with the reason (a rank bound ABOVE 2h+2 is a weak bound or a point where the symbol
# ranks drop, and stays allowed).  The searches' own check (search_into_basis) did the first
# for the operators they found; these cover the known operators, the rank bounds, the final
# basis and the Macaulay step too.
def _rank_tripwire(bound, h: int, where: str):
    """bound, or a RuntimeError if it is below 2h+2."""
    if bound is not None and bound < 2 * h + 2:
        raise RuntimeError(
            f"holonomic rank bound {bound} < 2h+2 = {2 * h + 2} on {where}: an operator that "
            f"does not annihilate the period is among them, or the monodromy is reducible "
            f"(Lemma 'irreducible'); no proof is claimed")
    return bound


def _dims_tripwire(B, orders, where: str) -> None:
    """A RuntimeError if the C(z)-basis B exceeds the target of Theorem 'cz' in an order."""
    over = {k: (B.dim(k), B.target(k)) for k in orders if B.dim(k) > B.target(k)}
    if over:
        what = ", ".join(f"{a} C(z)-independent annihilators of order <= {k} where Theorem 'cz' "
                         f"allows {b}" for k, (a, b) in sorted(over.items()))
        raise RuntimeError(
            f"{what} ({where}): an operator that does not annihilate the period is among them, "
            f"or the theorem's hypotheses fail for this input (is the polytope favorable, and "
            f"is z = 0 a MUM point?); no proof is claimed")


def macaulay_step(I, B, high_seeds, *, level: int, kmax: int, K_max: int = 6, macaulay_K=None,
                  macaulay_zdeg: int = 1, macaulay_max: int = 20000, macaulay_degree: int = 40,
                  certified=None, verbose: bool = False):
    """The Macaulay step of solve(): B is a CzBasis proven (by the rank route, together with
    `high_seeds`) to generate I_PF, with some order k <= kmax short of its target.  The
    missing generators of I_PF ∩ F_k lie in S_K ∩ F_k for some K (as combinations of
    theta-multiples whose high-order parts cancel).

      level 1  filtered_dimensions for K = kmax, kmax+1, ... until every short order is
               located (at most max(macaulay_K, K_max)): where they are;
      level 2  + low_order_members at that K (polynomial multipliers, exact);
      level 3  + low_order_members_cz at that K (rational multipliers, interpolated from
               the echelon-canonical basis; each result certified before it may enter the
               basis).  This recovers generators whose canonical representatives have
               small degree ((P1)^4 with one withheld: degree <= 3) and fails, with the
               degrees printed, when they do not (the h11 = 4 model: denominator degree 22
               against minimal degrees 7, 8, 8 -- the echelon normalization is not the
               minimal one; see the note).

    Whatever is found is offered to B; if anything was added, the basis is re-offered
    simplest first (order-3 operators kept while order 2 was short can be redundant now)
    with the rank bound re-checked, and c_3 is computed when order 2 is filled.  Returns
    (B, rank bound or None, c_3 or None, log).  `certified` (a set of ids) is updated with
    the operators added, which are all proven annihilators."""
    from toricpf.ideal import CzBasis
    import time as _time
    t0 = _time.perf_counter()
    h = I.h
    orders = list(range(2, kmax + 1))
    two_h2 = 2 * h + 2
    certified = set() if certified is None else certified
    short = [k for k in orders if not B.filled(k)]
    gens_m = B.ops + list(high_seeds)
    Km = macaulay_K or (max(g.order for g in gens_m) + 2)
    # K starts at kmax, not kmax + 1: S_kmax ∩ F_k can already exceed S_k (on the h11 = 4
    # model dim(S_3 ∩ F_2) = 6 > 3), and the smaller K is the cheaper one to solve at.  K is
    # raised only while some short order is still unlocated: on FIVE_RAY the table out to
    # K = 7 (order-5 seeds) was 6.3 of 7.2 s of the solve, for a generator found at K = 4.
    fd, reach = {}, {k: None for k in short}
    for K in range(kmax, max(Km, K_max) + 1):
        fd[K] = I.filtered_dimensions(gens_m, K)
        for k in short:
            if reach[k] is None and fd[K][k] > B.dim(k):
                reach[k] = K
        if all(reach[k] is not None for k in short):
            break
    added, tried = [], []
    if level >= 2:
        # polynomial multipliers z^c theta^d, at the K where the missing generators first
        # appear (a larger K only adds unknowns: the exact kernel at K = 6 on the h11 = 4
        # model took most of 135 s and found nothing)
        for k in list(short):
            K = reach.get(k)
            if K is None or B.filled(k):
                continue
            for zd in range(0, macaulay_zdeg + 1):
                if B.filled(k):
                    break
                try:
                    new = I.low_order_members(gens_m, k, K, zd, max_unknowns=macaulay_max)
                except ValueError as e:
                    tried.append((K, zd, k, str(e)))
                    continue
                tried.append((K, zd, k, len(new)))
                for g in new:                     # exact combinations: no certificate needed
                    if B.offer(g):
                        kept = I.add(g)
                        certified.update((id(g), id(kept)))
                        added.append(kept)
            short = [k2 for k2 in orders if not B.filled(k2)]
    if level >= 3:
        # rational multipliers: the kernel over C(z), by evaluation and interpolation, at
        # the first K where the filtered dimension says the missing generators are present.
        # `known` = the order-<= k basis elements in hand: only the canonical complement
        # of their span in S_K ∩ F_k is interpolated.  Unlike the polynomial step, this
        # one is probabilistic (pivot pattern, rational reconstruction, one confirming
        # prime), so each result is CERTIFIED before it may enter the basis.
        for k in list(short):
            Kc = reach.get(k)
            if Kc is None or B.filled(k):     # an earlier k can have filled this one
                continue
            try:
                new = I.low_order_members_cz(gens_m, k, Kc, max_degree=macaulay_degree,
                                             max_unknowns=macaulay_max, verbose=verbose,
                                             known=[g for g in B.ops if g.order <= k])
            except ValueError as e:
                tried.append((Kc, "C(z)", k, str(e)))
                continue
            if new is None:
                tried.append((Kc, "C(z)", k, "reconstruction failed"))
                continue
            tried.append((Kc, "C(z)", k, len(new)))
            for g in new:
                if not I.certify(g).ok:
                    tried.append((Kc, "C(z)", k, f"an order-{g.order} result of z-degree "
                                  f"{g.z_degree} FAILED its certificate; not added"))
                    continue
                if B.offer(g):
                    kept = I.add(g)
                    certified.update((id(g), id(kept)))
                    added.append(kept)
            short = [k2 for k2 in orders if not B.filled(k2)]
    bound, c3 = None, None
    if added:
        # The basis was built while order k was short: order-3 operators kept then can be
        # theta-multiples of the new order-2 generators.  Re-offer simplest first (the spans
        # only grow, so the proof carries over) and re-check the rank route on the result.
        B2 = CzBasis(I, kmax=kmax)
        for g in sorted(B.ops, key=lambda g: (g.order, g.z_degree, len(g))):
            B2.offer(g)
        if all(B2.dim(k) >= B.dim(k) for k in orders):
            b2 = _rank_tripwire(
                I.holonomic_rank_bound(K_max=K_max, ops=B2.ops + list(high_seeds))[0], h,
                "the Macaulay step's basis")
            if b2 is not None and b2 <= two_h2:
                B, bound = B2, b2
    _dims_tripwire(B, orders, "the Macaulay step's basis")
    if h >= 2 and B.filled(2):
        c3 = B.target(3) - B.dim_F1(3)
    log = {"level": level, "filtered_dimensions": fd, "first_K": reach, "tried": tried,
           "added": added, "seconds": _time.perf_counter() - t0}
    if verbose:
        dims = ", ".join(f"S_{k} {B.dim(k)}/{B.target(k)}" for k in orders)
        where = "; ".join(
            f"order {k}: {'not in S_K for K <= ' + str(max(fd)) if reach[k] is None else 'first in S_' + str(reach[k])}"
            for k in reach)
        what = ("diagnostic only" if level == 1 else
                f"polynomial multipliers to order {Km}, |c| <= {macaulay_zdeg}" if level == 2 else
                f"polynomial multipliers to order {Km}, |c| <= {macaulay_zdeg}, then rational")
        print(f"  Macaulay step ({what}): +{len(added)} generator(s) of orders "
              f"{sorted(g.order for g in added)}: {dims}   ({where})   [{log['seconds']:.1f}s]")
        if short:
            print(f"  the generators of order {short} are not exhibited (the ideal is proven "
                  f"all the same); macaulay='rational' computes them from S_K, fill_box=D "
                  f"searches boxes up to |a| <= D for them")
    return B, bound, c3, log


def exhibit_filtered_basis(I, macaulay="rational", *, K_max: int = 6, macaulay_K=None,
                           macaulay_zdeg: int = 1, macaulay_max: int = 20000,
                           macaulay_degree: int = 40, reduce: bool = True, verbose: bool = True):
    """Run the Macaulay step on an ideal solve() has already PROVEN whose C(z)-basis is short
    (I.setup["cz"]["filled"] is False), without repeating the search: rebuilds the CzBasis
    from I.setup["cz"]["unreduced_basis"] (all certified) and the seeds of order > kmax,
    runs macaulay_step at the given level, and updates I.setup["cz"] in place (basis,
    unreduced_basis, dims, c3, filled, rank_bound, macaulay).  Returns the new reduced
    basis.  Typical use: a scan ran with the default (diagnostic) and a class came out
    `short`; or in a notebook, after solve(..., verbose=True) printed `filled = False`."""
    from toricpf.ideal import CzBasis
    import time as _time
    cz = I.setup.get("cz")
    if not cz or not cz.get("complete"):
        raise ValueError("exhibit_filtered_basis needs an ideal that solve() has proven complete")
    level = macaulay_level(macaulay)
    h = I.h
    kmax = 4 if h == 1 else 3
    orders = list(range(2, kmax + 1))
    B = CzBasis(I, kmax=kmax)
    B.offer_all(cz["unreduced_basis"])
    high_seeds = [g for g in I.gens if g.order > kmax]
    if all(B.filled(k) for k in orders):
        if verbose:
            print("the filtration is already filled: nothing to exhibit")
        return cz["basis"]
    certified = set()
    t0 = _time.perf_counter()
    B, bound, c3, log = macaulay_step(I, B, high_seeds, level=level, kmax=kmax, K_max=K_max,
                                      macaulay_K=macaulay_K, macaulay_zdeg=macaulay_zdeg,
                                      macaulay_max=macaulay_max, macaulay_degree=macaulay_degree,
                                      certified=certified, verbose=verbose)
    # GKZ seeds the proof needed (solve recorded them): the new generators may make them
    # redundant, so the bound on B alone is checked again
    seeds_needed = list(cz.get("seeds_needed") or [])
    if seeds_needed:
        b_alone = _rank_tripwire(I.holonomic_rank_bound(K_max=K_max, ops=B.ops)[0], h,
                                 "the exhibited basis without the seeds")
        if b_alone is not None and b_alone <= 2 * h + 2:
            seeds_needed, bound = [], b_alone
    basis_ops = list(B.ops)
    reduced = I.reduce_presentation(basis_ops) if (reduce and basis_ops) else basis_ops
    basis_ops, reduced = basis_ops + seeds_needed, list(reduced) + seeds_needed
    cz.update(basis=reduced, unreduced_basis=basis_ops, filled=all(B.filled(k) for k in orders),
              dims={k: (B.dim(k), B.target(k)) for k in orders}, macaulay=log,
              seeds_needed=seeds_needed, fingerprint=B.fingerprint(),
              c3=c3 if c3 is not None else cz.get("c3"),
              rank_bound=bound if bound is not None else cz.get("rank_bound"))
    cz["seconds"] = cz.get("seconds", 0.0) + (_time.perf_counter() - t0)
    I._cz_cache = (tuple(id(g) for g in I._gens), basis_ops, reduced, cz["complete"])
    if verbose:
        print(f"{'filled' if cz['filled'] else 'still short'}: {len(reduced)} operators, orders "
              f"{sorted(g.order for g in reduced)}, z-degrees {sorted(g.z_degree for g in reduced)}, "
              f"c_3 = {cz['c3']}   [{_time.perf_counter() - t0:.1f}s]")
    return reduced



def solve(points=None, *, charges=None, mori_rays=None, cy=None, basis=0, cap=True,
          goal="basis", rungs=None, lattice_powers=(("markov", 2), ("graver", 2), ("graver", 3)),
          lattice_step=1, lattice_dmax=None, lattice_max=1000, box_max=0,
          grow=True, ladder_order="fixed", ladder_growth=0.25, lattice_growth=0.5,
          graver_order="degree", graver_source="scan", graver_radius=3, graver_whole="off",
          lattice_base="box", graver_whole_order3=False, last_resort="auto", certify="basis",
          cz_seed=1, max_unknowns=12000, initial_forms=False,
          diagnostics=False, reduce=True, rank_certificate=True, K_max=6, kappa=None, verbose=True,
          saturate=None, max_order=None, period_class=None, negative=(0,), method=None,
          chart="auto", macaulay="diagnostic", macaulay_K=None, macaulay_zdeg=1,
          macaulay_max=20000, macaulay_degree=40, fill_box=None, mum_chart=None,
          novelty_first=None, chart_hop=None, known_ops=None, known_certify="entry",
          chart_fallback=None, census_max_points=None, census_max_nodes=None, checkpoint=None,
          handover=None, handover_unknowns=6000, **backend_options):
    """Polytope in, a generating set of the Picard-Fuchs ideal over C(z) out, with a proof.

    Give one of: `points` (vertices or lattice points of the reflexive 4-polytope, read in
    the N lattice as CYTools does -- needs CYTools), `cy` (a CYTools CalabiYau), or
    `charges` together with `mori_rays`.

    WHAT IS COMPUTED BY DEFAULT is only what the answer over C(z) needs.  Theorem 'cz'
    fixes the target at each order -- dim_C(z) I_<=2 = C(h,2), dim_C(z) I_<=3 =
    C(h+3,3) - (2h+2), and nothing new above order 3 (order 4 for h = 1) -- so the
    search is driven order by order towards known numbers:

      * the GKZ box operators are seeded (certified) and offered to a CzBasis;
      * along the ladder of z-monomial sets -- Mori degree <= 1, + Markov, + Graver
        (grown), then the lattice powers (`lattice_powers`: degree k in the Markov, then
        in the Graver monomials, truncated by total degree and escalating `lattice_step`
        degrees at a time, each power through all its degrees before the next;
        lattice_power_rungs), then boxes |a| <= 1..box_max (opt-in, box_max=0 by
        default; the boxes are what makes the ladder complete in principle, the lattice
        powers are the conjecture that closes every stored model, Conjecture 'graver' of
        the note); each set computed only when reached -- order 2 is searched until
        dim S_2 = C(h,2); only then order 3, and only if c_3 = dim I_<=3 - dim F_1 I_<=2
        is positive -- if it is 0 no order-3 search is done at all;
      * every operator found is offered to the basis, which keeps it iff it adds a
        C(z)-direction; the polynomial generators are all kept too, because the search
        gauges against them, but nothing downstream is computed from them;
      * max_unknowns (default 12000) caps the size of one search: a search of order k on a
        rung of m monomials has m * C(k+h, h) unknowns, and the null space is a dense
        echelon form of about that many rows and columns modulo p -- 12000 unknowns is
        ~1 GB and minutes, 35000 would be ~10 GB and hours.  A rung whose next search
        would exceed the cap ends the ladder (later rungs only grow); the run is then NOT
        proven with I.setup["cz"]["capped"] = {rung, order, unknowns, max_unknowns}, and
        can be rerun with a larger cap (and fewer parallel workers).  At h = 4 the default
        allows 800 monomials at order 2 and 342 at order 3; nothing run so far has come
        within a factor of five of it;
      * goal="basis" (default): the ladder ends when the filtration is filled (Corollary
        'cz': C(h,2) operators of order 2 and c_3 of order 3 -- the presentation), and the
        rank bound of Theorem 'rank' is recorded as a second proof; the rung at which the
        rank bound first reached 2h+2 is I.setup["cz"]["proven_rung"].  goal="proof": the
        ladder ends as soon as either proof is in hand -- the rank bound on the basis
        (plus any higher-order seeds) can close while an order is still short, the
        five-ray phenomenon, where cancellation among higher multiples supplies what the
        filtration lacks; the basis is then complete but not filtered.  The bound is
        evaluated after every rung once order 2 is filled, and (r3.10g) once order 3 is
        filled while order 2 is still short: S_3 = dim I_<=3 means the basis spans I_<=3,
        which generates the ideal (Corollary 'cz'), so the bound is 2h+2 -- a class proven
        that way is short by its missing order-2 operators, which lie in that span;
      * ladder_order="fixed" (default) runs the rungs in the sequence above.  "cost" keeps
        the toric part first and whole -- Mori, Markov, then the Graver monomials in
        levels of total degree (graver_order="degree") or of anticanonical degree -l_0.a
        ("anticanonical", the key of the fixed ladder's doubling batches), levels merged
        when one would grow the set by less than the
        factor 1 + ladder_growth (0.25) -- because 89% of the h11 = 4 classes close there
        and a Graver monomial is worth more than a box or markov^2 one.  Only then does it
        run the lattice powers (degree by degree, merged below 1 + lattice_growth = 1.5)
        and the boxes up to box_max as a priority queue, always the family step with the
        smallest union next: every candidate is searched at the same order, so size is
        cost, and the rungs below the closing one cost at most a small multiple of it.
        The three h11 = 4 classes that need box 3 / graver^3 are reached at ~50 monomials
        instead of 143; a class whose order 3 is one direction short (08a503fbf590) gets
        its pre-closing lattice degrees merged instead of one null space per degree.  Rung
        names are those of the fixed ladder with "+ Graver deg<=d" / "ac<=d" for the
        levels, so closing_rung still names the family that closed (rungs= and the dense
        chart keep their fixed sequence).  In both orders a rung whose monomial set equals
        the previous one is skipped (the boxes |a| <= 1, 2 inside a Graver square cost a
        full null space each for nothing before);
      * graver_source="scan" (default) takes the Graver monomials from the scan of the box
        |m_a| <= 3 of the chart (graver_monomials), which finds exactly the Graver elements
        inside it; "4ti2" takes 4ti2's whole Graver basis (graver_monomials_4ti2; the scan,
        with a warning, when 4ti2 is missing) -- experimental (r3.9f): the same ideal, other
        rungs (docs/development/EXPERIMENTAL.md).  r3.10k, experimental: "4ti2-box" takes
        4ti2's elements with max |m_a| <= graver_radius (3), "scan-exact" the scan without
        the non-Graver vectors it keeps in 6 of the 4897 h11 = 5 classes -- the same set,
        and what "4ti2-box" falls back to without 4ti2; graver_radius is the box's R for
        "scan", "4ti2-box" and "scan-exact";
      * graver_whole (r3.10k (b), experimental): "rung" adds one rung '+ Graver (whole)',
        4ti2's whole Graver basis, after the Graver levels and before the lattice powers (in
        both ladder orders); past max_unknowns at the next order to search it is skipped
        ("rung") or cut to the largest radius max |m_a| <= r that fits ("cut") -- it never
        caps the ladder.  Without 4ti2 there is no such rung.  "off" (default): as before.
        lattice_base (b'): the graver powers from the Graver levels' set ("box", default),
        from the whole basis ("whole"), or from the whole basis only when its rung added a
        C(z)-direction ("auto").  graver_whole_order3 (c): with goal="proof", the whole rung
        is also searched at order 3 while order 2 is short, when order 3 fits max_unknowns
        (an order-3 fill proves the class on the rank route, r3.10g).  The record's
        `graver_whole` says what the rung did (cz["graver_whole"]).  Not with rungs= or the
        dense chart;
      * certify="basis" (default): a search certifies only the operators that add a
        C(z)-direction to the basis (the smallest first, decided on a scratch copy); the
        other kernel elements -- new within the box but C(z)-redundant, dozens per rung on
        a class whose order 3 is one direction short -- are kept as generators for the
        gauge without a certificate and never enter the basis.  The proof is unchanged:
        every operator returned is certified; an uncertified operator is a C(z)-combination
        of certified annihilators with probability 1 - O(2^-60) and can at worst gauge a
        column away in a later box, a missed direction the counts detect (search_certified).
        On the h11 = 4 class 08a503fbf590 the certificates were 611 of 1424 s for 113
        operators against 9 in the basis.  certify="all" is the previous behaviour;
        I.setup["cz"]["n_certified"] / ["n_uncertified"] count the generators.  One
        difference in the output is possible: the final basis is re-chosen, smallest
        first, among the certified generators, so a smaller C(z)-equivalent of an earlier
        operator that a later rung returns stays uncertified and is not swapped in (the
        same span, a few more terms; the search of an order stops once it is filled, so
        this needs a rung that fills an order and finds a smaller representative of an
        earlier direction at the same time);
      * last_resort: when the ladder runs out with order 2 short, an order-3 search on the
        last rung the cap allows can still close the rank route (the h11 = 4 model of the
        development note: three of six order-2 generators, proven by twelve of order 3).
        "always" runs it, "never" does not, "auto" (default) runs it only with
        goal="proof": with goal="basis" the result would be proven but short and the class
        rerun with a wider ansatz anyway, and the escalation is the most expensive step of
        the ladder (141 s, 388 s and about 3000 s on the three h11 = 4 classes, where it
        found only consequences of the missing order-2 operator); the class is then NOT
        proven with I.setup["cz"]["last_resort"] = "skipped" and the dimensions say what is
        missing;
      * only the basis is certified to annihilate w0 to all orders, and (rank_certificate=True;
        solve(confirm=True/False) before the release, still accepted with a DeprecationWarning:
        a string confirm= is the backend's, MMConfig(confirm=...))
        the rank certificate is evaluated on it as an independent second proof; on the
        filtration route it must give 2h+2, and when it gives more at the random point (a
        point where the symbol ranks drop, O(deg/p), or a bug) a RuntimeWarning is issued
        and I.setup["cz"]["confirm_mismatch"] records the bound, the proof standing on
        the counts of Corollary 'cz'.  r3.11.76: a bound below 2h+2 anywhere, or more
        C(z)-independent annihilators in an order than Theorem 'cz' allows, raises a
        RuntimeError -- no proof is claimed.  With initial_forms=True or diagnostics=True the
        generators the lazy mode left uncertified are certified before the C[z] steps,
        which use every generator (a failure drops the operator;
        cz["dropped_uncertified"] counts them).  The random point of the C(z)-counts is
        fixed by cz_seed (default 1), so a run is reproducible; the point at which the
        counts are taken decides nothing about the proof (a rank at a point never exceeds
        the generic rank: a bad point can only make the counts low and the ladder long,
        and a direction lost that way stays lost for the run, since the operator remains
        in the gauge table) -- a rerun with another cz_seed is the remedy, and a result
        that is `not proven` or `short` twice with different seeds is not a bad point.
        cz["fingerprint"] is a canonical identifier of the C(z)-span of the basis (the
        reduced echelon form of S_3 at a fixed point, hashed; CzBasis.fingerprint): two
        runs of one class agree on it whatever their presentations, and compare_ledgers.py
        compares it;
      * with reduce=True the basis is passed through reduce_presentation;
      * the Macaulay step: when the proof came by the rank route with some order k <= 3
        short of its target, the missing generators of I_PF ∩ F_k are in the ideal all the
        same (as combinations of theta-multiples whose higher-order parts cancel) and may
        simply have a z-degree beyond the ladder.  macaulay="diagnostic" (the default, a few
        seconds) only reports, via filtered_dimensions, at which K they appear in S_K
        (I.setup["cz"]["macaulay"]["first_K"]) and records I.setup["cz"]["filled"] = False.
        macaulay="polynomial" also runs low_order_members: exact, polynomial multipliers
        z^c theta^d, |c| <= macaulay_zdeg, ord + |d| <= macaulay_K (default: the highest order
        present + 2), within macaulay_max unknowns.  macaulay="rational" (or True) then runs
        low_order_members_cz: the kernel of the Macaulay matrix over C(z), by evaluation at
        random points modulo primes and interpolation of the numerators and the common
        denominator (degrees up to macaulay_degree), at the first K where
        filtered_dimensions says they are present, interpolating only the complement of
        the order-<= k basis elements already in hand.  What the polynomial step finds
        joins the basis without a certificate (an exact combination of certified
        operators); what the rational step finds is probabilistic in its reconstruction
        and is certified first.  Neither step has recovered a missing generator on a
        real case so far: on the h11 = 4 model of the development note the polynomial step
        finds nothing and the rational step meets echelon-canonical representatives of
        degrees 22-26 against the minimal 7, 8, 8 (it reports those degrees and stops) --
        the lattice rungs are what find them.  So the rational step is a diagnostic of the
        canonical degrees; the default only diagnoses, and a scan reruns the unfilled
        classes afterwards with a wider ansatz (generate_pf.py --retry short).
        fill_box=D continues the order-2 (and order-3) search with boxes up to |a| <= D
        after the proof instead, which is slower but finds generators whose multipliers
        are not polynomial of low degree; the verbose output says what is still missing.

    The result is in I.setup['cz'] and is what I.cz_minimal() returns.

    chart: 'auto' (default), 'mum' or 'dense' -- the chart the search runs in.  The answer
    over C(z) is chart-independent, and the search needs only condition (a) (the orthant
    contains the support) and l_e <= 0 in the equation columns, which dense_chart
    guarantees.  'dense' computes in dense_chart(Q_mum), the unimodular cone containing the
    support cone with the most support points (the whole orthant when the support cone is
    simplicial and unimodular), and transports the result to the MUM chart with
    change_chart; the dense-chart ideal is kept in I.setup['dense_ideal'].  'auto' does so
    only when the null spaces read series rows (method='modular', or rows='series'), where
    the unisolvence depth of a thin support is what makes a search slow; with identity rows
    (the default) the MUM chart costs nothing extra and 'auto' stays there without computing
    the dense chart (r3.11.5).  In the dense chart the ladder is boxes |a| <= 1..box_max and then
    the MUM chart's Graver monomials transported (shifted to be polynomial).

    NOT computed unless asked: the completion of the initial forms over C[z]
    (initial_forms=True, formerly saturate=True -- this is what makes the Hilbert
    function (1,h,h,1,0), and it can need operators of order 4 or 5); Hilbert-function
    and principal-discriminant diagnostics (diagnostics=True); the full report()
    (either flag, or call I.report() yourself).

    grow: the Graver rung is reached in steps that double the monomial set, adding the
    new monomials in order of anticanonical degree -l_0.a, then total degree; the ladder
    stops at the first step that closes (each step's null space costs at most 1/8 of
    the next, so the detour costs about 15% when everything is needed and saves the
    rest when it is not).  grow=False adds the Graver set in one rung.

    rungs: a list of z-monomial sets (or (name, set) pairs) to use instead of the
    default ladder -- e.g. a Markov set computed elsewhere.  They are exponents in the
    coordinates of the chart solve() computes in, which it prints; when `charges` is passed
    and is already a MUM chart, that chart is the one given, rows in the given order.

    negative: the equation columns -- (0,) for a hypersurface, (0, 1, ...) for a complete
    intersection given by charges= and mori_rays= (columns 0..r-1 the r equations, every row
    <= 0 there; e.g. examples/examples.ipynb).  points= and cy= are hypersurfaces only.
    period_class: GLSMPeriod by default (the closed form, evaluated only at the support
    points the search reads); any class taking the charge matrix can be passed.  The
    verbose banner prints the package version and the period class actually in use.
    method: the backend.  By default solve() uses toricpf.multimodular (loaded on first use)
    with SOLVE_DEFAULTS, rows='identity': series-free rows, so a thin support cannot produce
    false operators, in one process and one FLINT thread, so that many solves can run side
    by side.  For one large solve add workers='auto', threads='auto' (worker processes and
    FLINT threads, one per CPU; THIN5: 27.8 s -> 17.7 s on an M-series Mac).  Keywords
    override the defaults; method='modular' is the original path; after
    toricpf.multimodular.enable(...) its settings apply instead.

    What can still go wrong, and what it looks like:

    * non-favorable polytope -> raises.
    * no MUM chart with l_0 <= 0 -> mum_setup raises (see mum_bases).
    * the ladder runs out -> I.setup['cz']['complete'] is False, and the dimensions
      printed say how far the basis got; box_max=D adds the boxes |a| <= 1..D after the
      lattice rungs (complete in principle, cubic in C(D+h, h)), lattice_powers can be
      widened (e.g. (("graver", 3),)), lattice_max raised; ladder_order="cost" tries the
      small boxes early; with order 2 short, last_resort="always" runs the order-3 search on
      the last rung for a rank-route proof (I.setup['cz']['last_resort'] says whether it ran).
    * PROVEN, but an order short of its target and the Macaulay step did not fill it ->
      the missing generators have large z-degree; the output names the K at which they
      enter S_K, and fill_box= or a larger macaulay_zdeg / macaulay_K finds them.

    mum_chart=None (default) takes "min_degree" for a polytope or a CalabiYau with basis 0,
    and "census" otherwise (default_mum_chart; since 4 Nov 2026, after a benchmark of 420
    h11 = 5 classes: chart 0's time x0.64); with charges= the caller's chart is kept.  The
    h11 = 1-5 ledgers computed before that are in census chart 0: mum_chart="census" reproduces
    them.  params["mum_chart"] records the chart taken.
    mum_chart="census" computes in mum_bases' chart number `basis`, found by
    enumerating unimodular cones of the Kahler cone (stopping at that chart since r3.7).
    (The "direct" chart, built without enumeration, was removed in r3.11.80: its charts were
    thin, the operators of higher z-degree and the ladder slower.)  "min_degree" (r3.10i; the
    default since 4 Nov): of the first
    ideal.MIN_DEGREE_LIMIT charts of the census -- all MUM charts -- it takes the one of smallest
    degree on the period's support (ideal.min_degree_mum_chart: the smallest total degree of the
    support cone's rays), chart 0 on ties; I.setup["chart_choice"] records which.  On 420
    h11 = 5 classes (3 Nov) it proved every class in 0.64 of chart 0's time.
    Since r3.10l the census is searched depth first (ideal._lex_mum_bases): the same charts in the
    same order, without walking the h-subsets that cannot hold one.  "cones" (r3.10l,
    EXPERIMENTAL) builds one chart from the simplicial cones of Kahler rays around -K_V
    (ideal.cone_mum_chart: no candidate list; the least support degree).  census_max_points and
    census_max_nodes (default None) bound the census -- its parallelepiped points counted with
    repetition, and the search's nodes; past a bound solve raises ideal.ChartSearchTooLarge, or,
    with chart_fallback="cones", takes cone_mum_chart's chart (I.setup["chart_choice"] says so).

    novelty_first (default None: on wherever it applies; r3.8b, the default since r3.8b.3): a
    null space that the first two primes do not settle keeps its operators modulo p1 p2, and
    only those certified -- the ones that add a C(z)-direction -- are reconstructed; the
    C(z)-redundant ones, which carry the large coefficients, serve the gauge as residues and
    are dropped from the ideal at the end (toricpf.multimodular, "Novelty-first").  The basis,
    the certificates, the counts and the fingerprint are the same as without it (all 1177
    proven h11 = 4 classes, 31 Oct); I.setup["cz"]["novelty_first"] says whether it ran and how
    many generators were dropped (len(I) counts the exact ones only).  It applies with the
    multimodular backend and 2^61 - 1 as the first prime, and not with certify="all",
    initial_forms or diagnostics, which use every generator exactly: by default it then stays
    off quietly, with the reason recorded; novelty_first=True also says so when verbose.
    novelty_first=False reconstructs every generator exactly -- for work that wants all of
    them (exporting every generator, the polynomial ideal over C[z]), not just the basis.

    chart_hop (r3.10j, EXPERIMENTAL; default None, off): "graver" (or True) or "markov".  When
    the ladder is about to leave the toric rungs -- before the first lattice power or box with
    "graver", before the Graver rungs with "markov" -- and an order is still short, the
    operators found so far are moved into each of the first ideal.MIN_DEGREE_LIMIT census
    charts (from their z-exponents alone, ideal.moved_z_degree) and the search goes on in the
    chart where they are smallest (ideal.chart_hop_choice: their largest, then total z-degree,
    then the support rays' degree), with them as known operators, if that chart is smaller
    than the one it started in; otherwise it goes on where it is.  The missing operators are
    not needed for the choice: on the 44 slowest multi-chart h11 = 5 classes the operators found
    through + Markov pointed to a chart where the rest are no larger in all but 2 of the 43
    still short there (support degree alone, mum_chart="min_degree": 5).  I.setup["chart_choice"] records the hop
    (method "hop"; the rung before which it came, the degrees before and after, the rungs and
    seconds of the first chart, and the basis's fingerprint moved back into the first chart,
    comparable with a run that stayed there); the result is in the new chart's coordinates.
    Not with rungs= or the dense chart.

    known_ops: operators known to lie in the ideal, in the coordinates of `charges` (so only
    with charges=): each is certified (an error if one does not annihilate the period), added
    as a generator and offered to the basis before the ladder -- the chart hop passes the
    operators it moves this way.  Items may be (operator, label) pairs; the label is what
    found_on says for it (default "given").

    known_certify (r3.11.18, experimental): "entry" (the default) certifies each known
    operator as it is added, as above.  "proof" adds them uncertified (kept for the gauge,
    like the search's operators that add no direction) and certifies a known operator only
    when a proof is claimed and it is in the basis then -- a failure is an operator under
    not_certified and no proof, as for any other; a solve that proves nothing certifies
    none of them (cz["known_uncertified"] counts them).  The proof rests on the
    certificates computed in this solve either way.  For the rounds of the tail (the
    development package's targeted_solve.py --known-certify proof), where every round but
    the last proves nothing and re-certified the same operators: the setup of c7c9bfc76c05
    (h11 = 7, 22 known operators of z-degree up to 15) was 477 s, almost all of it
    certificates.

    checkpoint (r3.11.37, draft; default None): a callable, called after every rung of the
    ladder (and after the order-3 search on the last rung) that changed the found operators
    or proved the ideal, with a dict: "rung", "route" (None, "rank" or "filtration"; None
    while known operators in the basis lack their certificates -- r3.11.76 -- whose number is
    "uncertified_in_basis"; a last state follows their certificates),
    "proven_rung", "rank_bound", "c3", "dims" ({k: (found, target)}), "ops" (the operators
    found so far, certified -- B.ops; with route "rank" also the GKZ seeds of order > 3 the
    bound used, whose orders are in "seeds_needed"), "charges", "negative", "mori_coords"
    (the chart they are written in), "ladder" (the rungs so far) and "seconds".  For
    generate_pf.py --partial-records: a solve stopped later (a timeout, a crash) keeps what
    it found, and a proof the rank bound gave before the fill.  An exception in it is printed
    and ignored.  The chart hop's second solve passes it on (its states are in the new chart).

    handover (draft; default None) and handover_unknowns (default 6000): a hook that can stop
    the ladder before a large search, so that another method can take the class from its
    record.  handover(state) is called before a rung's order-2 search while order 2 is short,
    and before its order-3 search once order 2 is complete, when nothing is proven and the
    search would have handover_unknowns or more unknowns.  state has "order" (2 or 3), "rung",
    "monomials", "unknowns", "h", "dims" ({"2": [found, target], ...}), "c3" (target(3) -
    dim F_1 I_<=2 once order 2 is complete, else None), "ops" (the basis's operators of orders 2
    and 3: the basis's own objects, read-only), "cache" (a dict that lives as long as the
    solve, for the hook's own use) and "api" (HANDOVER_API, 1: the version of this contract).
    None (or False) lets the search go on; a dict, even an empty one, stops the ladder there,
    unproven, and becomes cz["handover"] (the record's handover field, so it must be JSON),
    with the rung ("before"), the order, its size and the dims, which a key of the hook's of
    the same name does not overwrite; anything else raises TypeError.  With
    checkpoint= (generate_pf.py --partial-records) the record keeps the operators found.  For
    example, handover=lambda s: {"route": "order3"} if s["order"] == 3 else None with
    handover_unknowns=0 stops every class with c3 > 0 as soon as order 2 is complete.
    generate_pf.py --handover MODULE:FUNCTION passes a hook by name (r3.11.37 and r3.11.79
    built two in: the triage of a box route and the order-3 route for the Fermat type; since
    the split they live with those routes).
    """
    if isinstance(backend_options.get("confirm"), bool):        # solve(confirm=) before the release
        warnings.warn("solve(confirm=True/False) is now solve(rank_certificate=...), the rank "
                      "certificate as a second proof; confirm= now reaches the backend "
                      "(MMConfig(confirm='product' or 'canonical'))", DeprecationWarning, stacklevel=2)
        rank_certificate = backend_options.pop("confirm")
    _call = dict(locals())          # the arguments as given, for the second solve of a chart hop
    import time as _time
    from toricpf.ideal import CzBasis, setup_monomials
    t_start = _time.perf_counter()
    if chart_hop is True:
        chart_hop = "graver"
    if chart_hop in (None, False, "off"):
        chart_hop = None
    elif chart_hop not in ("graver", "markov"):
        raise ValueError("chart_hop must be None (off), 'graver' (hop before the lattice powers) or "
                         "'markov' (hop before the Graver rungs)")
    if known_ops and (points is not None or cy is not None):
        raise ValueError("known_ops are in the coordinates of charges=, so they need charges= "
                         "and mori_rays= rather than points= or cy=")
    if known_certify not in ("entry", "proof"):
        raise ValueError("known_certify must be 'entry' (certify each known operator as it is "
                         "added) or 'proof' (only those in the basis when a proof is claimed)")
    if saturate is not None:                      # old name of the flag
        initial_forms = bool(saturate)
    if cy is None and points is not None:
        from cytools import Polytope
        p = Polytope(points)
        if not p.is_favorable(lattice="N"):
            raise ValueError("non-favorable polytope: the toric divisors do not span H^2(X)")
        t = p.triangulate()
        cy = t.cy() if hasattr(t, "cy") else t.get_cy()
    elif cy is not None:
        require_favorable(cy)                      # 1.0.0rc1: as points= does (Reviewer C)
    cone_source = "as given (mori_rays=)"
    if cy is not None:
        charges, mori_rays = cytools_data(cy, cap=cap)
        cone_source = cytools_data.source
    if charges is None or mori_rays is None:
        raise ValueError("give points, cy, or charges together with mori_rays")

    negative = tuple(sorted(int(e) for e in negative))
    if negative != (0,) and (points is not None or cy is not None):
        raise ValueError("a complete intersection (negative != (0,)) is given by charges=, "
                         "mori_rays= and negative=; points= and cy= are hypersurfaces")
    if graver_source not in GRAVER_SOURCES:
        raise ValueError("graver_source must be 'scan' (the box |m_a| <= 3), '4ti2' (the whole "
                         "Graver basis), '4ti2-box' (4ti2's elements in the box) or 'scan-exact' "
                         "(the scan without its non-Graver vectors)")
    if not isinstance(graver_radius, int) or isinstance(graver_radius, bool) or graver_radius < 1:
        raise ValueError("graver_radius must be an integer >= 1 (the box max |m_a| <= R)")
    if graver_whole not in GRAVER_WHOLE_MODES:
        raise ValueError("graver_whole must be 'off', 'rung' (4ti2's whole Graver basis as one "
                         "rung, skipped past max_unknowns) or 'cut' (cut to the radius that fits)")
    if lattice_base not in LATTICE_BASES:
        raise ValueError("lattice_base must be 'box', 'whole' or 'auto'")
    if mum_chart is None:
        mum_chart = default_mum_chart(len(charges), from_polytope=(points is not None or cy is not None),
                                      basis=basis)
    elif mum_chart not in MUM_CHARTS:
        raise ValueError("mum_chart must be None (the default), 'census', 'min_degree' or 'cones'")
    setup = mum_setup(charges, mori_rays, basis=basis, lazy=True, negative=negative,
                      prefer_input=(points is None and cy is None), chart_method=mum_chart,
                      chart_fallback=chart_fallback, census_max_points=census_max_points,
                      census_max_nodes=census_max_nodes)
    setup["graver_source"] = graver_source         # read by setup_monomials (lazy sets)
    setup["graver_radius"] = graver_radius
    setup["lattice_base"] = lattice_base             # read by lattice_base_set (r3.10k)
    setup["negative"] = negative
    setup["mori_cone"] = cone_source
    I_period_name = (period_class or GLSMPeriod).__name__
    Q_mum = setup["charges"]
    h = len(Q_mum)
    kmax = 4 if h == 1 else 3
    two_h2 = 2 * h + 2
    if method is None and not _multimodular_enabled():
        method = "multimodular"
    if method == "multimodular":
        backend_options = {**SOLVE_DEFAULTS, **backend_options}
    Q_run, dense, chart_reason = choose_chart(
        Q_mum, negative=negative, chart=chart,
        series_rows=_uses_series_rows(method, backend_options))
    if verbose:
        print(f"toricpf {__version__}, period class {I_period_name}"
              + (f", method {method}" if method else "")
              + "".join(f", {k} {v}" for k, v in backend_options.items())
              + (f", complete intersection (equation columns {list(negative)})"
                 if negative != (0,) else ""))
        print("Mori cone:", cone_source)
        describe_setup(setup)
        t4 = four_ti_2_info()
        have = [k for k in ("markov", "graver") if t4[k]]
        print("4ti2:", (" and ".join(have) + " in this environment" if have else
                        "not in this environment (the Graver set stands in for a Markov basis)")
              + (f", version {t4['version']}" if t4.get("version") else ""))
        print("computing in the", chart_reason)
        if dense is not None:
            for row in Q_run:
                print("    ", list(row))
    if diagnostics:
        print("principal discriminant meets z = 0 in the MUM chart:",
              discriminant_meets_origin(Q_mum, negative)[0])

    if period_class is None and negative != (0,):
        def period_class(Q):                       # a complete intersection
            return GLSMPeriod(Q, negative=negative)
    # in the dense chart z = 0 is not a MUM point, so the Mori check is skipped there
    I = PFIdeal.from_charges(Q_run, mori_rays=None if dense is not None else mori_rays, cy=cy,
                             period_class=period_class, method=method, **backend_options)
    I.setup = dict(setup, computed_in=Q_run, chart=chart_reason)
    # novelty-first (r3.8b; the default since r3.8b.3, novelty_first=None): asked for unless
    # novelty_first=False; nf_off says why it cannot run here (None: it runs)
    nf_asked = novelty_first is not False
    nf_off = None
    if nf_asked:
        if getattr(I, "method", None) != "multimodular":
            nf_off = "the backend is not 'multimodular'"
        elif certify != "basis":
            nf_off = "certify='all' certifies every operator"
        elif initial_forms or diagnostics:
            nf_off = "initial_forms / diagnostics use every generator exactly"
        else:
            from toricpf import multimodular as _mm
            nf_off = _mm.novelty_first_possible(I.mm)
        if nf_off is None:
            I.mm.novelty_first = True
        if verbose and (nf_off is None or novelty_first is True):
            print("novelty-first: " + ("C(z)-redundant operators are kept modulo two primes"
                                       if nf_off is None else f"off ({nf_off})"))
    if kappa is None and cy is not None and negative == (0,):
        # the classical triple intersection numbers in the basis dual to the MUM chart:
        # c_3(kappa) is the upper bound for c_3 (equal on the stored models, strict for some)
        kappa = cytools_kappa(cy, setup["charges"])
    if kappa is not None:
        I.setup["kappa"] = kappa
    # certified inside seed_gkz; the polynomial membership test is skipped (C[z] only)
    seeds = I.seed_gkz(relations=mori_rays, check_contained=initial_forms)
    certified = {id(g) for g in seeds}
    uncertified = set()                 # generators kept for the gauge without a certificate
    known_pending = set()               # known_certify="proof": known operators not certified yet
    known_failed = []                   # ... and those whose certificate failed
    origin = {id(g): "GKZ seed" for g in seeds}     # rung each generator was found on (by id)
    origin_val = {}                                 # ... and by value, for copies (Macaulay step)
    high_seeds = [g for g in seeds if g.order > kmax]
    B = CzBasis(I, kmax=kmax, seed=cz_seed)
    B.offer_all(seeds)
    # r3.11.76: the tripwires (_rank_tripwire, _dims_tripwire) stop the solve at once while
    # every operator of the basis is certified.  While known operators in it await their
    # certificates (known_certify="proof") or have failed one, a false known operator explains
    # a tripped check, and its certificate, not the tripwire, is the designed answer (no proof,
    # the operator under not_certified): the trip is kept, and raised after the ladder only if
    # all their certificates pass.
    deferred_trips = []

    def settled() -> bool:
        return not any(id(g) in known_pending or any(g is f for f in known_failed)
                       for g in B.ops)

    def check_rank(bound, where):
        try:
            return _rank_tripwire(bound, h, where)
        except RuntimeError as e:
            if settled():
                raise
            deferred_trips.append(str(e))
            return bound

    def check_dims(where):
        try:
            _dims_tripwire(B, range(2, kmax + 1), where)
        except RuntimeError as e:
            if settled():
                raise
            deferred_trips.append(str(e))
    if verbose:
        print(f"seeded {len(seeds)} GKZ box operators of orders {[g.order for g in seeds]}")
    if known_ops:
        # operators known to lie in the ideal (the chart hop's moved operators, say), in the
        # coordinates of `charges`: moved into the chart of the search if that differs,
        # certified like the GKZ seeds, and offered to the basis
        Qg = charges_with_origin(charges)
        Qr = [tuple(int(x) for x in r) for r in Q_run]
        N_k = None if Qg == Qr else chart_change_matrix(Qg, Qr)
        known = []
        for item in known_ops:
            g, label = item if isinstance(item, tuple) else (item, "given")
            if N_k is not None:
                g = g.change_chart(N_k).strip_content()
            g = I.add(g)
            if known_certify == "proof":             # certified if a proof needs it (below)
                uncertified.add(id(g))
                known_pending.add(id(g))
            else:
                if not I.certify(g).ok:
                    raise ValueError(f"a known operator does not annihilate the period: {g}")
                certified.add(id(g))
            origin[id(g)] = label
            known.append(g)
        B.offer_all(sorted((g for g in known if g.order <= kmax),
                           key=lambda g: (g.order, g.z_degree, len(g))))
        check_dims("the GKZ seeds and the known operators")
        if verbose:
            print(f"{len(known)} known operators (orders {sorted(g.order for g in known)}, z-degrees "
                  f"{sorted(g.z_degree for g in known)}) "
                  + ("offered to the basis (certified if a proof needs them)"
                     if known_certify == "proof" else "certified and offered to the basis"))
    if diagnostics and dense is None:
        print(f"Hilbert function of the GKZ ideal {I.hilbert_function()}")

    def transported(mons):
        """Exponent sets of the MUM chart in the running chart, shifted to be polynomial
        (z_mum^a = z_run^{N^T a}, N = chart_change_matrix(Q_mum, Q_run))."""
        N = chart_change_matrix(Q_mum, Q_run)
        imgs = [tuple(sum(N[i][j] * a[i] for i in range(h)) for j in range(h)) for a in mons]
        shift = tuple(max(0, -min(v[j] for v in imgs)) for j in range(h))
        return frozenset(tuple(x + s for x, s in zip(v, shift)) for v in imgs)

    ladder_hint = {}       # {"next": monomials of the next rung}, where the ladder knows it

    def whole_need(zs):
        """(order, unknowns) of the search on zs at the first order still short."""
        k = next((k for k in orders if not B.filled(k)), orders[-1])
        return k, unknowns(k, zs)

    def whole_rung(cum):
        """r3.10k (b): '+ Graver (whole)' after the Graver levels, or None (graver_whole_rung)."""
        if graver_whole == "off":
            return None
        r = graver_whole_rung(setup, cum, graver_whole, need=whole_need, max_unknowns=max_unknowns)
        info = setup["graver_whole_info"]
        if verbose and r is None:
            print(f"  + Graver (whole): {info['outcome']}"
                  + (f" ({info['monomials']} monomials, {info['new']} new; max_unknowns = "
                     f"{max_unknowns})" if "new" in info else ""))
        elif verbose and info["outcome"] != "searched":
            print(f"  + Graver (whole): {info['outcome']} ({info['searched']} of its "
                  f"{info['new']} new monomials; the whole set would pass max_unknowns = "
                  f"{max_unknowns})")
        return r

    def ladder():
        if rungs is not None or dense is not None:
            if graver_whole != "off":
                setup["graver_whole_info"] = {"mode": graver_whole, "outcome": "not in this ladder ("
                                              + ("rungs=" if rungs is not None else "the dense chart")
                                              + ")"}
        if rungs is not None:
            for i, r in enumerate(rungs):
                yield r if (isinstance(r, tuple) and len(r) == 2 and isinstance(r[0], str)) \
                    else (f"rung {i + 1}", frozenset(r))
            return
        if dense is None and ladder_order == "cost":
            yield from cost_ordered_rungs(setup, lattice_powers=lattice_powers,
                                          lattice_dmax=lattice_dmax, lattice_max=lattice_max,
                                          box_max=box_max, growth=ladder_growth,
                                          lattice_growth=lattice_growth, graver_order=graver_order,
                                          on_cap=print if verbose else None,
                                          whole_rung=whole_rung if graver_whole != "off" else None)
            return
        if dense is not None:
            cum = frozenset()
            for D in range(1, box_max + 1):
                cum = box_monomials(h, D, cum)
                yield f"box |a| <= {D}", cum
            cum = cum | transported(setup_monomials(setup, "graver"))
            yield "+ Graver (transported)", cum
            return
        cum = set(setup["mori_monomials"])
        yield "Mori degree <= 1", frozenset(cum)
        cum |= set(setup_monomials(setup, "markov"))
        yield "+ Markov", frozenset(cum)
        Q0 = setup["charges"]
        extra = sorted(set(setup_monomials(setup, "graver")) - cum,
                       key=lambda a: (-sum(Q0[i][0] * a[i] for i in range(h)), sum(a), a))
        while extra:
            take = len(extra) if not grow else max(1, len(cum))   # double the set
            cum |= set(extra[:take])
            extra = extra[take:]
            # the next Graver level is known here (and only here, without computing ahead):
            # incremental elimination need not record a null space the next one cannot use
            ladder_hint["next"] = (len(cum) + (len(extra) if not grow else
                                               min(len(extra), max(1, len(cum))))
                                   if extra else None)
            yield ("+ Graver" if not extra else f"+ Graver, {len(cum)}"), frozenset(cum)
        r = whole_rung(cum)                       # r3.10k (b): None unless graver_whole is on
        if r is not None:
            ladder_hint["next"] = None
            cum = set(r[1])
            yield r[0], frozenset(cum)
        if lattice_powers:
            for name_, zs in lattice_power_rungs(setup, cum, lattice_powers, step=lattice_step,
                                                 dmax=lattice_dmax, size_cap=lattice_max,
                                                 on_cap=print if verbose else None):
                cum = set(zs)
                yield name_, zs
        for D in range(1, box_max + 1):
            yield f"+ box |a| <= {D}", box_monomials(h, D, cum)

    if goal not in ("basis", "proof"):
        raise ValueError("goal must be 'basis' (the filtered presentation) or 'proof'")
    if certify not in ("basis", "all"):
        raise ValueError("certify must be 'basis' (certify what adds a C(z)-direction) or 'all'")
    if graver_order not in ("degree", "anticanonical"):
        raise ValueError("graver_order must be 'degree' or 'anticanonical'")
    if ladder_order not in ("fixed", "cost"):
        raise ValueError("ladder_order must be 'fixed' (the sequence of rungs) or 'cost' "
                         "(the smallest candidate rung next)")
    if last_resort not in ("auto", "always", "never"):
        raise ValueError("last_resort must be 'auto', 'always' or 'never'")
    orders = list(range(2, kmax + 1))
    log, route, bound, last_zset = [], None, None, None
    c3, deepenings, proven_rung, skipped = None, [], None, []

    def rung_line(name, zset, searched, t0, capped=None):
        entry = {"rung": name, "monomials": len(zset), "generators": len(I),
                 "searched_orders": searched, "basis": len(B.ops),
                 "dims": {k: (B.dim(k), B.target(k)) for k in orders}, "c3": c3,
                 "seconds": _time.perf_counter() - t0}
        if capped:
            entry["capped"] = capped
        log.append(entry)
        if verbose:
            dims = ", ".join(f"S_{k} {B.dim(k)}/{B.target(k)}" for k in orders)
            extra = f", c_3 = {c3}" if c3 is not None else ""
            sk = (f"searched order {searched}" + (f", order {capped['order']} capped" if capped else "")
                  if searched else (f"order {capped['order']} capped" if capped else
                                    "nothing to search"))
            print(f"  ansatz {name:18s} ({len(zset):3d} monomials): {sk:22s} {dims}{extra}"
                  f"   [{entry['seconds']:.1f}s]")

    if handover is not None and not callable(handover):
        raise ValueError("handover must be None or a callable: state -> dict or None")
    ho_cache, handed = {}, None

    def ask_handover(k, name, zset):
        """The hand-over hook before a rung's order-k search (see the docstring): None to
        search, or cz["handover"]'s record to stop the ladder here."""
        if handover is None or route is not None or h < 2 or unknowns(k, zset) < handover_unknowns:
            return None
        dims = {str(kk): [B.dim(kk), B.target(kk)] for kk in orders}
        state = {"api": HANDOVER_API, "order": k, "rung": name, "monomials": len(zset),
                 "unknowns": unknowns(k, zset), "h": h, "dims": dims,
                 "c3": B.target(3) - B.dim_F1(3) if 3 in orders and B.filled(2) else None,
                 "ops": [g for g in B.ops if g.order in (2, 3)], "cache": ho_cache}
        out = handover(state)
        if out is None or out is False:
            return None
        if not isinstance(out, dict):
            raise TypeError(f"the hand-over hook returned a {type(out).__name__}: None (or False) "
                            f"lets the search go on, a dict stops the ladder")
        try:                                     # it goes into the record: JSON or nothing
            out = json.loads(json.dumps(out))
        except (TypeError, ValueError) as e:
            raise TypeError(f"the hand-over hook's dict is not JSON ({e}); it becomes the "
                            f"record's handover field") from None
        # the core's facts last: a hook's key of the same name does not overwrite them
        rec = {**out, "before": name, "order": k, "monomials": len(zset),
               "unknowns": state["unknowns"], "dims": dims}
        if verbose:
            print(f"  hand-over before the order-{k} search on '{name}' ({len(zset)} monomials, "
                  f"{state['unknowns']} unknowns): " + str(out.get("why") or out.get("route")
                                                           or "the hook stops the ladder"))
        return rec

    ck_seen = [None]

    def ckpt(name):
        """r3.11.37 (draft): checkpoint(state) after a rung that changed the found operators or
        the route (see the docstring).  r3.11.76: no route is
        stated while the basis holds known operators without a certificate (known_certify=
        "proof" certifies them only after the ladder) or with a failed one."""
        if checkpoint is None:
            return
        n_unc = sum(1 for g in B.ops if id(g) in known_pending
                    or any(g is f for f in known_failed))
        key = (tuple(B.dim(k) for k in orders), len(B.ops), route, n_unc)
        if key == ck_seen[0]:
            return
        ck_seen[0] = key
        try:
            rank = route == "rank"
            checkpoint({"rung": name, "route": None if n_unc else route,
                        "uncertified_in_basis": n_unc, "proven_rung": proven_rung,
                        "rank_bound": bound, "c3": c3,
                        "dims": {k: (B.dim(k), B.target(k)) for k in orders},
                        "ops": list(B.ops) + (list(high_seeds) if rank else []),
                        "seeds_needed": [g.order for g in high_seeds] if rank else [],
                        "charges": [[int(x) for x in r] for r in setup["charges"]],
                        "negative": [int(e) for e in I.negative],
                        "mori_coords": [[int(x) for x in m] for m in setup.get("mori_coords", ())],
                        "ladder": list(log), "seconds": _time.perf_counter() - t_start})
        except Exception as e:                      # noqa: BLE001 -- never stops the solve
            if verbose:
                print(f"  checkpoint after '{name}' failed: {type(e).__name__}: {e}")

    def search_into_basis(k, zset, name):
        # certified BEFORE they are offered: an operator that passes every row the
        # search used can still fail deeper (search_certified deepens until none do).
        # With certify="basis" only the operators that add a C(z)-direction are certified
        # (decided on a scratch copy of B, smallest first); the rest stay generators for
        # the gauge, uncertified, and never enter the basis.
        new = I.search_certified(k, zset, verbose=verbose,
                                 basis=B if certify == "basis" else None)
        for g in new:
            origin.setdefault(id(g), name)
        skipped = {id(g) for g in I.last_uncertified}
        uncertified.update(skipped)
        certified.update(id(g) for g in new if id(g) not in skipped)
        if any(nbad for _, _, nbad in I.last_certified_search):
            deepenings.append((name, k, I.last_certified_search))
        # the certified ones in the order the scratch accepted them, so that B keeps the
        # same (smallest) representatives; the others are redundant by construction
        B.offer_all(sorted((g for g in new if id(g) not in skipped),
                           key=lambda g: (g.order, g.z_degree, len(g))))
        if B.dim(k) > B.target(k):
            raise RuntimeError(
                f"{B.dim(k)} C(z)-independent certified annihilators of order <= {k}, "
                f"but Theorem 'cz' allows {B.target(k)}: its hypotheses fail for this "
                f"input (is the polytope favorable, and is z = 0 a MUM point?)")
        return new

    capped, last_fit3 = None, None     # last_fit3: the last rung an order-3 search fits on

    def unknowns(k, zset):
        if getattr(zset, "low", None):            # r3.10m.1: a GradedSet rung (mixed order)
            return ansatz_size(h, k, zset)
        return len(zset) * comb(k + h, h)

    # everything before the ladder: CYTools (polytope, triangulation, Mori cone, kappa),
    # the MUM chart, the period object and the GKZ seeds -- recorded separately, since in
    # the r3.5 h11 = 5 pass it was 39% of the solve time, almost all of it the enumeration
    # of every MUM chart (mum_bases before 2026-10-31; 99% of the slowest such solves)
    t_ladder0 = _time.perf_counter()
    setup_seconds = t_ladder0 - t_start
    hop_armed = chart_hop is not None and dense is None and rungs is None
    hop_base = ("Mori", "+ Markov", "+ Graver") if chart_hop == "graver" else ("Mori", "+ Markov")

    def chart_hop_now(at):
        """The chart hop: the census chart in which the operators found so far are smallest,
        and the rest of the search there (a second solve, with them as known operators); None
        when this chart is the smallest, and the search goes on here."""
        from toricpf.ideal import (MIN_DEGREE_LIMIT, chart_hop_choice, kappa_change_chart,
                                   mum_bases)
        t_h = _time.perf_counter()
        found = [g for g in B.ops if origin.get(id(g)) != "GKZ seed"]
        if not found:
            return None
        bases = mum_bases(setup["charges_input"], mori_rays, negative=negative,
                          limit=MIN_DEGREE_LIMIT)
        k_new, here, scores = chart_hop_choice(found, Q_mum, bases, negative)
        if k_new is None:
            if verbose:
                print(f"  chart hop before '{at}': the {len(found)} operators found so far are "
                      f"smallest in this chart (largest z-degree {here[0]}, total {here[1]}; "
                      f"{len(bases)} census charts compared) -- the search goes on here")
            return None
        L_new = [tuple(int(x) for x in r) for r in bases[k_new][1]]
        N = chart_change_matrix(Q_mum, L_new)
        moved = [(g.change_chart(N).strip_content(), f"{origin.get(id(g)) or '?'} (before the hop)")
                 for g in found]
        if verbose:
            print(f"  chart hop before '{at}': the {len(found)} operators found so far have largest "
                  f"z-degree {here[0]} and total {here[1]} here, {scores[k_new][0]} and "
                  f"{scores[k_new][1]} in census chart {k_new} of {len(bases)} (support rays "
                  f"{here[2]} -> {scores[k_new][2]}): the search goes on there, with them as "
                  f"known operators")
        # the first chart's search state can be large (incremental elimination, the gauge
        # tables): freed first -- only the C(z)-counts at the end use this ideal again
        I.__dict__.pop("_mm_incremental", None)
        I.__dict__.pop("_mm_rung_sizes", None)
        for cache in ("_tables", "_thetamul"):
            if hasattr(getattr(I, cache, None), "clear"):
                getattr(I, cache).clear()
        t_choice = _time.perf_counter() - t_h
        kw = {key: v for key, v in _call.items()
              if key not in ("points", "cy", "charges", "mori_rays", "basis", "mum_chart",
                             "chart_hop", "known_ops", "kappa", "cap", "backend_options")}
        kw.update(_call.get("backend_options") or {})
        J = solve(charges=L_new, mori_rays=mori_rays, known_ops=moved,
                  kappa=None if kappa is None else kappa_change_chart(kappa, N), **kw)
        cz2 = J.setup["cz"]
        info = {"method": "hop", "stage": chart_hop, "at_rung": at,
                "from": setup.get("chart_choice") or {"method": mum_chart, "index": basis},
                "first_charges": [[int(x) for x in r] for r in Q_mum],
                "index": k_new, "considered": len(bases), "moved": len(moved),
                "degrees_before": list(here), "degrees_after": list(scores[k_new]),
                "seconds_before": round(t_h - t_start, 2), "seconds_choice": round(t_choice, 2),
                "ladder_before": [{"rung": e["rung"], "monomials": e["monomials"],
                                   "seconds": round(e["seconds"], 2), "basis": e["basis"],
                                   "dims": {str(kk): [int(x) for x in v] for kk, v in e["dims"].items()}}
                                  for e in log]}
        # the basis moved back into the first chart: its fingerprint there can be compared with
        # a run that stayed (CzBasis.fingerprint is taken at a point of one chart)
        try:
            back = chart_change_matrix(L_new, Q_mum)
            B0 = CzBasis(I, kmax=kmax, seed=cz_seed)
            for g in sorted((g for g in cz2["unreduced_basis"] if g.order <= kmax),
                            key=lambda g: (g.order, g.z_degree, len(g))):
                B0.offer(g.change_chart(back).strip_content())
            info["fingerprint_first_chart"] = B0.fingerprint()
        except Exception as e:                               # noqa: BLE001 -- recorded
            info["fingerprint_first_chart"] = None
            info["fingerprint_error"] = f"{type(e).__name__}: {e}"[:200]
        J.setup["chart_choice"] = info
        cz2["setup_seconds"] = setup_seconds + float(cz2.get("setup_seconds") or 0)
        cz2["ladder_seconds"] = (t_h - t_ladder0) + float(cz2.get("ladder_seconds") or 0)
        cz2["seconds"] = _time.perf_counter() - t_start
        if verbose:
            print(f"  (chart hop: {info['seconds_before']:.1f}s in the first chart, "
                  f"{cz2['seconds']:.1f}s in all; fingerprint in the first chart "
                  f"{info['fingerprint_first_chart']})")
        return J

    for name, zset in ladder():
        if hop_armed and not name.startswith(hop_base):
            hop_armed = False
            if not all(B.filled(k) for k in orders):
                J = chart_hop_now(name)
                if J is not None:
                    return J
        # r3.10b, read by incremental elimination: this rung's monomials and the next one's
        # when the ladder knows them (the fixed ladder's Graver levels), else None
        I.__dict__["_mm_rung_sizes"] = (len(zset), ladder_hint.pop("next", None))
        if last_zset is not None and zset == last_zset:
            # the same monomials as the rung before (a box inside the Graver square, say):
            # the search would be the same, so it is not repeated
            skipped.append(name)
            if verbose:
                print(f"  ansatz {name:18s} ({len(zset):3d} monomials): adds nothing, skipped")
            continue
        if not B.filled(2):
            handed = ask_handover(2, name, zset)
            if handed is not None:
                break
        last_zset = zset
        if unknowns(3, zset) <= max_unknowns:
            last_fit3 = zset
        t0 = _time.perf_counter()
        searched = []
        # r3.10k: the rung of 4ti2's whole Graver basis -- whether it adds a C(z)-direction
        # (lattice_base="auto" reads that) and, with graver_whole_order3 under goal="proof",
        # its order-3 search while order 2 is short (c)
        is_whole = name.startswith("+ Graver (whole")
        whole_o3 = is_whole and graver_whole_order3 and goal == "proof"
        dims_before = {k: B.dim(k) for k in orders}
        for k in orders:
            if B.filled(k):
                continue
            if k == 3 and B.filled(2):
                handed = ask_handover(3, name, zset)
                if handed is not None:
                    break
            if unknowns(k, zset) > max_unknowns:
                if whole_o3 and searched:
                    # (c)'s order 3 past the cap: not searched, and the ladder goes on
                    setup["graver_whole_info"]["order3"] = (f"skipped: {unknowns(k, zset)} "
                                                            f"unknowns")
                    break
                # the search would exceed the cap, and later rungs only grow: the ladder
                # ends here (after the rank check below, in case this rung filled order 2)
                capped = {"rung": name, "order": k, "unknowns": unknowns(k, zset),
                          "max_unknowns": max_unknowns}
                break
            search_into_basis(k, zset, name)
            searched.append(k)
            if whole_o3 and k == 2 and not B.filled(2):
                continue                  # (c): order 3 on the whole rung, order 2 short
            if not B.filled(k):
                break                     # higher orders wait until this one is filled
        if is_whole:
            info = setup["graver_whole_info"]
            grew = {k: [dims_before[k], B.dim(k)] for k in orders if B.dim(k) > dims_before[k]}
            setup["whole_found"] = bool(grew)
            info["found"] = {str(k): v for k, v in grew.items()}
            info["searched_orders"] = list(searched)
            if whole_o3 and "order3" not in info:
                info["order3"] = "searched" if 3 in searched else "not needed"
        if h >= 2 and B.filled(2) and c3 is None:
            c3 = B.target(3) - B.dim_F1(3)
        done = all(B.filled(k) for k in orders)
        just_proven = False
        if done:
            check_dims(f"the basis after '{name}'")
            route = "filtration"
        elif _rank_check_due(h, B, proven_rung):
            # the rank route: the bound may close although S_3 is short (Theorem 'rank'),
            # or although S_2 is short once S_3 is filled (r3.10g) -- then the basis spans
            # I_<=3 over C(z), and the ideal is generated in orders <= 3 (Corollary 'cz'),
            # so the bound is 2h+2 at K = 3.  With goal="proof" that ends the ladder; with
            # goal="basis" the proof is recorded and the ladder goes on until the filtration
            # is filled or it runs out
            bound = check_rank(I.holonomic_rank_bound(K_max=K_max, ops=B.ops + high_seeds)[0],
                               f"the basis and the GKZ seeds after '{name}'")
            if bound is not None and bound <= two_h2:
                route, proven_rung = "rank", name
                done = goal == "proof"
                just_proven = True
        rung_line(name, zset, searched, t0, capped)
        if just_proven and verbose:
            print(f"  proven on '{name}' by the rank bound ({bound} = 2h+2)"
                  + ("" if done else "; the ladder goes on for the filtered basis"))
        ckpt(name)
        if capped:
            if verbose:
                print(f"  the ladder stops: order {capped['order']} on '{name}' would have "
                      f"{capped['unknowns']} unknowns > max_unknowns = {max_unknowns}")
        if done or capped or handed is not None:
            break
    ladder_seconds = _time.perf_counter() - t_ladder0   # the rungs (not the escalation below)
    I.__dict__.pop("_mm_rung_sizes", None)

    last_resort_used = None
    if route is None and last_fit3 is not None and h >= 2 and not B.filled(2):
        # Order 2 was not filled by any rung, but cancellation among order-3 multiples
        # can still supply it (the rank route; the h11 = 4 model of the development note
        # closes here with 3 of 6 order-2 generators, the other three of z-degree > 5).
        # On the last rung an order-3 search fits on under the cap.  It is the most
        # expensive step of the ladder, and with goal="basis" a proof it yields is short
        # by construction (order 2 is not filled), so by default it runs only when the
        # proof alone is wanted (last_resort="auto"); "always" / "never" override.
        if last_resort == "always" or (last_resort == "auto" and goal == "proof"):
            last_resort_used = "run"
            t0 = _time.perf_counter()
            search_into_basis(3, last_fit3, "last resort")
            bound = check_rank(I.holonomic_rank_bound(K_max=K_max, ops=B.ops + high_seeds)[0],
                               "the basis and the GKZ seeds after the last resort")
            if bound is not None and bound <= two_h2:
                route = "rank"
            rung_line("order 3 on the last rung", last_fit3, [3], t0)
            if route == "rank" and verbose:
                print(f"  proven on 'order 3 on the last rung' by the rank bound ({bound} = 2h+2)")
            ckpt("order 3 on the last rung")
        else:
            last_resort_used = "skipped"
            if verbose:
                print(f"  order 2 is short (S_2 {B.dim(2)}/{B.target(2)}) and the ladder ran out: "
                      f"the order-3 escalation on the last rung is skipped (last_resort="
                      f"{last_resort!r}, goal={goal!r}); a wider ansatz (box_max, "
                      f"lattice_powers) or last_resort='always' would go on")

    # ---- known_certify="proof": a proof is claimed, so the known operators in the basis
    # are certified now (a failure: no proof, the operator under not_certified); those
    # outside the basis are not needed by it and stay uncertified
    if route is not None and known_pending:
        for g in B.ops:
            if id(g) in known_pending:
                known_pending.discard(id(g))
                if I.certify(g).ok:
                    certified.add(id(g))
                    uncertified.discard(id(g))
                else:
                    known_failed.append(g)
        ckpt("the known operators' certificates")       # r3.11.76: now the route can be stated
    if route is not None and deferred_trips and not known_failed:
        raise RuntimeError(f"{deferred_trips[0]} (found while known operators awaited their "
                           f"certificates, which then all passed)")

    # ---- optional: keep searching with boxes after the proof, to fill the short orders
    if route is not None and fill_box and not all(B.filled(k) for k in orders):
        cum = last_zset if isinstance(last_zset, frozenset) else frozenset()
        for D in range(1, fill_box + 1):
            zset = box_monomials(h, D, cum)
            if zset == cum:
                continue
            cum = zset
            t0, searched = _time.perf_counter(), []
            if any(not B.filled(k) and unknowns(k, zset) > max_unknowns for k in orders):
                if verbose:
                    print(f"  fill_box stops at |a| <= {D}: more than {max_unknowns} unknowns")
                break
            for k in orders:
                if not B.filled(k):
                    search_into_basis(k, zset, f"fill box {D}")
                    searched.append(k)
            rung_line(f"fill: box |a| <= {D}", zset, searched, t0)
            if all(B.filled(k) for k in orders):
                break

    if h >= 2 and B.filled(2) and c3 is None:          # e.g. filled by fill_box
        c3 = B.target(3) - B.dim_F1(3)

    # ---- the final basis: simplest first, among ALL certified generators.  The ladder's
    # basis was built in discovery order, which can keep an element that later ones make
    # redundant -- e.g. an order-3 GKZ seed offered before the order-2 operators whose
    # theta-multiples span it (c_3 = 0) -- and keeps whichever of two equivalent operators
    # came first, not the simpler.  Re-offering everything certified, by (order, z-degree,
    # number of terms), fixes both; the spans can only grow, so the proof carries over,
    # and the rank route is re-checked anyway.
    if route is not None:
        pool = [g for g in I._gens if g.order <= kmax and id(g) in certified]
        B2 = CzBasis(I, kmax=kmax, seed=cz_seed)
        for g in sorted(pool, key=lambda g: (g.order, g.z_degree, len(g))):
            B2.offer(g)
        if all(B2.dim(k) >= B.dim(k) for k in orders):
            if route == "rank":
                b2 = _rank_tripwire(I.holonomic_rank_bound(K_max=K_max, ops=B2.ops + high_seeds)[0],
                                    h, "the final basis and the GKZ seeds")
                if b2 is not None and b2 <= two_h2:
                    B, bound = B2, b2
            else:
                B = B2

    # ---- the Macaulay step: generators of I_PF ∩ F_k that the ladder did not reach
    # (macaulay_step below; exhibit_filtered_basis runs it on a solved ideal afterwards)
    macaulay_log = None
    if (route is not None and not known_failed and macaulay_level(macaulay)
            and not all(B.filled(k) for k in orders)):
        B, bound2, c3_m, macaulay_log = macaulay_step(
            I, B, high_seeds, level=macaulay_level(macaulay), kmax=kmax, K_max=K_max,
            macaulay_K=macaulay_K, macaulay_zdeg=macaulay_zdeg, macaulay_max=macaulay_max,
            macaulay_degree=macaulay_degree, certified=certified, verbose=verbose)
        if bound2 is not None:
            bound = bound2
        if c3 is None:
            c3 = c3_m
        for g in (macaulay_log or {}).get("added") or ():
            origin[id(g)] = "macaulay"
            origin_val[g] = "macaulay"

    # ---- which GKZ seeds of order > kmax the proof still needs.  The rank route proved
    # D.(B ∪ G_high) = I_PF (Theorem 'rank' on B.ops + high_seeds).  That does not by
    # itself make the seeds redundant: B may fail to generate a low-order direction that
    # a seed supplies.  So the bound is recomputed on B alone; if it closes, B generates
    # I_PF and the seeds are dropped, otherwise the seeds the bound cannot spare (greedy,
    # one rank bound each) are returned as part of the generating set.  In the filtration
    # route Corollary 'cz' proves generation from B alone and the seeds never enter.
    seeds_needed = []
    if route == "rank" and high_seeds:
        b_alone = check_rank(I.holonomic_rank_bound(K_max=K_max, ops=B.ops)[0],
                             "the final basis without the seeds")
        if b_alone is not None and b_alone <= two_h2:
            bound = b_alone
        else:
            seeds_needed = list(high_seeds)
            for g in list(high_seeds):
                trial = [s for s in seeds_needed if s is not g]
                b_t = check_rank(I.holonomic_rank_bound(K_max=K_max, ops=B.ops + trial)[0],
                                 "the final basis and some of the seeds")
                if b_t is not None and b_t <= two_h2:
                    seeds_needed, bound = trial, b_t

    # ---- the proof, on the generating set returned
    proof_ops = B.ops + seeds_needed
    bad = []
    for g in proof_ops:
        if id(g) in certified:
            continue
        if any(g is f for f in known_failed):
            bad.append(g)
            continue
        if id(g) in known_pending:
            if route is None:
                continue                   # known_certify="proof": nothing is claimed
            known_pending.discard(id(g))
        cert = I.certify(g)
        if not cert.ok:
            bad.append(g)
    confirm_mismatch = None
    if route is not None:
        check_dims("the final basis")
    if route == "filtration" and rank_certificate and h >= 2 and not bad:
        # (r3.11.76: not on a basis with an operator that failed its certificate -- no proof
        # stands there, and the bound on it says nothing)
        bound = check_rank(I.holonomic_rank_bound(K_max=K_max, ops=B.ops)[0],
                           "the filled filtration")
        if bound != two_h2:
            # By Corollary 'cz' a filled filtration generates I_PF, and the rank bound on
            # it closes at K = 3; a bound above 2h+2 (or None: every symbol vanishing at
            # the point) at the random point is either a point where the symbol ranks drop
            # (probability O(deg/p)) or a bug.  The proof stands on the counts; the
            # mismatch is recorded and warned about so that a scan shows it.  A bound below
            # 2h+2 cannot be a bad point: it stopped the solve above (r3.11.76).
            confirm_mismatch = bound
            warnings.warn(f"the rank certificate on the filled filtration gave {bound}, not "
                          f"2h+2 = {two_h2}, at the random point: a point where the symbol "
                          f"ranks drop, or a bug -- rerun to check (the filtration proof "
                          f"stands on the counts)", RuntimeWarning, stacklevel=2)
    complete = route is not None and not bad
    basis_ops = list(B.ops)
    reduced = I.reduce_presentation(basis_ops) if (reduce and basis_ops) else basis_ops
    # the seeds are GKZ box operators: left as they are, after the C(z)-basis of order <= kmax
    basis_ops = basis_ops + seeds_needed
    reduced = list(reduced) + seeds_needed
    c3_kappa = None
    if kappa is not None and h >= 2:
        try:
            c3_kappa = c3_from_kappa(kappa, h)["c3(kappa)"]
        except Exception:                        # noqa: BLE001 -- a degenerate kappa, say
            c3_kappa = None
    # 1.0.0rc1 (Reviewer C): two inputs of the proof, tested and kept with the result -- the
    # conciseness of kappa (Lemma 'the indicial ideal'; None without kappa) and condition (*)
    # of Theorem 'the interior identity in a nef chart' in the chart of the result, from its
    # charges alone (not from the Mori cone CYTools returned)
    kappa_concise = None
    if kappa is not None:
        try:
            kappa_concise = kappa_is_concise(kappa, h)
        except Exception:                        # noqa: BLE001 -- a malformed kappa
            kappa_concise = None
    try:
        star = star_condition(I.setup["charges"], I.negative)
    except Exception:                            # noqa: BLE001 -- reported as unknown
        star = None
    cz = {"complete": complete, "route": route, "rank_bound": bound, "goal": goal,
          "filled": all(B.filled(k) for k in orders),
          "closing_rung": log[-1]["rung"] if log else None, "proven_rung": proven_rung,
          "basis": reduced, "unreduced_basis": basis_ops, "seeds_needed": seeds_needed,
          "capped": capped, "c3_kappa": c3_kappa, "kappa_concise": kappa_concise, "star": star,
          "handover": handed,
          "ladder_order": ladder_order, "skipped_rungs": skipped, "last_resort": last_resort_used,
          "certify": certify, "n_certified": len(certified), "n_uncertified": len(uncertified),
          "known_uncertified": len(known_pending),
          "confirm_mismatch": confirm_mismatch, "cz_seed": cz_seed,
          # the rung each operator of the (unreduced) basis was found on: the exact test of
          # which lattice power the class needed -- the reduced presentation below can
          # leave the rung's monomial set, since Reduce divides by coordinates
          "found_on": [origin.get(id(g)) or origin_val.get(g, "?") for g in B.ops],
          # canonical for the C(z)-span of the basis (the ideal, when complete): two runs of
          # one class must agree on it whatever their presentations (CzBasis.fingerprint)
          "fingerprint": B.fingerprint(),
          "dims": {k: (B.dim(k), B.target(k)) for k in orders}, "c3": c3,
          "not_certified": bad, "deepenings": deepenings, "macaulay": macaulay_log,
          "setup_seconds": setup_seconds, "ladder_seconds": ladder_seconds,
          # the parameters this solve actually ran with, defaults resolved: a scan record
          # that says lattice=None means whatever solve's default was in that revision
          # ((markov,2),(graver,2) in r3.5, + (graver,3) in r3.6), so it is written out here
          "params": {"lattice_powers": [list(p) for p in (lattice_powers or ())],
                     "lattice_step": lattice_step, "lattice_dmax": lattice_dmax,
                     "lattice_max": lattice_max,
                     "box_max": box_max, "grow": grow, "ladder_order": ladder_order,
                     "ladder_growth": ladder_growth, "lattice_growth": lattice_growth,
                     "graver_order": graver_order, "graver_source": graver_source,
                     "graver_radius": graver_radius, "graver_whole": graver_whole,
                     "lattice_base": lattice_base, "graver_whole_order3": graver_whole_order3,
                     "goal": goal, "certify": certify,
                     "last_resort": last_resort, "cz_seed": cz_seed,
                     "max_unknowns": max_unknowns, "chart": chart, "method": method,
                     "rank_certificate": rank_certificate,
                     "macaulay": macaulay, "K_max": K_max, "basis": basis, "cap": cap,
                     "mum_chart": mum_chart, "novelty_first": nf_asked,
                     "chart_fallback": chart_fallback, "census_max_points": census_max_points,
                     "census_max_nodes": census_max_nodes,
                     "rungs": (None if rungs is None else
                               len(rungs) if hasattr(rungs, "__len__") else "given")},
          # r3.10k: what the rung of 4ti2's whole Graver basis did, and the graver powers' base
          "graver_whole": (None if graver_whole == "off" and lattice_base == "box" else
                           dict(setup.get("graver_whole_info") or
                                {"mode": graver_whole,
                                 "outcome": "off" if graver_whole == "off" else "not reached"},
                                lattice_base=setup.get("lattice_base_used"))),
          "seconds": _time.perf_counter() - t_start}
    if (initial_forms or diagnostics) and uncertified:
        # The C[z] steps (saturate, complete_initial_forms, report) work on every
        # generator, so the operators the lazy mode left uncertified are certified now; a
        # failure (a p^-1 event per row with identity rows) drops the operator, and the
        # Hilbert function then rests on proven annihilators only.  The C(z) answer above
        # never used them.
        dropped = 0
        for i in range(len(I._gens) - 1, -1, -1):
            g = I._gens[i]
            if id(g) in uncertified and id(g) not in certified:
                if I.certify(g).ok:
                    certified.add(id(g))
                else:
                    I.remove(i)
                    dropped += 1
        cz["dropped_uncertified"] = dropped
        if verbose:
            print(f"  {len(uncertified) - dropped} generators the search left uncertified are "
                  f"certified for the C[z] steps" + (f"; {dropped} FAILED and were dropped" if dropped else ""))
    nf_dropped = 0
    if nf_asked:
        # the generators kept modulo p1 p2 only leave the ideal: every one it keeps is exact
        nf = {"on": nf_off is None, "off_because": nf_off}
        if nf_off is None:
            from toricpf import multimodular as _mm
            nf_dropped = _mm.drop_residues(I)
            I.mm.novelty_first = False      # searches on the returned ideal are exact again
            T = I.mm.total
            nf.update(residue_generators_dropped=nf_dropped,
                      **{k.replace(" ", "_"): T.get(k, 0) for k in
                         ("nf null spaces", "nf residue rows", "nf rows made exact",
                          "nf exact seconds")})
        cz["novelty_first"] = nf
    I._cz_cache = (tuple(id(g) for g in I._gens), basis_ops, reduced, complete)
    I.setup["ladder"] = log
    I.setup["cz"] = cz

    # ---- back to the MUM chart when the search ran elsewhere
    if dense is not None:
        J = I.change_chart(Q_mum, period_class=None if negative == (0,) else period_class)
        J.setup = dict(I.setup, dense_ideal=I, computed_in=Q_run, charges=Q_mum)
        N = chart_change_matrix(Q_run, Q_mum)
        moved = [g.change_chart(N).strip_content().normalized() for g in reduced]
        cz_m = dict(cz, basis=moved,
                    unreduced_basis=[g.change_chart(N).strip_content().normalized() for g in basis_ops],
                    seeds_needed=[g.change_chart(N).strip_content().normalized() for g in seeds_needed])
        J._cz_cache = (tuple(id(g) for g in J._gens), cz_m["unreduced_basis"], moved, complete)
        J.setup["cz"] = cz_m
        if kappa is not None:
            J.setup["kappa"] = kappa
        result = J
    else:
        result = I

    if verbose:
        orders_b = sorted(g.order for g in result.setup["cz"]["basis"])
        if complete:
            why = ("the filtration is filled (Corollary 'cz')" if route == "filtration"
                   else "the rank bound reaches 2h+2 (Theorem 'rank')")
            conf = (f"; rank certificate {bound} = 2h+2" if (route == "filtration" and bound == two_h2)
                    else (f"; rank certificate {bound} -- NOT 2h+2 = {two_h2} at the random point "
                          f"(a point where the symbol ranks drop, or a bug: rerun to check)"
                          if route == "filtration" and rank_certificate and h >= 2 else ""))
            where = (f" on '{cz['closing_rung']}'" if cz["closing_rung"] else "")
            if proven_rung and route == "filtration" and proven_rung != cz["closing_rung"]:
                where += f" (rank route closed on '{proven_rung}')"
            seeds_line = (f"; the {len(seeds_needed)} GKZ seed(s) of order "
                          f"{sorted(g.order for g in seeds_needed)} are part of the generating set "
                          f"(the bound does not close without them)" if seeds_needed else "")
            kap_line = ""
            if c3_kappa is not None and c3 is not None:
                kap_line = (f"; c_3 = {c3} = c_3(kappa)" if c3 == c3_kappa else
                            f"; c_3 = {c3} < c_3(kappa) = {c3_kappa}" if c3 < c3_kappa else
                            f"; c_3 = {c3} > c_3(kappa) = {c3_kappa}: BOUND VIOLATED (wrong kappa or chart?)")
            print(f"PROVEN over C(z): {len(reduced)} operators, orders {orders_b}, generate "
                  f"I_PF -- {why}{where}, all {len(proof_ops)} certified{conf}{seeds_line}{kap_line}")
        else:
            why = ("some fail certification" if bad else
                   f"the ladder stopped at max_unknowns = {max_unknowns} (order {capped['order']} on "
                   f"'{capped['rung']}': {capped['unknowns']} unknowns; rerun with a larger cap)"
                   if capped else "the ladder ran out"
                   + (" (order-3 escalation skipped)" if last_resort_used == "skipped" else ""))
            dims_b = ", ".join(f"S_{k} {B.dim(k)}/{B.target(k)}" for k in orders)
            print(f"NOT proven: basis {len(reduced)} operators, orders {orders_b}; {why}; {dims_b}")
        if dense is not None:
            print(f"  (computed in the dense chart and transported to the MUM chart; z-degrees "
                  f"there {sorted(g.z_degree for g in result.setup['cz']['basis'])})")
        nf_note = (f", {nf_dropped} of them kept modulo two primes only and dropped "
                   f"(novelty-first)" if nf_dropped else "")
        print(f"  ({len(I) + nf_dropped} polynomial generators were found along the way{nf_note}; "
              f"{_time.perf_counter() - t_start:.1f}s, of which setup {setup_seconds:.1f}s "
              f"and the ladder {ladder_seconds:.1f}s)")

    if initial_forms:
        # Over C[z] only: complete the initial forms at z = 0 (can need order 4 or 5).
        if dense is not None:
            result.saturate(verbose=verbose)
        res = result.complete_initial_forms(max_order=(max_order or kmax) + 2, verbose=verbose)
        result.setup["completion"] = res
        if verbose and res["log"]:
            print(f"  initial forms: Hilbert {res['hilbert']}"
                  f"{' = (1,h,h,1,0)' if res['complete'] else ' -- not closed'}")
    if verbose and (initial_forms or diagnostics):
        result.report(kappa=result.setup.get("kappa"))
    # incremental elimination (r3.10): the echelon forms kept between rungs go with the ladder
    for J in (I, result):
        J.__dict__.pop("_mm_incremental", None)
        J.__dict__.pop("_mm_rung_sizes", None)
    return result


if __name__ == "__main__":
    # a fast self-test: the three cases that need no CYTools and no large search
    from toricpf.examples import EXAMPLES, operators

    print("=" * 78, "\n(1) P(1,1,2,2,2)[8]: solve() from charge data\n")
    solve(charges=[[-4, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, -2]],
          mori_rays=[[-4, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, -2]])

    print("=" * 78, "\n(2) (P^1)^4[2,2,2,2]: the published four-moduli model\n")
    Q = [tuple([-2] + [1 if j // 2 == a else 0 for j in range(8)]) for a in range(4)]
    solve(charges=Q, mori_rays=Q, box_max=1)

    print("=" * 78, "\n(3) X_30: eleven operators of an earlier run, LLL chart -> MUM chart\n")
    ex = EXAMPLES["X30"]
    run_from_operators(ex["charges"], operators("X30"), ex["mum_charges"], kappa=ex["kappa"])

    # with CYTools, the one-liners are:
    #   solve(points=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,1,2],[-2,-2,-3,-2]])   # five-ray
    #   from_cytools(cy, chart="dense", dense_zdeg=4)                            # thin support
