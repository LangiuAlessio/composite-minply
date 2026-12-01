"""The verification layer as a COMPONENT: a deterministic screen on a delivered design.

Why it exists (2026-08-26). The manuscript states that «every design an optimiser returns is
screened by a deterministic rule layer against physical invariants before it is accepted» and that
the outcome is «a deterministic verdict (ok, suspect or rejected)». Until today **that layer did not
exist**: the checks lived scattered inside `optimise_case_ga`, `exp13`, `exp15` and `exp18`, and
were applied by hand to the delivered designs. For a paper whose declared contribution number two
is precisely this layer, it was the worst possible gap between what the text states and what the
code contains: a reader who opens the bundle looks for this file first.

The checks are **not rewritten here**: they are the same ones, moved, so that the campaign and the screen
use a single piece of code and not two copies free to diverge.

FOUR CHECKS FOR FIVE FAILURE MODES, and the fifth is not an omission:

  1. weak-material chop           -> LAYUP RESPONSE: two laminates that the chop makes
                                     indistinguishable ([0]_n versus [90]_n) must give
                                     DIFFERENT factors. If they coincide, the model is no longer seeing
                                     the laminate.
  2. spurious eigenvalue in the   -> SCALE INVARIANT: BLF x |F| does not depend on the reference
     under-resolved solid            load. If it disperses, the number is not the eigenvalue of the
                                     posed problem.
  4. second mode instead of the   -> the SAME scale invariant: when the solver changes mode,
     first                           BLF x |F| jumps abruptly.
  5. the .frd reader silently     -> COVERAGE: the records read must be as many as the expected nodes.
     drops records                   Implemented inside `interlaminar._parse_stress_grid`, which
                                     raises; here it is exposed as a check in its own right.

  3. free-edge singularity        -> **it is NOT a check that fires**, and rightly so: it is the
                                     reason why the delamination criterion is averaged over a band instead of
                                     pointwise. It is recorded in the verdict as `by_construction`, because a layer that
                                     declared five detectors out of five would lie about one.

COST. The scale invariant requires TWO buckling solves per design instead of one: the screen is
more expensive than an evaluation, and that is why it runs on the delivered designs and not inside the search
loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

#: Thresholds of the checks. They are deliberately wide: they must separate a fault from a result,
#: not measure an accuracy. The dispersion of the invariant measured on the validated shell is
#: 9e-5 %, that on the pathological crop 9e4 %: between the two there is room for eight orders of magnitude.
INVARIANT_TOL_PCT = 1.0      # beyond 1% the factor is no longer the same eigenvalue

#: Minimum separation between two layups that the chop would make indistinguishable.
#: ⚠️ CALIBRATED BY MEASUREMENT, not chosen by eye, and the first version was wrong: it was 1.0 and
#: did NOT bite, because the two values with the chop ([0]_24+36weak = 0.95, [90]_24+36weak = 0.99, exp15)
#: already differ by 4%, i.e. they passed. Measured on 2026-08-26 on the axial case, the two TRUE laminates
#: at 24 plies: [0]_24 = 0.7401 and [90]_24 = 1.1527, which differ by **35.8%**. Between the 4% of the fault and the
#: 35.8% of the healthy case there is a factor of nine, and the threshold sits in between with margin on both sides.
#: NB: the separation depends on the load case — under pure shear two layups can be closer
#: together. For a different case, re-measure and pass `tol_pct`, do not keep this number on faith.
LAYUP_TOL_PCT = 15.0
LAYUP_CALIBRAZIONE = {"case": "c1_axial", "N": 24, "healthy_pct": 35.8, "with_chop_pct": 4.0}


@dataclass
class Verdict:
    """The outcome of the screen. `outcome` in {ok, suspect, rejected}."""
    outcome: str
    reasons: list = field(default_factory=list)
    measurements: dict = field(default_factory=dict)
    by_construction: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.outcome == "ok"

    def as_dict(self) -> dict:
        return asdict(self)


def _peggiore(a: str, b: str) -> str:
    ordine = {"ok": 0, "suspect": 1, "rejected": 2}
    return a if ordine[a] >= ordine[b] else b


def check_layup_response(bf_a: float, bf_b: float, tol_pct: float = LAYUP_TOL_PCT) -> tuple:
    """Check 1. Two laminates that the chop would make identical must give WELL different factors.

    Returns (outcome, measurement). It does not decide which one is "right": it decides whether the model is still
    looking at the laminate. The threshold is calibrated (see LAYUP_CALIBRAZIONE): with the chop both
    factors collapse towards ~1 and differ by a few percentage points, without the chop they differ
    by tens.
    """
    if bf_a <= 0 or bf_b <= 0:
        return "rejected", {"delta_pct": None, "note": "a non-positive factor: solve failed"}
    delta = abs(bf_a - bf_b) / max(abs(bf_a), abs(bf_b)) * 100
    esito = "ok" if delta > tol_pct else "rejected"
    return esito, {"bf_a": bf_a, "bf_b": bf_b, "delta_pct": round(delta, 4)}


def check_scale_invariant(pairs, tol_pct: float = INVARIANT_TOL_PCT) -> tuple:
    """Checks 2 and 4. `pairs` = [(reference_load, BLF), ...], at least two.

    The linear buckling eigenvalue scales as 1/|F|, so BLF x |F| is invariant. If it disperses,
    either the number is not the eigenvalue of the posed problem (spurious local mode), or the solver
    returned a different mode: these are failure modes 2 and 4, and the check is the same.
    """
    if len(pairs) < 2:
        return "suspect", {"note": "fewer than two points: the invariant cannot be checked"}
    prodotti = [abs(f) * abs(blf) for f, blf in pairs]
    if any(p <= 0 for p in prodotti):
        return "rejected", {"prodotti": prodotti, "note": "non-positive product: solve failed"}
    lo, hi = min(prodotti), max(prodotti)
    disp = (hi - lo) / lo * 100
    esito = "ok" if disp <= tol_pct else "rejected"
    # The keys `prodotti` / `dispersione_pct` are kept as published: they are stored in
    # solids/revision_2026-11/repeated_runs/feasibility_B.jsonl.
    return esito, {"prodotti": [round(p, 6) for p in prodotti],
                   "dispersione_pct": round(disp, 6)}


def check_coverage(letti: int, attesi: int) -> tuple:
    """Check 5. The reader must fill every node of the grid it declares.

    This is the check that on 26/08 discovered a stress field filled to 15.9%, with the rest at
    zero: a zero is a legitimate stress, so the absence is not visible on the value. It is visible on the
    COUNT, and that is why this check exists in this form.
    """
    if attesi <= 0:
        return "suspect", {"note": "no expected nodes: there is nothing to check"}
    frazione = letti / attesi
    esito = "ok" if letti == attesi else "rejected"
    return esito, {"read": letti, "expected": attesi, "fraction": round(frazione, 6)}


def check_constraints(metriche: dict, limiti: dict) -> tuple:
    """The gate on the physical constraints, which is the other half of the layer.

    ⚠️ A constraint that is NOT VERIFIED is not a satisfied constraint: if a measurement is missing, the outcome is
    `suspect`, never `ok`. This is exactly the trap of the axial case of the campaign, where a design
    reached the buckling target while the frequency had not been looked at.
    """
    motivi, esito = [], "ok"
    for nome, limite in limiti.items():
        valore = metriche.get(nome)
        if valore is None or (isinstance(valore, float) and math.isnan(valore)):
            esito = _peggiore(esito, "suspect")
            motivi.append(f"{nome}: not verified")
            continue
        verso = limite.get("direction", "max")
        soglia = limite["threshold"]
        viola = valore > soglia if verso == "max" else valore < soglia
        if viola:
            esito = _peggiore(esito, "rejected")
            motivi.append(f"{nome}: {valore:g} violates the limit ({verso} {soglia:g})")
    return esito, motivi


def screen(*, layup_pair=None, scale_pairs=None, coverage=None,
           metriche=None, limiti=None) -> Verdict:
    """The complete screen. Every missing argument is a check NOT run, and this shows.

    A check that was not run does not raise the verdict to `rejected`, but it keeps it away from `ok`: the
    verdict says what was looked at, not only what passed. A layer that returned `ok`
    for a design on which nothing was run would be worse than no layer.
    """
    v = Verdict(outcome="ok", by_construction=[
        "free-edge singularity: the delamination criterion is averaged over a band, not "
        "pointwise; it is not a runtime detector but a choice of criterion"])

    if layup_pair is not None:
        e, m = check_layup_response(*layup_pair)
        v.measurements["layup_response"] = m
        v.outcome = _peggiore(v.outcome, e)
        if e != "ok":
            v.reasons.append("layup response absent: factor independent of the laminate "
                            "(weak-material chop)")
    else:
        v.outcome = _peggiore(v.outcome, "suspect")
        v.reasons.append("layup response: NOT verified")

    if scale_pairs is not None:
        e, m = check_scale_invariant(scale_pairs)
        v.measurements["scale_invariant"] = m
        v.outcome = _peggiore(v.outcome, e)
        if e != "ok":
            v.reasons.append("scale invariant violated: the factor is not the eigenvalue of the "
                            "posed problem, or the solver changed mode")
    else:
        v.outcome = _peggiore(v.outcome, "suspect")
        v.reasons.append("scale invariant: NOT verified")

    if coverage is not None:
        e, m = check_coverage(*coverage)
        v.measurements["coverage"] = m
        v.outcome = _peggiore(v.outcome, e)
        if e != "ok":
            v.reasons.append("incomplete coverage: the reader left nodes unfilled")
    else:
        v.outcome = _peggiore(v.outcome, "suspect")
        v.reasons.append("field coverage: NOT verified")

    if metriche is not None and limiti:
        e, motivi = check_constraints(metriche, limiti)
        v.measurements["constraints"] = {"metrics": metriche, "limits": limiti}
        v.outcome = _peggiore(v.outcome, e)
        v.reasons.extend(motivi)
    else:
        v.outcome = _peggiore(v.outcome, "suspect")
        v.reasons.append("physical constraints: NOT verified")

    return v
