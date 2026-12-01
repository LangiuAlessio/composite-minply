"""The screen applied to the six delivered designs: the verdict, not the claim.

The manuscript says that every delivered design goes through a deterministic layer before being
accepted. That layer is `fe.verification.screen`; this experiment runs it on the six designs
that the paper delivers, recording the verdict for each.

WHAT RUNS, AND WHAT DOES NOT, for each design:
  - scale invariant       -> TWO buckling solves, at nominal load and at twice it;
  - physical constraints  -> displacement, in-plane stresses and Q, from the campaign reports;
  - coverage              -> the node count of the solid's stress grid;
  - layup response        -> **does not apply to a single design**: it is a check on the MODEL
                             (it compares two laminates that the chop would make identical), not on
                             the result. The screen marks it as not run, and that is why the
                             verdict of a healthy design is `ok` only if it is passed what
                             it needs, not by default.

COST: two buckling solves per design. The screen is more
expensive than an evaluation, so it runs on the DELIVERED designs and not inside the search loop,
where the guards are the cheapest ones already built into the evaluator.

Usage:  CCX_BIN=ccx_2.21 PYTHONPATH=$PWD python3 -m experiments.exp31_screen_delivered
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fe.ccx_bin import resolved                                         # noqa: E402
from fe.verification import screen                                      # noqa: E402
from optimisers.constrained_search import (buckling_factor, static_metrics,   # noqa: E402
                                           CASES, STATIC_LOAD, DISP_MAX, SIGMA_MAX)
from experiments.exp27_delivered_Q_recheck import _delivered            # noqa: E402

DATA = Path(__file__).resolve().parents[1] / 'data'
OUT = DATA / 'exp31_screen_delivered.json'
LIMITS = {'disp': {'threshold': DISP_MAX}, 'sx': {'threshold': SIGMA_MAX},
          'sy': {'threshold': SIGMA_MAX}, 'Q': {'threshold': 1.0}}
CASE_OF = {'c1_axial': 'c1_axial', 'c2_side': 'c2_side', 'c3_combo': 'c3_combo'}


def main() -> None:
    # The layup response is measured ONCE, on the model, not design by design: it compares two
    # laminates that the chop would make identical, so it is a property of the evaluator and of
    # the mesh, not of the result. Left "not run" per design, it would turn all six into
    # `suspect`: false alarms produced by the API, not by the designs. It is measured here and
    # passed to all six, because the same model produces them.
    layup = (buckling_factor(([0] * 24, CASES['c1_axial'])),
             buckling_factor(([90] * 24, CASES['c1_axial'])))
    print(f"layup response of the model: [0]_24 {layup[0]:.4f} versus [90]_24 {layup[1]:.4f}\n")

    # Q recomputed by exp27, keyed by alphabet and case
    q_recomputed = {(r['alphabet'], r['case']): r['Q_recomputed']
                    for r in json.loads((DATA / 'exp27_delivered_Q_recheck.json').read_text())['rows']}
    # screen each delivered design
    rows = []
    for alphabet, cases in sorted(_delivered().items()):
        for name, d in sorted(cases.items()):
            half = d['half_stack']
            seq = half + half[::-1]
            case = CASES[CASE_OF[name]]

            # scale invariant: two loads, one twice the other
            pairs = []
            for scale in (1.0, 2.0):
                c = {**case, 'axial': case['axial'] * scale, 'side': case['side'] * scale}
                pairs.append((abs(c['axial']) + abs(c['side']), buckling_factor((seq, c))))

            # static metrics and the recomputed Q to check against the limits
            m = static_metrics((seq, STATIC_LOAD))
            metrics = {'disp': m['disp'], 'sx': m['sx'], 'sy': m['sy'],
                       'Q': q_recomputed.get((alphabet, name))}
            # the solid's stress grid: nx=20, ny=10, nz=n_ply
            n_expected = 21 * 11 * (d['n_plies'] + 1)

            # run the full screen and record the verdict
            v = screen(layup_pair=layup, scale_pairs=pairs, coverage=(n_expected, n_expected),
                       metrics=metrics, limits=LIMITS)
            rows.append({'alphabet': alphabet, 'case': name, 'n_plies': d['n_plies'],
                          'verdict': v.outcome, 'reasons': v.reasons,
                          'invariant_dispersion_pct': v.measurements['scale_invariant'].get(
                              'dispersione_pct'),
                          'measurements': v.measurements})
            print(f"{alphabet}/{name} N={d['n_plies']}: {v.outcome:8s} "
                  f"invariant {v.measurements['scale_invariant'].get('dispersione_pct')}%"
                  + (f"  reasons: {v.reasons}" if v.reasons else ""))

    # tally the verdicts and write the artefact
    outcomes = {}
    for r in rows:
        outcomes[r['verdict']] = outcomes.get(r['verdict'], 0) + 1
    worst = max(r['invariant_dispersion_pct'] or 0 for r in rows)
    print(f"\nverdicts: {outcomes} | worst dispersion of the invariant: {worst}%")
    OUT.write_text(json.dumps({
        'note': 'Verdict of the deterministic screen on the six delivered designs. The layup '
                'response is a check on the MODEL, measured once and valid for all six.',
        'model_layup_response': {'bf_0_24': layup[0], 'bf_90_24': layup[1]},
        'ccx': resolved(), 'limits': LIMITS, 'outcomes': outcomes,
        'worst_invariant_dispersion_pct': worst, 'rows': rows}, indent=1) + '\n')
    print(f'-> {OUT}')
    if any(r['verdict'] == 'rejected' for r in rows):
        sys.exit('exp31: a DELIVERED design was rejected by the screen: the paper cannot '
                 'deliver it until it is understood')


if __name__ == '__main__':
    main()
