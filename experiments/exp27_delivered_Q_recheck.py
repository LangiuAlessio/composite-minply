"""Re-measures the delamination Q of the six delivered designs, with the corrected .frd parser.

Why this exists (2026-08-26). `fe/interlaminar._parse_stress_grid` extracted the node number
with `split()` on a fixed-column format: every row whose FIRST value was negative (i.e.
sigma_xx in compression) was silently discarded and the cell stayed at 0.0. Measured: in the
exp10 configuration the field was filled to 15.9%, and the old parser reproduces the published
number to ten significant figures -- so the delivered Q values were computed on a field that
was largely zeroed.

This module does NOT redo the search: it takes the sequences already delivered from
data/exp3_minply_sequences.json and recomputes ONLY their Q, with the same loads as exp3
(STATIC_LOAD) and the same mesh (nx=20, ny=10). It is the cheap way to know whether the
delamination constraint still holds: the search need not be redone if the verdict does not change.

Usage:  CCX_BIN=/usr/bin/ccx PYTHONPATH=$PWD python3 -m experiments.exp27_delivered_Q_recheck
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimisers.constrained_search import STATIC_LOAD            # noqa: E402
from fe.interlaminar import interlaminar                         # noqa: E402

DATA = Path(__file__).resolve().parents[1] / 'data'
SRC = DATA / 'exp3_minply_sequences.json'
SRC_C1 = DATA / 'exp3b_c1_freq_constrained.json'
OUT = DATA / 'exp27_delivered_Q_recheck.json'


def _delivered() -> dict:
    """The six designs REALLY delivered in the paper, which are not all in the same file.

    ⚠️ Trap paid for on 26/08/2026, at the first draft of this module: the `delivered` block of
    exp3 gives C1 at **46** plies, but the C1 of the paper is the **48**-ply one, which comes
    from exp3b (the repetition with the frequency constraint imposed: at 46 plies the frequency
    does not pass). Reading only exp3 would therefore have re-checked two designs that the paper
    does NOT deliver, i.e. 2 rows out of 6 wrong, and in the worst way: plausible numbers, of
    the same order of magnitude, under the right label.
    """
    out = {}
    e3 = json.loads(SRC.read_text())['delivered']
    for alpha_name, cases in e3.items():
        out[alpha_name] = {k: v for k, v in cases.items() if k != 'c1_axial'}
    e3b = json.loads(SRC_C1.read_text())
    assert e3b['case'] == 'c1_axial', e3b['case']
    for alpha_name, v in e3b['designs'].items():
        ch = dict(v['chosen'])
        ch['n_plies'] = e3b['n_plies']
        out.setdefault(alpha_name, {})['c1_axial'] = ch
    return out


def main() -> None:
    delivered = _delivered()
    rows = []
    for alpha_name, cases in delivered.items():
        for case_name, d in sorted(cases.items()):
            half = d['half_stack']
            seq = half + half[::-1]
            assert len(seq) == d['n_plies'], (len(seq), d['n_plies'])
            r = interlaminar(seq, axial=STATIC_LOAD['axial'], side=STATIC_LOAD['side'],
                             nx=20, ny=10)
            if 'error' in r:
                print(f"{alpha_name}/{case_name}: SOLVE FAILED {r}", flush=True)
                rows.append({'alphabet': alpha_name, 'case': case_name, 'error': r.get('error')})
                continue
            q_old, q_new = d.get('Q'), r['Q']
            ratio = (q_new / q_old) if q_old else None
            rows.append({'alphabet': alpha_name, 'case': case_name, 'n_plies': d['n_plies'],
                         'Q_published': q_old, 'Q_recomputed': q_new,
                         'ratio': ratio, 'peel_avg': r['peel'], 'peel_point': r['peel_point'],
                         'still_feasible': bool(q_new < 1.0)})
            print(f"{alpha_name}/{case_name} N={d['n_plies']}: Q {q_old} -> {q_new:.6g}"
                  f"  (x{ratio:.2f})  feasible={q_new < 1.0}" if ratio else
                  f"{alpha_name}/{case_name}: Q -> {q_new:.6g}", flush=True)
    verdict = all(r.get('still_feasible') for r in rows if 'Q_recomputed' in r)
    OUT.write_text(json.dumps({
        'note': 'Q recomputed with the corrected .frd parser (audit F1, 2026-08-26); the search '
                'was NOT redone, only the constraint of the six delivered designs. C1 comes from '
                'exp3b (48 plies, frequency constraint imposed), not from the 46 plies of exp3.',
        'loads': STATIC_LOAD, 'mesh': {'nx': 20, 'ny': 10},
        'ccx': __import__('fe.ccx_bin', fromlist=['resolved']).resolved(),
        'all_still_feasible': verdict, 'rows': rows}, indent=1) + '\n')
    print(f"\nAll still feasible (Q<1): {verdict}\n-> {OUT}")


if __name__ == '__main__':
    main()
