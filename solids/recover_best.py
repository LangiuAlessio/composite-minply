"""Recover the best laminates of the FE campaign and screen them like the delivered designs.

fe_runs.jsonl stores the best VALUE of each run, not the laminate. The runs are deterministic
(seeded rng, deterministic CalculiX), so re-running a (block, arm, seed) reproduces its trace; this
script re-runs the GACO run that set the block best on the axial case (the only case with a delivered
design at N=48), checks that the value is reproduced to 1e-6, and then applies to it the SAME full
screen the delivered design passed (experiments/exp3b_c1_freq_constrained.full_screen: buckling >= 4,
static stresses and displacement, f1 > 600 Hz, interlaminar Q < 1). The two delivered N=48 designs
are re-evaluated with the same evaluator and screen, so the comparison is like for like.
Output: recover_best.json.   Run on node01:  nice -n 19 python3 recover_best.py
"""
import json, multiprocessing as mp, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'experiments'))
import heuristics as H
import closed_form_benchmark as E4
from lang import SIGMA4, SIGMA8, Spec, Language
from optimisers import constrained_search as CS
from exp3b_c1_freq_constrained import full_screen

N, BUDGET = 48, 688
TARGETS = [('S8', SIGMA8, 'c1_axial', 'GACO', 15, 5.09427), ('S4', SIGMA4, 'c1_axial', 'GACO', 18, 4.913678)]
DELIVERED = {
    'S4': [0, 0, 0, -45, 0, 0, 0, 45, 0, 0, 0, 45, 0, 0, 0, -45, 0, 0, 0, 45, 90, 90, 90, -45],
    'S8': [0, 0, 0, -30, 0, 0, 0, 45, 0, 0, 0, 30, 0, -45, 90, 45, 0, 0, -45, 90, 45, 90, -45, 0],
}

def bf(h, case):
    v = CS.buckling_factor((list(h) + list(h)[::-1], CS.CASES[case]))
    return -1.0 if v is None else v

def rerun(t):
    a, alpha, case, arm, seed, want = t
    # bare arena on the uncalibrated language, with an objective that remembers the best laminate
    L = Language.build(Spec(alpha, N)); L.g = None
    ar = H.Arena.__new__(H.Arena)
    ar.alpha, ar.N, ar.m, ar.sp, ar.lang = list(alpha), N, N // 2, Spec(alpha, N), L
    ar.auto = E4.Auto(list(alpha), ar.sp); ar.mu = 0.0
    seen = {'v': -9.0, 'h': None}
    def obj(h):
        v = bf(h, case)
        if v > seen['v']:
            seen['v'], seen['h'] = v, list(h)
        return v
    ar.obj = obj
    # replay the run and check the value is reproduced
    s = H.run(ar, arm, seed, BUDGET)
    ok = abs(s['best'] - want) < 1e-6
    return dict(alpha=a, case=case, arm=arm, seed=seed, best=s['best'], reproduced=ok, half=seen['h'])

def screen(half, case):
    full = list(half) + list(half)[::-1]
    b = bf(half, case)
    row = full_screen(full, b, CS.CASES[case])
    return {k: v for k, v in row.items()}

if __name__ == '__main__':
    # replay both targets, then screen the found and the delivered laminates
    with mp.get_context('fork').Pool(2) as pool:
        found = pool.map(rerun, TARGETS)
    out = {'found': [], 'delivered': []}
    for f in found:
        f['screen'] = screen(f['half'], f['case']) if f['half'] else None
        out['found'].append(f); print(json.dumps(f), flush=True)
    for a, half in DELIVERED.items():
        d = dict(alpha=a, case='c1_axial', half=half, screen=screen(half, 'c1_axial'))
        out['delivered'].append(d); print(json.dumps(d), flush=True)
    # write the results
    (HERE / 'recover_best.json').write_text(json.dumps(out, indent=1))
    print('done', flush=True)
