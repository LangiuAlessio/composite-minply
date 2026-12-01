"""HB4 of PREREG_B_2026-09-30.md: re-run the run that set each block's best, check that it
reproduces, and screen its laminate like the delivered designs (experiments/exp3b full_screen: buckling,
static stresses and displacement, f1 > 600 Hz, interlaminar Q < 1) plus the scale invariant of the
verification layer (BLF x |F| at the nominal load and at twice it; fe/verification.check_scale_invariant).
The delivered design of the same block goes through the same screen. Output recover_b.json. On the cluster:
    CCX_BIN=... nice -n 19 python recover_b.py
"""
import json, multiprocessing as mp, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'experiments'))
import heuristics_b as HB
from lang import SIGMA4, SIGMA8
from optimisers import constrained_search as CS
from fe.verification import check_scale_invariant
from exp3b_c1_freq_constrained import full_screen

DELIVERED = {   # half-stacks of the delivered designs (paper, Table of delivered sequences)
 ('S4', 'c1_axial'): [0,0,0,-45,0,0,0,45,0,0,0,45,0,0,0,-45,0,0,0,45,90,90,90,-45],
 ('S4', 'c2_side'): [0,0,0,-45,0,0,0,-45,0,0,0,45,0,0,0,-45,0,0,-45,90,45,90,45,90,45],
 ('S4', 'c3_combo'): [0,0,0,-45,0,0,0,-45,0,0,0,-45,0,0,0,45,0,0,0,45,90,90,-45,0,45,90,45],
 ('S8', 'c1_axial'): [0,0,0,-30,0,0,0,45,0,0,0,30,0,-45,90,45,0,0,-45,90,45,90,-45,0],
 ('S8', 'c2_side'): [0,0,-45,0,-30,0,0,-30,0,30,0,0,30,0,0,45,90,90,45,90,-45,0,45,90,-45],
 ('S8', 'c3_combo'): [0,0,0,-30,0,-30,0,-45,0,0,30,0,-45,0,0,0,45,90,45,90,-45,0,0,30,0,45,90]}
NOF = {'c1_axial': 48, 'c2_side': 50, 'c3_combo': 54}

def bf(h, case, scale=1.0):
    c = dict(CS.CASES[case]); c['axial'] *= scale; c['side'] *= scale; c['torsion'] *= scale
    v = CS.buckling_factor((list(h) + list(h)[::-1], c))
    return -1.0 if v is None else v

def screen(h, case):
    b1, b2 = bf(h, case), bf(h, case, 2.0)
    row = full_screen(list(h) + list(h)[::-1], b1, CS.CASES[case])
    e, m = check_scale_invariant([(1.0, b1), (2.0, b2)])
    row['scale_invariant'] = dict(verdict=e, **m)
    return row

def rerun(t):
    a, case, arm, seed, want = t
    # calibrated arena of the block, with an objective that remembers the best admissible laminate
    setup = json.loads((HERE / 'b_setup.json').read_text())
    alpha = SIGMA4 if a == 'S4' else SIGMA8
    N = NOF[case]
    betas = {(r['gen'], tuple(r['pref'])): r['beta'] for r in setup['calib'] if r['alpha'] == a and r['N'] == N}
    seen = {'v': -9.0, 'h': None}
    ar = HB.Arena(alpha, N, None, setup['mu'][f'{a}|{case}']['mu'], betas)
    def obj(h):
        v = bf(h, case)
        if v > seen['v'] and ar.admissible(h):
            seen['v'], seen['h'] = v, list(h)
        return v
    ar.obj = obj; ar.warm()
    # replay the run on the same seed and budget
    s = HB.run(ar, arm, seed, 688)
    return dict(alpha=a, case=case, arm=arm, seed=seed, best=s['best'], reproduced=abs(s['best'] - want) < 1e-6, half=seen['h'])

if __name__ == '__main__':
    # the run that set each block's best
    R = [json.loads(l) for l in (HERE / 'b_runs.jsonl').read_text().splitlines()]
    T = []
    for a in ('S4', 'S8'):
        for case in NOF:
            r = max((r for r in R if r['alpha'] == a and r['case'] == case), key=lambda r: r['best'])
            T.append((a, case, r['arm'], r['seed'], r['best']))
    # replay them, then screen the found and the delivered laminates
    with mp.get_context('fork').Pool(len(T)) as pool:
        found = pool.map(rerun, T)
    with mp.get_context('fork').Pool(12) as pool:
        scr = pool.starmap(screen, [(f['half'], f['case']) for f in found] + [(DELIVERED[(f['alpha'], f['case'])], f['case']) for f in found])
    # attach both screens to each block and report
    out = []
    for k, f in enumerate(found):
        f['screen'], f['delivered'] = scr[k], dict(half=DELIVERED[(f['alpha'], f['case'])], screen=scr[len(found) + k])
        out.append(f); print(json.dumps({x: f[x] for x in ('alpha', 'case', 'arm', 'seed', 'best', 'reproduced')}),
                            'found:', {k2: f['screen'].get(k2) for k2 in ('buckling', 'f1_Hz', 'Q', 'feasible')}, f['screen']['scale_invariant']['verdict'],
                            '| delivered:', {k2: f['delivered']['screen'].get(k2) for k2 in ('buckling', 'f1_Hz', 'Q', 'feasible')}, f['delivered']['screen']['scale_invariant']['verdict'], flush=True)
    # write the results
    (HERE / 'recover_b.json').write_text(json.dumps(out, indent=1))
