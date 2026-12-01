"""Campaign E, combined case: five guided runs end above the HE5 certificate (lp_bound_fe_S8_N100_c3_combo_t_cuts.json).
Replay them on the C++ table (deterministic from the seed), keep the admissible laminates with factor >= 4.3, and put the
best through the scale invariant of the verification layer (2 BLF(2F) / BLF(F) = 1 for a genuine eigenvalue).
Writes recover_e.json. Usage: recover_e.py NPROC [OUT case:arm:seed,...]"""
import json, multiprocessing as mp, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'lamtable'))
import heuristics_c as HC
import run_b as RB
import run_e as RE
import lamtable_py as LT
from lang import SIGMA8
from optimisers import constrained_search as CS
RUNS = [('c3_combo', 'ACO-G', 2), ('c3_combo', 'ACO-G', 19), ('c3_combo', 'GA-G', 6), ('c3_combo', 'GA-G', 17), ('c3_combo', 'PSO-G', 4)]
OUT = 'recover_e.json'
if len(sys.argv) > 3:                  # recover_e.py NPROC OUT case:arm:seed,...   (a second batch)
    OUT = sys.argv[2]
    RUNS = [tuple(x.split(':')[:2]) + (int(x.split(':')[2]),) for x in sys.argv[3].split(',')]
# calibrated C++ arena of the combined case at the campaign E loads
st = json.loads((HERE / 'e_setup.json').read_text())
RE.install_cases(st['scale'])
betas = {(r['gen'], tuple(r['pref'])): r['beta'] for r in st['calib']}
ar = LT.CArena(SIGMA8, 100, RB.make_obj('c3_combo_t'), st['mu']['c3_combo']['mu'], betas)
ar.warm()


def replay(k):
    c, arm, seed = k
    s = HC.run(ar, arm, seed, 688, target_abs=4.3)
    return dict(case=c, arm=arm, seed=seed, best=s['best'], hits=s['hits'][:3])


def invariant(h):
    full = list(h) + list(h)[::-1]
    c1 = CS.CASES['c3_combo_t']; c2 = {k: (2 * v if k in ('axial', 'side', 'torsion') else v) for k, v in c1.items()}
    b1, b2 = CS.buckling_factor((full, c1)), CS.buckling_factor((full, c2))
    return dict(blf_nominal=b1, blf_double=b2, ratio=2 * b2 / b1)


if __name__ == '__main__':
    # replay the runs and check the scale invariant of their best hits
    with mp.get_context('fork').Pool(int(sys.argv[1])) as pool:
        reps = pool.map(replay, RUNS)
    for r in reps:
        r['invariant'] = [invariant(h) for h, f in r['hits']]
        print(r['arm'], r['seed'], round(r['best'], 4), [(round(f, 4), round(v['ratio'], 4)) for (h, f), v in zip(r['hits'], r['invariant'])], flush=True)
    # write the results
    (HERE / OUT).write_text(json.dumps(reps, indent=1))
