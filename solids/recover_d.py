"""Campaign D, combined case: five G-ACO runs end above the HD5 bound (lp_bound_fe_S4_N100_c3_combo_t_cuts.json).
Replay them (deterministic from the seed), keep every admissible laminate with factor >= 3.9, and put the best
through the scale invariant of the verification layer: a genuine eigenvalue gives BLF x |F| equal at the
nominal and at the doubled load. Writes recover_d.json. Usage: recover_d.py NPROC"""
import json, multiprocessing as mp, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics_b as HB
import heuristics_c as HC
import run_b as RB
import run_d as RD
from lang import SIGMA4
from optimisers import constrained_search as CS
SEEDS = (18, 5, 19, 14, 11)
# calibrated arena of the combined case at the campaign D loads
st = json.loads((HERE / 'd_setup.json').read_text())
RD.install_cases(st['scale'])
betas = {(r['gen'], tuple(r['pref'])): r['beta'] for r in st['calib']}
ar = HB.Arena(SIGMA4, 100, None, 0.0)
ar.obj, ar.betas, ar._w, ar.mu = RB.make_obj('c3_combo_t'), betas, {}, st['mu']['c3_combo']['mu']
ar.warm()


def replay(seed):
    s = HC.run(ar, 'ACO-G', seed, 688, target_abs=3.9)
    return dict(seed=seed, best=s['best'], hits=s['hits'][:3])


def invariant(h):
    full = list(h) + list(h)[::-1]
    c1 = CS.CASES['c3_combo_t']; c2 = {k: (2 * v if k in ('axial', 'side', 'torsion') else v) for k, v in c1.items()}
    b1, b2 = CS.buckling_factor((full, c1)), CS.buckling_factor((full, c2))
    return dict(blf_nominal=b1, blf_double=b2, ratio=2 * b2 / b1)


if __name__ == '__main__':
    # replay the seeds and check the scale invariant of their best hits
    with mp.get_context('fork').Pool(int(sys.argv[1])) as pool:
        reps = pool.map(replay, SEEDS)
        for r in reps:
            r['invariant'] = [invariant(h) for h, f in r['hits']]
            print(r['seed'], round(r['best'], 4), [(round(f, 4), round(v['ratio'], 4)) for (h, f), v in zip(r['hits'], r['invariant'])], flush=True)
    # write the results
    (HERE / 'recover_d.json').write_text(json.dumps(reps, indent=1))
