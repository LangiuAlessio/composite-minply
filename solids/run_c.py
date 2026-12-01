"""Campaign C of PREREG_C_2026-10-01.md, FE on the cluster. Output: c_runs.jsonl, c_setup.json.
Set-up before any run (c_setup.json): beta calibration at the new N (as campaign B), mu from 200 exact draws,
the relaxed optimum x* of lp_bound_fe (with cuts) for the LP arms, and the LP-V laminate with its factor.
    CCX_BIN=... nice -n 19 python run_c.py NPROC"""
import json, multiprocessing as mp, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics_b as HB
import heuristics_c as HC
import run_b as RB
from lang import SIGMA8

import os
DRY = os.environ.get('DRY') == '1'                 # pipeline check: 20 evaluations, 1 seed, separate files
BUDGET, SEEDS = (20, 1) if DRY else (688, 20)
BLOCKS = [('S8', SIGMA8, 'c1_axial', 46), ('S8', SIGMA8, 'c3_combo', 52)]
ARMS = ('GA-G', 'ACO-G', 'PSO-G', 'DGA-F', 'DGA-D', 'LP-D', 'LP-GA')
OUT, SETUP = (HERE / 'c_runs_dry.jsonl', HERE / 'c_setup_dry.json') if DRY else (HERE / 'c_runs.jsonl', HERE / 'c_setup.json')
AR, LPW = {}, {}


def calib_logged(k):
    t0 = time.time(); r = RB.calib_job(k)
    print('calib', k, f'{time.time() - t0:.0f}s', 'beta', round(r['beta'], 3), flush=True)
    return r


def job(args):
    a, c, N, arm, seed = args
    t0 = time.time()
    s = HC.run(AR[(a, c)], arm, seed, BUDGET, lpw=LPW[(a, c)])
    return dict(alpha=a, case=c, N=N, arm=arm, seed=seed, wall=round(time.time() - t0, 1), **s)


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    # one table per (alphabet, N)
    for a, alpha, c, N in BLOCKS:
        if (a, N) not in RB.AR:
            RB.AR[(a, N)] = HB.Arena(alpha, N, None, 0.0); print(a, N, 'table built', flush=True)
    # calibrate beta once per (alphabet, N, generator, preference)
    setup = json.loads(SETUP.read_text()) if SETUP.exists() else {}
    if 'calib' not in setup:
        keys = [(a, N, gen, pref) for (a, N) in RB.AR for gen, seeds in
                (('dga', HB.DGA_SEEDS), ('ga', HB.GA_SEEDS), ('pso', HB.PSO_SEEDS)) for pref in seeds if pref]
        with mp.get_context('fork').Pool(nproc) as pool:
            print(len(keys), 'calibration jobs', flush=True)
            setup['calib'] = pool.map(calib_logged, keys, chunksize=1)
        SETUP.write_text(json.dumps(setup, indent=1))
    # betas per (alphabet, N)
    betas = {}
    for r in setup['calib']:
        betas.setdefault((r['alpha'], r['N']), {})[(r['gen'], tuple(r['pref']))] = r['beta']
    # one arena per block, with the position weights of its relaxed optimum
    for a, alpha, c, N in BLOCKS:
        base = RB.AR[(a, N)]
        ar = HB.Arena.__new__(HB.Arena); ar.__dict__.update(base.__dict__)
        ar.obj, ar.betas, ar._w = RB.make_obj(c), betas[(a, N)], {}
        ar.warm(); AR[(a, c)] = ar
        bound = json.loads((HERE / f'lp_bound_fe_{a}_N{N}_{c}_cuts.json').read_text())
        LPW[(a, c)] = HC.PositionWeighted(ar.L, bound['X'], list(alpha))
        setup.setdefault('lp', {})[f'{a}|{c}'] = dict(N=N, bound_UB=bound['UB'], bound_LB=bound['LB'])
    # penalty mu from 200 exact draws per block
    if 'mu' not in setup:
        setup['mu'] = {}
        with mp.get_context('fork').Pool(nproc) as pool:
            for (a, c), ar in AR.items():
                rng = random.Random(4242)
                vals = sorted(pool.map(RB.fe_eval, [(c, ar.L.sample(rng)) for _ in range(200)]))
                setup['mu'][f'{a}|{c}'] = dict(median=vals[100], mu=0.5 * vals[100])
    # Viterbi rounding of the relaxed optimum and its factor
    for (a, c), ar in AR.items():
        ar.mu = setup['mu'][f'{a}|{c}']['mu']
        if 'viterbi' not in setup['lp'][f'{a}|{c}']:
            h = LPW[(a, c)].viterbi()
            setup['lp'][f'{a}|{c}'].update(viterbi=h, viterbi_blf=ar.obj(h),
                                           viterbi_admissible=not HB.E4.violations(h + h[::-1], h, ar.sp))
        print(a, c, 'LP', setup['lp'][f'{a}|{c}'], flush=True)
    SETUP.write_text(json.dumps(setup, indent=1))
    # skip the runs already recorded
    done = set()
    if OUT.exists():
        for l in OUT.read_text().splitlines():
            r = json.loads(l); done.add((r['alpha'], r['case'], r['arm'], r['seed']))
    Nof = {c: N for _, _, c, N in BLOCKS}
    jobs = [(a, c, Nof[c], arm, s) for (a, c) in AR for arm in ARMS for s in range(SEEDS)
            if (a, c, arm, s) not in done]
    random.Random(1).shuffle(jobs)
    print(f'{len(jobs)} runs to do, {nproc} processes', flush=True)
    # run every (block, arm, seed), appending each record as it arrives
    t0 = time.time(); k = 0
    with mp.get_context('fork').Pool(nproc) as pool, OUT.open('a') as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + '\n'); f.flush(); k += 1
            if k % 10 == 0:
                print(f'{k}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
