"""Closed-form campaign of PREREG_CF_2026-09-28.md. Output: cf_runs.json."""
import json, multiprocessing as mp, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics as H
import closed_form_benchmark as E4
from lang import SIGMA4, SIGMA8, Spec, Language
BUDGET, SEEDS = 2000, 30
ARMS = ('P1GA', 'P1ACO', 'GACO', 'GGA')
AR = {}

def job(args):
    a, c, arm, seed = args
    ar = AR[(a, c)]
    s = H.run(ar, arm, seed, BUDGET)
    return dict(alpha=a, case=c, arm=arm, seed=seed, **s)

def main():
    # one arena per (alphabet, case), penalty from the median of 2000 exact draws
    for a, alpha in (('S4', SIGMA4), ('S8', SIGMA8)):
        L = Language.build(Spec(alpha, 48)); L.g = None
        rng = random.Random(4242); hs = [L.sample(rng) for _ in range(2000)]
        for c, (Nx, Ny) in E4.CASES.items():
            lam_med = sorted(E4.blf(h, Nx, Ny) for h in hs)[1000]
            obj = (lambda Nx, Ny: (lambda h: E4.blf(h, Nx, Ny)))(Nx, Ny)
            ar = H.Arena.__new__(H.Arena)
            ar.alpha, ar.N, ar.m, ar.sp, ar.lang = list(alpha), 48, 24, Spec(alpha, 48), L
            ar.auto = E4.Auto(list(alpha), ar.sp); ar.obj = obj; ar.mu = 0.5 * lam_med
            AR[(a, c)] = ar
            print(a, c, 'lam_med', round(lam_med, 4), flush=True)
    # run every (block, arm, seed) in shuffled order
    jobs = [(a, c, arm, s) for (a, c) in AR for arm in ARMS for s in range(SEEDS)]
    random.Random(1).shuffle(jobs)
    t0 = time.time(); out = []
    with mp.get_context('fork').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        for k, r in enumerate(pool.imap_unordered(job, jobs)):
            out.append(r)
            if (k + 1) % 40 == 0:
                print(f'{k+1}/{len(jobs)} ({time.time()-t0:.0f}s)', flush=True)
    # write all runs at the end
    (HERE / 'cf_runs.json').write_text(json.dumps(dict(budget=BUDGET, seeds=SEEDS, runs=out)))
    print(f'done in {time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    main()
