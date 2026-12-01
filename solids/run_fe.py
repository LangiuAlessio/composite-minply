"""FE campaign of PREREG_FE_2026-09-28.md, on node01. Output: fe_runs.jsonl (one line per run)."""
import json, multiprocessing as mp, os, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics as H
import closed_form_benchmark as E4
from lang import SIGMA4, SIGMA8, Spec, Language
from optimisers import constrained_search as CS
N, BUDGET, SEEDS = 48, 688, 20
ARMS = ('P1GA', 'P1ACO', 'GACO', 'GGA')
CASES = ('c1_axial', 'c2_side', 'c3_combo')
OUT = HERE / 'fe_runs.jsonl'
AR = {}
FAILS = {'n': 0}

def make_obj(case):
    def obj(h):
        try:
            v = CS.buckling_factor((list(h) + list(h)[::-1], CS.CASES[case]))
            return v if v is not None else -1.0
        except Exception:
            return -1.0
    return obj

def fe_eval(args):
    c, h = args
    return make_obj(c)(h)

def job(args):
    a, c, arm, seed = args
    t0 = time.time()
    s = H.run(AR[(a, c)], arm, seed, BUDGET)
    return dict(alpha=a, case=c, arm=arm, seed=seed, wall=round(time.time() - t0, 1), **s)

def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    # one arena per (alphabet, case)
    for a, alpha in (('S4', SIGMA4), ('S8', SIGMA8)):
        L = Language.build(Spec(alpha, N)); L.g = None
        for c in CASES:
            obj = make_obj(c)
            ar = H.Arena.__new__(H.Arena)
            ar.alpha, ar.N, ar.m, ar.sp, ar.lang = list(alpha), N, N // 2, Spec(alpha, N), L
            ar.auto = E4.Auto(list(alpha), ar.sp); ar.obj = obj
            AR[(a, c)] = ar
    # mu from 200 exact draws per block, before any run (parallel)
    meds = {}
    with mp.get_context('fork').Pool(nproc) as pool:
        for (a, c), ar in AR.items():
            rng = random.Random(4242)
            hs = [ar.lang.sample(rng) for _ in range(200)]
            vals = sorted(pool.map(fe_eval, [(c, h) for h in hs]))
            meds[(a, c)] = vals[100]
            ar.mu = 0.5 * meds[(a, c)]
            print(a, c, 'median BLF', round(meds[(a, c)], 4), flush=True)
    # skip the runs already recorded
    done = set()
    if OUT.exists():
        for l in OUT.read_text().splitlines():
            r = json.loads(l); done.add((r['alpha'], r['case'], r['arm'], r['seed']))
    jobs = [(a, c, arm, s) for (a, c) in AR for arm in ARMS for s in range(SEEDS)
            if (a, c, arm, s) not in done]
    random.Random(1).shuffle(jobs)
    # run every (block, arm, seed), appending each record as it arrives
    t0 = time.time()
    with mp.get_context('fork').Pool(nproc) as pool:
        for k, r in enumerate(pool.imap_unordered(job, jobs)):
            with OUT.open('a') as f:
                f.write(json.dumps(r) + '\n')
            if (k + 1) % 10 == 0:
                print(f'{k+1}/{len(jobs)} ({time.time()-t0:.0f}s)', flush=True)
    (HERE / 'fe_meta.json').write_text(json.dumps({f'{a}|{c}': v for (a, c), v in meds.items()}))
    print(f'done in {time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    main()
