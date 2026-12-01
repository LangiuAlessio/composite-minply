"""Campaign (b) of PREREG_B_2026-09-30.md, FE on the cluster. Output: b_runs.jsonl, b_setup.json.

Set-up, before any run and recorded in b_setup.json: per block (alphabet, case, N) the penalty mu from 200
exact draws, and the calibration of beta for every (generator, preference) of the conditioned Draw, against
the mean number of preferred plies of the generator it replaces.
    CCX_BIN=... nice -n 19 python run_b.py NPROC
"""
import json, multiprocessing as mp, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics_b as HB
from lang import SIGMA4, SIGMA8
from optimisers import constrained_search as CS
from optimisers.constrained_search import gen_valid, gen_guided

BUDGET, SEEDS = 688, 20
BLOCKS = [(a, alpha, c, N) for a, alpha in (('S4', SIGMA4), ('S8', SIGMA8))
          for c, N in (('c1_axial', 48), ('c2_side', 50), ('c3_combo', 54))]
OUT, SETUP = HERE / 'b_runs.jsonl', HERE / 'b_setup.json'
AR = {}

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

def calib_job(args):
    """target mean of preferred plies of the generator being replaced, then beta by bisection."""
    a, N, gen, pref = args
    alpha = SIGMA4 if a == 'S4' else SIGMA8
    ar = AR[(a, N)]
    # sample half-stacks from the generator being replaced, to set the target
    rng = random.Random(1000 * N + 97 * len(alpha) + 7 * len(pref) + sum(abs(x) for x in pref) + ord(gen[0]))
    m, words = N // 2, []
    while len(words) < 300:
        if gen == 'dga':
            f = gen_guided(list(alpha), N, rng, prefer=pref, pbias=0.6)
            if f: words.append(f[:m])
        else:
            s = gen_valid(list(alpha), m, rng, prefer=pref, pbias=0.5 if gen == 'ga' else 0.4)
            if s: words.append(s)
    target = HB.mean_pref(words, pref)
    beta = HB.calibrate_beta(ar.L, pref, target, rng, n=400)
    # one table, then 1000 draws (the table is deterministic and its build consumes no randomness, so one build
    # serves every draw; a build costs 3-5 s)
    wd = HB.Weighted(ar.L, pref, beta)
    got = HB.mean_pref([wd.draw(rng) for _ in range(1000)], pref)
    return dict(alpha=a, N=N, gen=gen, pref=pref, target=target, beta=beta, achieved=got)

def job(args):
    a, c, N, arm, seed = args
    ar = AR[(a, c)]
    t0 = time.time()
    s = HB.run(ar, arm, seed, BUDGET)
    return dict(alpha=a, case=c, N=N, arm=arm, seed=seed, wall=round(time.time() - t0, 1), **s)

def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    # tables, one per (alphabet, N), shared by the calibration
    for a, alpha, c, N in BLOCKS:
        if (a, N) not in AR:
            ar = HB.Arena(alpha, N, None, 0.0); AR[(a, N)] = ar
            print(a, N, 'table built', flush=True)
    # calibrate beta once per (alphabet, N, generator, preference)
    setup = json.loads(SETUP.read_text()) if SETUP.exists() else {}
    if 'calib' not in setup:
        keys = [(a, N, gen, pref) for (a, N) in AR for gen, seeds in
                (('dga', HB.DGA_SEEDS), ('ga', HB.GA_SEEDS), ('pso', HB.PSO_SEEDS)) for pref in seeds if pref]
        with mp.get_context('fork').Pool(nproc) as pool:
            setup['calib'] = pool.map(calib_job, keys)
        SETUP.write_text(json.dumps(setup, indent=1))
        for r in setup['calib']:
            print('calib', r, flush=True)
    # betas per (alphabet, N)
    betas = {}
    for r in setup['calib']:
        betas.setdefault((r['alpha'], r['N']), {})[(r['gen'], tuple(r['pref']))] = r['beta']
    # one arena per block: objective, betas, warmed weighted tables
    blocks = {}
    for a, alpha, c, N in BLOCKS:
        base = AR[(a, N)]
        ar = HB.Arena.__new__(HB.Arena)
        ar.__dict__.update(base.__dict__)
        ar.obj, ar.betas, ar._w = make_obj(c), betas[(a, N)], {}
        ar.warm()
        blocks[(a, c)] = ar
    AR.clear(); AR.update(blocks)
    # penalty mu from 200 exact draws per block
    if 'mu' not in setup:
        setup['mu'] = {}
        with mp.get_context('fork').Pool(nproc) as pool:
            for (a, c), ar in AR.items():
                rng = random.Random(4242)
                hs = [ar.L.sample(rng) for _ in range(200)]
                vals = sorted(pool.map(fe_eval, [(c, h) for h in hs]))
                setup['mu'][f'{a}|{c}'] = dict(median=vals[100], mu=0.5 * vals[100])
                print(a, c, 'median BLF', round(vals[100], 4), flush=True)
        SETUP.write_text(json.dumps(setup, indent=1))
    for (a, c), ar in AR.items():
        ar.mu = setup['mu'][f'{a}|{c}']['mu']
    # skip the runs already recorded
    done = set()
    if OUT.exists():
        for l in OUT.read_text().splitlines():
            r = json.loads(l); done.add((r['alpha'], r['case'], r['arm'], r['seed']))
    Nof = {c: N for _, _, c, N in BLOCKS}
    jobs = [(a, c, Nof[c], arm, s) for (a, c) in AR for arm in HB.ARMS for s in range(SEEDS)
            if (a, c, arm, s) not in done]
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
