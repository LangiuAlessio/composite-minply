"""Campaign E of PREREG_E_2026-10-03.md: the thick part on S8 at 100 plies, table in C++, the arms of campaign B, loads
scaled per case so that the median buckling factor of 200 exact draws equals that of campaign B.
    setup (once, writes e_setup.json):      python run_e.py setup NPROC
    runs on node k of K (e_runs_<host>.jsonl): python run_e.py run K k NPROC
DRY=1: 20 evaluations, 1 seed, separate files. REV=1: the slice in reverse order, so that a second node can
work on a slice from the other end; a run is deterministic from its seed, so a run done twice must coincide."""
import json, multiprocessing as mp, os, platform, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics_b as HB
import run_b as RB
sys.path.insert(0, str(HERE / 'lamtable'))
import lamtable_py as LT
from lang import SIGMA8
SIGMA4 = None  # not used
from optimisers import constrained_search as CS

DRY = os.environ.get('DRY') == '1'
BUDGET, SEEDS = (20, 1) if DRY else (688, 20)
N, A = 100, 'S8'
CASES = ('c1_axial', 'c2_side', 'c3_combo')
MED_B = {'c1_axial': 2.084261, 'c2_side': 2.767722, 'c3_combo': 2.678217}   # b_setup.json, S8
SETUP = HERE / ('e_setup_dry.json' if DRY else 'e_setup.json')
AR = {}


def install_cases(scale):
    for c in CASES:
        CS.CASES[c + '_t'] = {k: (v * scale[c] if k in ('axial', 'side', 'torsion') else v) for k, v in CS.CASES[c].items()}


def job(args):
    c, arm, seed = args
    t0 = time.time()
    s = HB.run(AR[c], arm, seed, BUDGET)
    return dict(alpha=A, case=c, N=N, arm=arm, seed=seed, host=platform.node(), wall=round(time.time() - t0, 1), **s)


TBL = {}


def calib_job_c(args):
    """run_b.calib_job with the C++ table: target from the generator being replaced, beta by bisection."""
    a, N_, gen, pref = args
    import math
    from optimisers.constrained_search import gen_valid, gen_guided
    rng = random.Random(1000 * N_ + 97 * len(SIGMA8) + 7 * len(pref) + sum(abs(x) for x in pref) + ord(gen[0]))
    # sample half-stacks from the generator being replaced, to set the target
    m, words = N_ // 2, []
    while len(words) < 300:
        if gen == 'dga':
            f = gen_guided(list(SIGMA8), N_, rng, prefer=pref, pbias=0.6)
            if f: words.append(f[:m])
        else:
            s_ = gen_valid(list(SIGMA8), m, rng, prefer=pref, pbias=0.5 if gen == 'ga' else 0.4)
            if s_: words.append(s_)
    target = HB.mean_pref(words, pref)
    beta = LT.calibrate_beta(TBL['T'], pref, target, rng, n=400)
    wd = LT.CWeighted.pref(TBL['T'], pref, beta)          # ONE table, then 1000 draws (as run_b.calib_job)
    got = HB.mean_pref([wd.draw(rng) for _ in range(1000)], pref)
    return dict(alpha=a, N=N_, gen=gen, pref=pref, target=target, beta=beta, achieved=got)


def setup(nproc):
    # C++ table, then beta calibration and the load scale per case from 200 exact draws
    TBL['T'] = LT.CTable(SIGMA8, N)
    keys = [(A, N, gen, pref) for gen, seeds in (('dga', HB.DGA_SEEDS), ('ga', HB.GA_SEEDS), ('pso', HB.PSO_SEEDS))
            for pref in seeds if pref]
    out = {'N': N, 'alpha': A, 'host': platform.node(), 'table': 'C++ liblamtable', 'cells': TBL['T'].cells}
    with mp.get_context('fork').Pool(nproc) as pool:
        out['calib'] = pool.map(calib_job_c, keys, chunksize=1)
        rng = random.Random(4242); U = LT.CWeighted(TBL['T'], [1.0] * len(SIGMA8))
        hs = [U.draw(rng) for _ in range(200)]
        out['scale'], out['mu'] = {}, {}
        for c in CASES:
            vals = sorted(pool.map(RB.fe_eval, [(c, h) for h in hs]))
            med = 0.5 * (vals[99] + vals[100])
            out['scale'][c] = med / MED_B[c]
            out['mu'][c] = dict(median_unscaled=med, median=MED_B[c], mu=0.5 * MED_B[c])
            print(c, 'median unscaled', round(med, 4), 'scale', round(out['scale'][c], 4), flush=True)
    SETUP.write_text(json.dumps(out, indent=1))


def run(K, k, nproc):
    # arenas per case at the scaled loads, sharing one table
    st = json.loads(SETUP.read_text())
    install_cases(st['scale'])
    betas = {(r['gen'], tuple(r['pref'])): r['beta'] for r in st['calib']}
    base = LT.CArena(SIGMA8, N, None, 0.0)          # one C++ table per node, shared by the forked workers
    base.betas = betas; base.warm()                  # the weighted tables do not depend on the case: built once (~14 GB)
    for c in CASES:
        ar = LT.CArena.__new__(LT.CArena); ar.__dict__.update(base.__dict__)
        ar.obj, ar.mu = RB.make_obj(c + '_t'), st['mu'][c]['mu']
        AR[c] = ar
    # this node's slice, minus the runs already recorded
    jobs = [(c, arm, s) for c in CASES for arm in HB.ARMS for s in range(SEEDS)][k::K]
    out = HERE / f"e_runs{'_dry' if DRY else ''}_{platform.node()}.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l); done.add((r['case'], r['arm'], r['seed']))
    jobs = [j for j in jobs if j not in done]
    if os.environ.get('REV') == '1':            # walk the slice from the end (a second node on the same slice)
        jobs = jobs[::-1]
    print(f'{platform.node()}: {len(jobs)} runs (slice {k}/{K}), {nproc} processes', flush=True)
    # run the slice, appending each record as it arrives
    t0 = time.time(); n = 0
    with mp.get_context('fork').Pool(nproc) as pool, out.open('a') as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + '\n'); f.flush(); n += 1
            if n % 5 == 0:
                print(f'{n}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'setup':
        setup(int(sys.argv[2]))
    else:
        run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
