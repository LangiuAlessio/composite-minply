"""Campaign D of PREREG_D_2026-10-02.md: the thick part, S4 at 100 plies, the arms of campaign B, loads
scaled per case so that the median buckling factor of 200 exact draws equals that of campaign B.
    setup (once, writes d_setup.json):      python run_d.py setup NPROC
    runs on node k of K (d_runs_<host>.jsonl): python run_d.py run K k NPROC
DRY=1: 20 evaluations, 1 seed, separate files. REV=1: the slice in reverse order, so that a second node can
work on a slice from the other end; a run is deterministic from its seed, so a run done twice must coincide."""
import json, multiprocessing as mp, os, platform, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics_b as HB
import run_b as RB
from lang import SIGMA4
from optimisers import constrained_search as CS

DRY = os.environ.get('DRY') == '1'
BUDGET, SEEDS = (20, 1) if DRY else (688, 20)
N, A = 100, 'S4'
CASES = ('c1_axial', 'c2_side', 'c3_combo')
MED_B = {'c1_axial': 2.243472, 'c2_side': 2.972079, 'c3_combo': 2.733796}   # b_setup.json, S4
SETUP = HERE / ('d_setup_dry.json' if DRY else 'd_setup.json')
AR = {}


def install_cases(scale):
    for c in CASES:
        CS.CASES[c + '_t'] = {k: (v * scale[c] if k in ('axial', 'side', 'torsion') else v) for k, v in CS.CASES[c].items()}


def job(args):
    c, arm, seed = args
    t0 = time.time()
    s = HB.run(AR[c], arm, seed, BUDGET)
    return dict(alpha=A, case=c, N=N, arm=arm, seed=seed, host=platform.node(), wall=round(time.time() - t0, 1), **s)


def setup(nproc):
    # table, then beta calibration and the load scale per case from 200 exact draws
    RB.AR[(A, N)] = HB.Arena(SIGMA4, N, None, 0.0)
    keys = [(A, N, gen, pref) for gen, seeds in (('dga', HB.DGA_SEEDS), ('ga', HB.GA_SEEDS), ('pso', HB.PSO_SEEDS))
            for pref in seeds if pref]
    out = {'N': N, 'alpha': A, 'host': platform.node()}
    with mp.get_context('fork').Pool(nproc) as pool:
        out['calib'] = pool.map(RB.calib_job, keys, chunksize=1)
        rng = random.Random(4242); hs = [RB.AR[(A, N)].L.sample(rng) for _ in range(200)]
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
    base = HB.Arena(SIGMA4, N, None, 0.0)
    for c in CASES:
        ar = HB.Arena.__new__(HB.Arena); ar.__dict__.update(base.__dict__)
        ar.obj, ar.betas, ar._w, ar.mu = RB.make_obj(c + '_t'), betas, {}, st['mu'][c]['mu']
        ar.warm(); AR[c] = ar
    # this node's slice, minus the runs already recorded
    jobs = [(c, arm, s) for c in CASES for arm in HB.ARMS for s in range(SEEDS)][k::K]
    out = HERE / f"d_runs{'_dry' if DRY else ''}_{platform.node()}.jsonl"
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
