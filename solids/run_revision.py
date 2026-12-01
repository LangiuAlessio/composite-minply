"""Campaigns B, D and E with the verification layer INSIDE the search loop, and with the best laminates of every
run recorded.

PREREG: revision_2026-11/PREREG_REVISION_2026-11-16.md. Everything else is as in run_b/run_d/run_e:
same arms, seeds, budget (688 evaluations), set-up files (b/d/e_setup.json, read, never rewritten), generators.

Only the objective differs. Every evaluation solves the buckling deck at the nominal load and at twice it
and applies fe/verification.check_scale_invariant (BLF x |F| constant within 1 %). When the two disagree the value
is the lower product (amendment A1 of the PREREG; a fixed penalty of -1.0 would punish correct values whose
CHECK solve skips the lowest mode). A spurious eigenvalue cannot steer the search; the cost is two
solves per evaluation.

Recorded per run, besides the fields of run_b: `top` = the 10 best distinct ADMISSIBLE laminates (half-stacks) with
their verified factor; `rejected` = evaluations where the invariant failed; `corrected` = those where the nominal value was the higher
one (run_b/run_d/run_e would use a spurious value); first 20 logged (index, factor at 1x, factor at 2x).

    runs on node k of K:   CCX_BIN=... nice -n 19 python run_revision.py run B|D|E K k NPROC
    gate (B only):         CCX_BIN=... nice -n 19 python run_revision.py gate NPROC FILE...
DRY=1: 12 evaluations, 1 seed, 1 arm per family, separate files.
"""
import heapq, json, multiprocessing as mp, os, platform, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'experiments'))
import heuristics_b as HB
from optimisers import constrained_search as CS
from fe.verification import check_scale_invariant

DRY = os.environ.get('DRY') == '1'
BUDGET, SEEDS = (12, 1) if DRY else (688, 20)
ARMS = ('GA-G', 'ACO-G', 'PSO-G', 'DGA-F') if DRY else HB.ARMS
CASES = ('c1_axial', 'c2_side', 'c3_combo')
NOF_B = {'c1_axial': 48, 'c2_side': 50, 'c3_combo': 54}
TOPK = 10
OUTDIR = HERE / 'revision_runs'
AR = {}


def bf(h, case, scale=1.0):
    c = dict(CS.CASES[case])
    for k in ('axial', 'side', 'torsion'):
        c[k] = c[k] * scale
    try:
        v = CS.buckling_factor((list(h) + list(h)[::-1], c))
    except Exception:
        return -1.0
    return -1.0 if v is None else v


class Verified:
    """Objective with the scale invariant inside the loop; keeps the run's record. One per run (fresh state)."""
    def __init__(self, case, sp):
        self.case, self.sp = case, sp
        self.n, self.rej, self.corr, self.rej_log, self.top, self.seen = 0, 0, 0, [], [], set()

    def __call__(self, h):
        # Amendment A1 of the PREREG: when the two solves disagree, the value is the LOWER of the two products
        # BLF x |F| (normalised to the nominal load), not -1. An eigen-solver can skip the lowest mode and return a
        # higher one, never return one below it: e.g. the 9.97 laminate (products 10.09/10.04/9.97 at 0.25/0.5/1,
        # drifting, against 4.43267 exact at 2 and 4), and a laminate with 0.97822 exact at 0.25/0.5/1 and 8.67606
        # at 2 and 4, which a -1 rule would reject. `rej` counts disagreements; `corr` those where the nominal
        # value was the higher one, i.e. run_b/run_d/run_e would use a spurious value.
        self.n += 1
        v1 = bf(h, self.case)
        if v1 <= 0:
            return -1.0
        v2 = bf(h, self.case, 2.0)
        p2 = 2.0 * v2
        verdict, _ = check_scale_invariant([(1.0, v1), (2.0, v2)])
        if verdict != 'ok':
            self.rej += 1
            if p2 > 0 and p2 < v1:
                self.corr += 1
            if len(self.rej_log) < 20:
                self.rej_log.append((self.n, round(v1, 6), round(v2, 6)))
            if p2 > 0:
                v1 = min(v1, p2)
        # keep the best distinct admissible laminates
        key = tuple(h)
        if key not in self.seen and not HB.E4.violations(list(h) + list(h)[::-1], h, self.sp):
            self.seen.add(key)
            if len(self.top) < TOPK:
                heapq.heappush(self.top, (v1, key))
            elif v1 > self.top[0][0]:
                heapq.heapreplace(self.top, (v1, key))
        return v1


def job(args):
    camp, c, N, arm, seed = args
    ar = AR[c]
    case = c if camp == 'B' else c + '_t'
    ver = Verified(case, ar.sp)
    ar.obj = ver
    # run, then collect the top list best first
    t0 = time.time()
    s = HB.run(ar, arm, seed, BUDGET)
    top = [dict(bf=round(v, 6), half=list(k)) for v, k in sorted(ver.top, reverse=True)]
    return dict(campaign=camp, alpha=ar_alpha(camp), case=c, N=N, arm=arm, seed=seed, host=platform.node(),
                wall=round(time.time() - t0, 1), rejected=ver.rej, corrected=ver.corr, rejected_log=ver.rej_log, top=top, **s)


def ar_alpha(camp):
    return {'B': None, 'D': 'S4', 'E': 'S8'}[camp]


def build(camp):
    """Arenas exactly as run_b.main / run_d.run / run_e.run build them, objective left to job()."""
    if camp == 'B':
        from lang import SIGMA4, SIGMA8
        st = json.loads((HERE / 'b_setup.json').read_text())
        bl = {}
        for a, alpha in (('S4', SIGMA4), ('S8', SIGMA8)):
            for c, N in NOF_B.items():
                key = (a, N)
                if key not in bl:
                    bl[key] = HB.Arena(alpha, N, None, 0.0)
                betas = {(r['gen'], tuple(r['pref'])): r['beta'] for r in st['calib'] if r['alpha'] == a and r['N'] == N}
                ar = HB.Arena.__new__(HB.Arena); ar.__dict__.update(bl[key].__dict__)
                ar.betas, ar._w, ar.mu = betas, {}, st['mu'][f'{a}|{c}']['mu']
                ar.obj = None; ar.warm(); ar.alpha_name = a
                AR[(a, c)] = ar
        return [('B', a, c, NOF_B[c], arm, s) for a in ('S4', 'S8') for c in CASES for arm in ARMS for s in range(SEEDS)]
    if camp == 'D':
        import run_d as RD
        from lang import SIGMA4
        st = json.loads((HERE / 'd_setup.json').read_text())
        RD.install_cases(st['scale'])
        betas = {(r['gen'], tuple(r['pref'])): r['beta'] for r in st['calib']}
        base = HB.Arena(SIGMA4, 100, None, 0.0)
        for c in CASES:
            ar = HB.Arena.__new__(HB.Arena); ar.__dict__.update(base.__dict__)
            ar.betas, ar._w, ar.mu = betas, {}, st['mu'][c]['mu']
            ar.obj = None; ar.warm(); AR[('S4', c)] = ar
        return [('D', 'S4', c, 100, arm, s) for c in CASES for arm in ARMS for s in range(SEEDS)]
    if camp == 'E':
        import run_e as RE
        from lang import SIGMA8
        st = json.loads((HERE / 'e_setup.json').read_text())
        RE.install_cases(st['scale'])
        betas = {(r['gen'], tuple(r['pref'])): r['beta'] for r in st['calib']}
        base = RE.LT.CArena(SIGMA8, 100, None, 0.0)
        base.betas = betas; base.warm()
        for c in CASES:
            ar = RE.LT.CArena.__new__(RE.LT.CArena); ar.__dict__.update(base.__dict__)
            ar.obj, ar.mu = None, st['mu'][c]['mu']
            AR[('S8', c)] = ar
        return [('E', 'S8', c, 100, arm, s) for c in CASES for arm in ARMS for s in range(SEEDS)]
    raise ValueError(camp)


def job_flat(t):
    camp, a, c, N, arm, seed = t
    AR[c] = AR[(a, c)]
    r = job((camp, c, N, arm, seed))
    r['alpha'] = a
    return r


def run(camp, K, k, nproc):
    # this node's slice, minus the runs already recorded
    jobs = build(camp)[k::K]
    OUTDIR.mkdir(exist_ok=True)
    out = OUTDIR / f"rev_{camp}{'_dry' if DRY else ''}_{platform.node()}.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l); done.add((r['alpha'], r['case'], r['arm'], r['seed']))
    jobs = [j for j in jobs if (j[1], j[2], j[4], j[5]) not in done]
    if os.environ.get('REV') == '1':
        jobs = jobs[::-1]
    print(f'{platform.node()}: campaign {camp}, {len(jobs)} runs (slice {k}/{K}), {nproc} processes', flush=True)
    # run the slice, appending each record as it arrives
    t0 = time.time(); n = 0
    with mp.get_context('fork').Pool(nproc) as pool, out.open('a') as f:
        for r in pool.imap_unordered(job_flat, jobs):
            f.write(json.dumps(r) + '\n'); f.flush(); n += 1
            if n % 5 == 0 or DRY:
                print(f'{n}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


def gate_one(t):
    from recover_b import screen
    case, half = t
    try:
        return case, half, screen(half, case)
    except Exception as exc:  # recorded, never swallowed silently
        return case, half, dict(error=f'{type(exc).__name__}: {exc}')


def gate(nproc, files):
    """Campaign B only: every laminate in the `top` list of every run through the gate of the delivered designs
    (exp3b full_screen: shell stresses and displacement, f1 > 600 Hz, Q < 1) plus the scale invariant."""
    # distinct laminates of every top list of campaign B
    todo = {}
    for fn in files:
        for l in Path(fn).read_text().splitlines():
            r = json.loads(l)
            if r['campaign'] != 'B':
                continue
            for t in r['top']:
                todo[(r['case'], tuple(t['half']))] = None
    # skip the laminates already screened
    out = OUTDIR / f"rev_gate_{platform.node()}.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l); done.add((r['case'], tuple(r['half'])))
    keys = [(c, list(h)) for (c, h) in todo if (c, h) not in done]
    print(f'gate: {len(keys)} laminates, {nproc} processes', flush=True)
    os.environ.setdefault('EXP3_ALLOW_DELAM_FAILURE', '1')
    # screen them, appending each verdict as it arrives
    t0 = time.time(); n = 0
    with mp.get_context('fork').Pool(nproc) as pool, out.open('a') as f:
        for case, half, row in pool.imap_unordered(gate_one, keys):
            f.write(json.dumps(dict(case=case, half=half, screen=row)) + '\n'); f.flush(); n += 1
            if n % 50 == 0:
                print(f'{n}/{len(keys)} ({time.time() - t0:.0f}s)', flush=True)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    elif sys.argv[1] == 'gate':
        gate(int(sys.argv[2]), sys.argv[3:])
    else:
        raise SystemExit(__doc__)
