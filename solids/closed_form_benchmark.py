"""E4 (design questions G2/G7): how much the language shortens a heuristic search.

Pre-registered in the E4 pre-registration of the companion work (not in this bundle), with amendment 1.
Le Riche-Haftka closed-form buckling benchmark, symmetric laminates, N=48, Sigma4 and Sigma8,
two load cases; four ways of handling the constraints inside the SAME genetic algorithm.
Output: e4_runs.json (one record per run, with the trace of the best compliant value).
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from lang import SIGMA4, SIGMA8, Spec, Language, build_dfa, adiff        # noqa: E402
from optimisers.constrained_search import repair, gen_guided           # noqa: E402

N = 48
M = N // 2
POP, ELITE, PMUT, BUDGET, SEEDS = 20, 2, 0.3, 2000, 30
E1, E2, NU12, G12, TPLY = 125100.0, 7840.0, 0.3, 4600.0, 0.127
A_LEN, B_LEN = 508.0, 127.0
CASES = {'L1': (175.0, 43.75), 'L2': (100.0, 100.0)}
PMAX = 5                                   # highest mode index p (amendment 2 of the pre-registration)
ALPHAS = {'S4': SIGMA4, 'S8': SIGMA8}

# ---- objective ------------------------------------------------------------------------
_nu21 = NU12 * E2 / E1
_d = 1 - NU12 * _nu21
Q11, Q22, Q12, Q66 = E1 / _d, E2 / _d, NU12 * E2 / _d, G12


def qbar(th):
    c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
    c2, s2 = c * c, s * s
    return (Q11 * c2 * c2 + 2 * (Q12 + 2 * Q66) * s2 * c2 + Q22 * s2 * s2,
            Q11 * s2 * s2 + 2 * (Q12 + 2 * Q66) * s2 * c2 + Q22 * c2 * c2,
            (Q11 + Q22 - 4 * Q66) * s2 * c2 + Q12 * (s2 * s2 + c2 * c2),
            (Q11 + Q22 - 2 * Q12 - 2 * Q66) * s2 * c2 + Q66 * (s2 * s2 + c2 * c2))


QB = {a: qbar(a) for a in set(SIGMA4) | set(SIGMA8)}
# half-stack from the outer surface (ply 0) to the mid-plane: z from h/2 down to 0
_H2 = N * TPLY / 2
ZW = [(2.0 / 3.0) * ((_H2 - k * TPLY) ** 3 - (_H2 - (k + 1) * TPLY) ** 3) for k in range(M)]


def blf(h, Nx, Ny):
    # bending stiffnesses of the half-stack
    D11 = D22 = D12 = D66 = 0.0
    for k, a in enumerate(h):
        q = QB[a]
        w = ZW[k]
        D11 += q[0] * w
        D22 += q[1] * w
        D12 += q[2] * w
        D66 += q[3] * w
    # minimum over the buckling modes
    best = float('inf')
    for p in range(1, PMAX + 1):          # modes up to 5, as in Le Riche's thesis (amendment 2)
        for q in range(1, PMAX + 1):
            pa, qb = (p / A_LEN) ** 2, (q / B_LEN) ** 2
            v = math.pi ** 2 * (D11 * pa * pa + 2 * (D12 + 2 * D66) * pa * qb + D22 * qb * qb) \
                / (pa * Nx + qb * Ny)
            best = min(best, v)
    return best


# ---- admissibility ------------------------------------------------------------------------
def compliant(h, sp):
    full = list(h) + list(h)[::-1]
    return violations(full, h, sp) == 0


def violations(full, h, sp):
    # adjacency and run-length violations
    v = 0
    for i in range(len(full) - 1):
        if adiff(full[i], full[i + 1]) > 45:
            v += 1
    for i in range(len(full) - 3):
        if full[i] == full[i + 1] == full[i + 2] == full[i + 3]:
            v += 1
    # plies missing to the 10% rule and balance
    s = sp.zero()
    for a in h:
        s = sp.step(s, a)
    return v + sp.need(s)          # plies missing to close the 10% rule and balance


# ---- automaton helpers for LANG -------------------------------------------------------------
class Auto:
    def __init__(self, alpha, sp):
        self.S, self.idx, self.trans = build_dfa(alpha)
        self.T = [{b: j for (j, b) in tl} for tl in self.trans]
        self.sp = sp

    def states(self, h):
        """state after each prefix h[:i+1]; None if the prefix is not readable."""
        out = []
        q = self.idx[(h[0], 1)]
        out.append(q)
        for b in h[1:]:
            q = self.T[q].get(b)
            if q is None:
                return None
            out.append(q)
        return out

    def readable_sym(self, h):
        st = self.states(h)
        return st is not None and self.S[st[-1]][1] == 1

    def counters(self, h):
        """counter state after each prefix, exact counts per angle (for the cut test)."""
        out = []
        c = {}
        for a in h:
            c = dict(c)
            c[a] = c.get(a, 0) + 1
            out.append(c)
        return out


def accept_counts(cnt, sp):
    s = sp.zero()
    for a, k in cnt.items():
        for _ in range(k):
            s = sp.step(s, a)
    return sp.accept(s)


# ---- the four arms ----------------------------------------------------------------------------
def run(args):
    # per-run setup
    arm, aname, case, seed, lam_med = args
    alpha = ALPHAS[aname]
    Nx, Ny = CASES[case]
    sp = Spec(alpha, N)
    rng = random.Random(1000003 * seed + 7)
    lang = LANGS.get(aname) if arm == 'LANG' else None
    auto = Auto(alpha, sp)
    mu = 0.5 * lam_med
    stats = dict(evals=0, infeasible=0, best=-1.0, trace=[], gen_time=0.0, attempts=0,
                 children=0, fallbacks=0, clones=0, cuts_found=0)

    def evaluate(h):
        f = blf(h, Nx, Ny)
        stats['evals'] += 1
        if arm in ('PEN', 'REP'):
            v = violations(list(h) + list(h)[::-1], h, sp)
            if v:
                stats['infeasible'] += 1
                return f - mu * v
        if f > stats['best']:
            stats['best'] = f
            stats['trace'].append((stats['evals'], f))
        return f

    def point_or_swap(c, allow_point=True):
        if rng.random() < PMUT:
            if allow_point and rng.random() < 0.5:
                c[rng.randrange(M)] = rng.choice(alpha)
            else:
                i, j = rng.randrange(M), rng.randrange(M)
                c[i], c[j] = c[j], c[i]
        return c

    def onepoint(p1, p2):
        i = rng.randrange(1, M)
        return list(p1[:i]) + list(p2[i:])

    def draw_guided():
        full = None
        while full is None:
            full = gen_guided(alpha, N, rng)
            stats['attempts'] += 1
        return full[:M]

    # init
    t0 = time.perf_counter()
    if arm == 'PEN':
        pop = [[rng.choice(alpha) for _ in range(M)] for _ in range(POP)]
    elif arm == 'REP':
        pop = [repair([rng.choice(alpha) for _ in range(M)], alpha) for _ in range(POP)]
    elif arm in ('REJ', 'REJG'):
        pop = [draw_guided() for _ in range(POP)]
    else:
        pop = [lang.sample(rng) for _ in range(POP)]
    stats['gen_time'] += time.perf_counter() - t0
    # evaluate the initial population
    fit = [evaluate(h) for h in pop]

    def tour():
        i, j = rng.randrange(len(pop)), rng.randrange(len(pop))
        return pop[i] if fit[i] >= fit[j] else pop[j]

    # generational loop until the budget is spent
    while stats['evals'] < BUDGET:
        # carry the elite over
        order = sorted(range(len(pop)), key=lambda k: -fit[k])
        newp = [pop[k] for k in order[:ELITE]]
        newf = [fit[k] for k in order[:ELITE]]
        # fill the generation with children
        while len(newp) < POP and stats['evals'] < BUDGET:
            p1, p2 = tour(), tour()
            # build a child according to the arm
            t0 = time.perf_counter()
            if arm == 'PEN':
                c = point_or_swap(onepoint(p1, p2))
            elif arm == 'REP':
                c = repair(point_or_swap(onepoint(p1, p2)), alpha)
            elif arm in ('REJ', 'REJG'):
                c = None
                for _ in range(200):
                    stats['attempts'] += 1
                    cand = point_or_swap(onepoint(p1, p2))
                    if compliant(cand, sp):
                        c = cand
                        break
                if c is None:
                    stats['fallbacks'] += 1
                    c = draw_guided()
                if arm == 'REJG' and (any(c == x for x in newp) or any(c == x for x in pop)):
                    stats['clones'] += 1          # POST-HOC ablation: same clone guard as LANG,
                    c = draw_guided()             # fresh material from the rejection generator
            else:
                c = lang_child(p1, p2, lang, auto, sp, rng, stats)
                if any(c == x for x in newp) or any(c == x for x in pop):
                    stats['clones'] += 1
                    c = lang.sample(rng)
            # book the child and evaluate it
            stats['gen_time'] += time.perf_counter() - t0
            stats['children'] += 1
            newp.append(c)
            newf.append(evaluate(c))
        pop, fit = newp, newf
    return dict(arm=arm, alpha=aname, case=case, seed=seed, **stats)


def lang_child(p1, p2, lang, auto, sp, rng, stats):
    """Admissible one-point cut (Proposition of the cut) + automaton-checked swap mutation."""
    # prefix states and counters of both parents
    s1, s2 = auto.states(p1), auto.states(p2)
    c1, c2 = auto.counters(p1), auto.counters(p2)
    tot2 = c2[-1]
    # admissible cut points
    cuts = []
    for i in range(1, M):                 # child = p1[:i] + p2[i:]
        if s1[i - 1] != s2[i - 1]:
            continue
        cnt = dict(c1[i - 1])
        for a, k in tot2.items():
            cnt[a] = cnt.get(a, 0) + k - c2[i - 1].get(a, 0)
        if accept_counts(cnt, sp):
            cuts.append(i)
    # cut at a random admissible point, else draw afresh
    if cuts:
        stats['cuts_found'] += 1
        i = rng.choice(cuts)
        c = list(p1[:i]) + list(p2[i:])
    else:
        c = lang.sample(rng)
    # swap mutation, kept only if readable
    if rng.random() < PMUT:
        for _ in range(20):
            i, j = rng.randrange(M), rng.randrange(M)
            if c[i] == c[j]:
                continue
            d = list(c)
            d[i], d[j] = d[j], d[i]
            if auto.readable_sym(d):
                c = d
                break
    return c


LANGS = {}


def main():
    t_all = time.time()
    # build the language of each alphabet
    for aname, alpha in ALPHAS.items():
        t0 = time.time()
        L = Language.build(Spec(alpha, N))
        L.g = None                         # only the completion counts are needed to sample
        LANGS[aname] = L
        print(f'  language {aname} N={N}: {L.total:,} compliant half-stacks, '
              f'built in {time.time()-t0:.1f}s', flush=True)
    # lambda_med per block, from exact draws, fixed before the runs
    lam_med = {}
    for aname in ALPHAS:
        rng = random.Random(4242)
        hs = [LANGS[aname].sample(rng) for _ in range(2000)]
        for case, (Nx, Ny) in CASES.items():
            vals = sorted(blf(h, Nx, Ny) for h in hs)
            lam_med[(aname, case)] = vals[len(vals) // 2]
            print(f'  lambda_med {aname} {case}: {lam_med[(aname, case)]:.4f}', flush=True)
    # run every arm, block and seed in parallel
    arms = tuple(sys.argv[1].split(',')) if len(sys.argv) > 1 else ('PEN', 'REP', 'REJ', 'LANG')
    outname = sys.argv[2] if len(sys.argv) > 2 else 'e4_runs.json'
    jobs = [(arm, a, c, s, lam_med[(a, c)]) for a in ALPHAS for c in CASES
            for arm in arms for s in range(SEEDS)]
    ctx = mp.get_context('fork')
    with ctx.Pool(6) as pool:
        res = []
        for k, r in enumerate(pool.imap_unordered(run, jobs, chunksize=2)):
            res.append(r)
            if (k + 1) % 40 == 0:
                print(f'  {k+1}/{len(jobs)} runs  ({time.time()-t_all:.0f}s)', flush=True)
    # write the runs
    out = dict(meta=dict(N=N, POP=POP, ELITE=ELITE, PMUT=PMUT, BUDGET=BUDGET, SEEDS=SEEDS,
                         cases=CASES, lam_med={f'{a}|{c}': v for (a, c), v in lam_med.items()},
                         date='2026-09-28'), runs=res)
    (HERE / outname).write_text(json.dumps(out))
    print(f'done in {time.time()-t_all:.0f}s -> {outname}')


if __name__ == '__main__':
    main()
