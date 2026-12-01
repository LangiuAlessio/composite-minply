"""Lamination-parameter bound on the FE panel: maximise the buckling factor of the relaxed (per-ply mixture)
laminate at N plies, s.t. first frequency >= 600 Hz, balance and the 10% rule (continuous). Every rule that is
not convex (contiguity, disorientation, integrality) is dropped, so the optimum bounds every admissible
laminate of N plies, PROVIDED the factor is concave in the mixture (concavity_check.py: 24/24 chords).

Sequential LP with a trust region and forward-difference gradients. At every iterate x0 the linearisation
lam(x0) + g.(x - x0), maximised over the constraint set with the frequency constraint linearised too (an
outer approximation when f1^2 is concave), is an upper bound on the relaxed optimum; the smallest over the
iterates is reported as UB, the best feasible relaxed value as LB. UB is certified only up to concavity and
gradient error, which the gap UB-LB makes visible. Usage: lp_bound_fe.py ALPHA N CASE [workers]."""
import json, sys, time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from relaxed_fe import CS, blf, f1, HERE
ALPHAS = {'S4': [0, 45, -45, 90], 'S8': [0, 30, -30, 45, -45, 60, -60, 90]}
FMIN, H = 600.0, 1e-3
ITERS = 30


def _job(a):
    x, alpha, case = a
    return blf(x, alpha, CS.CASES[case]) if case != 'f1' else f1(x, alpha) ** 2


def evaluate(pool, X, alpha, case, grad):
    """value (and forward-difference gradient) of lam and f1^2 at X."""
    # point and its forward-perturbed copies
    pts = [X]
    if grad:
        for i in range(X.size):
            Y = X.copy().ravel(); Y[i] += H; pts.append(Y.reshape(X.shape))
    # solve every point in parallel
    jobs = [(p, alpha, case) for p in pts] + [(p, alpha, 'f1') for p in pts]
    v = np.array(pool.map(_job, jobs)); n = len(pts)
    lam, fs = v[0], v[n]
    if not grad:
        return lam, fs, None, None
    return lam, fs, (v[1:n] - lam) / H, (v[n + 1:] - fs) / H


CUTS = False          # set by --cuts: valid linear inequalities for contiguity and disorientation


def _adiff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def constraints(m, alpha, X0):
    """A_ub d <= b_ub, A_eq d = b_eq on d = x - x0 (flattened row-major). With CUTS, every inequality
    added holds for every admissible discrete laminate, so the relaxation stays a relaxation:
    (i) contiguity: in any 4 consecutive plies of the full laminate at most 3 of one orientation;
    (ii) disorientation: adjacent plies a, b with |a - b| > 45 cannot both be fully present,
    x[j,a] + x[j+1,b] <= 1; (iii) the 10% rule with the integer rounding of the half-stack count."""
    p = len(alpha); n = m * p; x0 = X0.ravel()
    Aeq, beq, Aub, bub = [], [], [], []
    for k in range(m):                                           # simplex rows
        r = np.zeros(n); r[k * p:(k + 1) * p] = 1; Aeq.append(r); beq.append(0.0)
    for a in alpha:                                              # balance
        if a > 0 and -a in alpha:
            r = np.zeros(n); r[alpha.index(a)::p] = 1; r[alpha.index(-a)::p] = -1
            Aeq.append(r); beq.append(-(r @ x0))
    import math
    need = math.ceil(math.ceil(0.1 * 2 * m - 1e-9) / 2) if CUTS else 0.1 * m
    for a in (0, 45, -45, 90):                                   # 10% rule
        if a in alpha:
            r = np.zeros(n); r[alpha.index(a)::p] = -1
            Aub.append(r); bub.append(-need + x0[alpha.index(a)::p].sum())
    if CUTS:
        K = list(range(m)) + list(range(m))[::-1]                # full-laminate ply -> half-stack ply
        for j in range(2 * m - 3):                               # contiguity windows
            for ia in range(p):
                r = np.zeros(n)
                for jj in range(j, j + 4):
                    r[K[jj] * p + ia] += 1
                Aub.append(r); bub.append(3 - r @ x0)
        for j in range(2 * m - 1):                               # disorientation
            if K[j] == K[j + 1]:
                continue
            for ia, a in enumerate(alpha):
                for ib, b in enumerate(alpha):
                    if _adiff(a, b) > 45:
                        r = np.zeros(n); r[K[j] * p + ia] = 1; r[K[j + 1] * p + ib] = 1
                        Aub.append(r); bub.append(1 - r @ x0)
    lo, hi = -x0, 1 - x0
    return Aeq, beq, Aub, bub, lo, hi


def lp_step(g, gf, fs, m, alpha, X0, delta, phase1=False):
    """phase1: the iterate violates the frequency constraint; maximise gf.d (raise f1^2) instead."""
    Aeq, beq, Aub, bub, lo, hi = constraints(m, alpha, X0)
    if phase1:
        g = gf
    else:
        Aub = Aub + [-gf]; bub = bub + [fs - FMIN ** 2]           # fs + gf.d >= FMIN^2
    bounds = [(max(l, -delta) if delta else l, min(h, delta) if delta else h) for l, h in zip(lo, hi)]
    r = linprog(-g, A_ub=np.array(Aub) if Aub else None, b_ub=bub if Aub else None, A_eq=np.array(Aeq), b_eq=beq, bounds=bounds,
                method='highs')
    return (r.x, -r.fun) if r.status == 0 else (None, None)


def main():
    global CUTS
    global ITERS
    # parse arguments
    args = [x for x in sys.argv[1:] if x not in ('--cuts', '--long')]; CUTS = '--cuts' in sys.argv
    ITERS = 80 if '--long' in sys.argv else ITERS
    a, N, case = args[0], int(args[1]), args[2]
    workers = int(args[3]) if len(args) > 3 else 9
    alpha, m = ALPHAS[a], N // 2
    out = HERE / f'lp_bound_fe_{a}_N{N}_{case}{"_cuts" if CUTS else ""}.json'
    # uniform mixture as the start
    X = np.full((m, len(alpha)), 1.0 / len(alpha)); delta = 0.25
    Aeq, beq, Aub, bub, lo, hi = constraints(m, alpha, X)        # project the start onto the constraints
    if min(bub) < 0:
        r = linprog(np.zeros(X.size), A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq,
                    bounds=list(zip(lo, hi)), method='highs')
        assert r.status == 0, 'no feasible start: ' + r.message
        X = np.clip(X + r.x.reshape(X.shape), 0, 1)
    # sequential LP with a trust region
    hist, LB, UB, UBF, t0 = [], -1.0, float('inf'), float('inf'), time.time()
    with Pool(workers) as pool:
        lam, fs, g, gf = evaluate(pool, X, alpha, case, True)
        for it in range(ITERS):
            # certificates from the linearisation at the iterate
            _, ub_lin = lp_step(g, gf, fs, m, alpha, X, None)    # certified (given concavity)
            if ub_lin is not None:
                UB = min(UB, lam + ub_lin)
            _, ubf_lin = lp_step(g, gf, fs, m, alpha, X, None, phase1=True)   # cap on f1^2 over the set
            if ubf_lin is not None:
                UBF = min(UBF, fs + ubf_lin)
            if fs >= FMIN ** 2:
                LB = max(LB, lam)
            # trust-region step
            phase1 = fs < FMIN ** 2
            d, gain = lp_step(g, gf, fs, m, alpha, X, delta, phase1)
            # record the iterate
            rec_phase = 'freq' if phase1 else 'blf'
            rec = dict(it=it, phase=rec_phase, lam=lam, f1=float(np.sqrt(fs)), f1_cap=float(np.sqrt(UBF)), LB=LB, UB=UB, delta=delta,
                       t=round(time.time() - t0, 1))
            hist.append(rec)
            print(json.dumps(rec), flush=True)
            json.dump(dict(alpha=a, N=N, case=case, cuts=CUTS, LB=LB, UB=UB, f1_cap=float(np.sqrt(UBF)), hist=hist, X=X.tolist()), open(out, 'w'))
            if d is None or (LB > 0 and (UB - LB) < 1e-3 * LB) or delta < 1e-3:
                break
            # accept the step or shrink the region
            Xn = np.clip(X + d.reshape(X.shape), 0, 1)
            lam_n, fs_n, _, _ = evaluate(pool, Xn, alpha, case, False)
            pred = gain if gain else 1e-12
            ok = (fs_n >= FMIN ** 2 - 1.0 and lam_n > lam - 1e-9) if not phase1 else fs_n > fs
            if ok:
                X = Xn
                delta = min(0.5, delta * (2.0 if ((fs_n - fs) if phase1 else (lam_n - lam)) > 0.75 * pred else 1.0))
                lam, fs, g, gf = evaluate(pool, X, alpha, case, True)
            else:
                delta *= 0.5
    # write the final state
    json.dump(dict(alpha=a, N=N, case=case, cuts=CUTS, LB=LB, UB=UB, f1_cap=float(np.sqrt(UBF)), hist=hist, X=X.tolist()), open(out, 'w'))
    print(f'DONE {a} N={N} {case}: LB {LB:.4f}  UB {UB:.4f}  f1 cap {np.sqrt(UBF):.1f} Hz  ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
