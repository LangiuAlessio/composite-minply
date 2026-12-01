"""lp_bound_fe with the two lowest buckling eigenvalues linearised separately AND an adaptive margin on the
frequency cut of the trust-region step. Written for S8 shear at 48 plies, where lp_bound_fe stalls (LB 3.898,
certificate 4.003): the cause is NOT coincident modes (lam2 = 8.97 there) but the active frequency constraint,
whose linearisation overestimates the concave f1^2, so every step lands just below 600 Hz and is rejected.
The margin grows by the deficit of a rejected step and halves on an accepted one; the certificate is computed
without it. The factor
is min(lam1, lam2); each is linearised from its own finite-difference gradient and the LP maximises t subject to
t <= lam_i + g_i.d (both), the frequency cut and the same linear constraints and cuts as lp_bound_fe. The
certificate is the same LP without trust region, valid where both branches are concave and their gradients are
supergradients. Usage: lp_bound_fe2.py ALPHA N CASE [workers] [--cuts]"""
import json, re, sys, time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
import lp_bound_fe as B
from relaxed_fe import CS, make_relaxed_deck, solve, f1, HERE


def two(x, alpha, case):
    dat = solve(make_relaxed_deck(x, alpha, CS.CASES[case]))
    v = [float(m) for m in re.findall(r'^\s*[12]\s+([\d.E+\-]+)\s*$', dat, re.M)][:2]
    if len(v) < 2:
        raise RuntimeError('fewer than two eigenvalues')
    return sorted(v)


def _job(a):
    x, alpha, case = a
    return two(x, alpha, case) if case != 'f1' else [f1(x, alpha) ** 2, 0.0]


def evaluate(pool, X, alpha, case, grad):
    # point and its forward-perturbed copies
    pts = [X]
    if grad:
        for i in range(X.size):
            Y = X.copy().ravel(); Y[i] += B.H; pts.append(Y.reshape(X.shape))
    # solve every point in parallel
    v = pool.map(_job, [(p, alpha, case) for p in pts] + [(p, alpha, 'f1') for p in pts]); n = len(pts)
    lam = np.array([r for r in v[:n]]); fs = np.array([r[0] for r in v[n:]])
    if not grad:
        return lam[0], fs[0], None, None
    return lam[0], fs[0], (lam[1:] - lam[0]) / B.H, (fs[1:] - fs[0]) / B.H     # g: (n_var, 2)


def lp(lam, G, fs, gf, m, alpha, X0, delta, mu=0.0):
    # linear constraints, frequency cut with margin, one row per eigenvalue
    Aeq, beq, Aub, bub, lo, hi = B.constraints(m, alpha, X0)
    n = X0.size
    A = [list(r) + [0.0] for r in Aub] + [list(-gf) + [0.0]]
    b = list(bub) + [fs - B.FMIN ** 2 - mu]
    for k in range(2):                                     # t - g_k.d <= lam_k
        A.append(list(-G[:, k]) + [1.0]); b.append(lam[k])
    E = [list(r) + [0.0] for r in Aeq]
    # maximise t over the trust region
    bounds = [(max(l, -delta) if delta else l, min(h, delta) if delta else h) for l, h in zip(lo, hi)] + [(None, None)]
    r = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.array(A), b_ub=b, A_eq=np.array(E), b_eq=beq,
                bounds=bounds, method='highs')
    return (r.x[:n], r.x[n]) if r.status == 0 else (None, None)


def main():
    # parse arguments and warm start
    args = [x for x in sys.argv[1:] if x != '--cuts']; B.CUTS = '--cuts' in sys.argv
    a, N, case = args[0], int(args[1]), args[2]; workers = int(args[3]) if len(args) > 3 else 9
    alpha, m = B.ALPHAS[a], N // 2
    out = HERE / f'lp_bound_fe2_{a}_N{N}_{case}{"_cuts" if B.CUTS else ""}.json'
    start = json.loads((HERE / f'lp_bound_fe_{a}_N{N}_{case}{"_cuts" if B.CUTS else ""}.json').read_text())
    X = np.array(start['X']); delta = 0.05; mu = 0.0                 # warm start from the stalled run
    # sequential LP with a trust region and a frequency margin
    hist, LB, UB, t0 = [], -1.0, float('inf'), time.time()
    with Pool(workers) as pool:
        lam, fs, G, gf = evaluate(pool, X, alpha, case, True)
        for it in range(60):
            # certificate and lower bound at the iterate
            _, ub = lp(lam, G, fs, gf, m, alpha, X, None)
            if ub is not None:
                UB = min(UB, ub)
            if fs >= B.FMIN ** 2:
                LB = max(LB, lam[0])
            # trust-region step and record
            d, t = lp(lam, G, fs, gf, m, alpha, X, delta, mu)
            rec = dict(it=it, mu=mu, lam1=lam[0], lam2=lam[1], f1=float(np.sqrt(fs)), LB=LB, UB=UB, delta=delta,
                       t=round(time.time() - t0, 1))
            hist.append(rec); print(json.dumps(rec), flush=True)
            json.dump(dict(alpha=a, N=N, case=case, cuts=B.CUTS, LB=LB, UB=UB, hist=hist, X=X.tolist()), open(out, 'w'))
            if d is None or (LB > 0 and UB - LB < 1e-3 * LB) or delta < 1e-4 or it > 0 and mu > 1e5:
                break
            # accept the step, raise the margin or shrink the region
            Xn = np.clip(X + d.reshape(X.shape), 0, 1)
            lam_n, fs_n, _, _ = evaluate(pool, Xn, alpha, case, False)
            if fs_n >= B.FMIN ** 2 and lam_n[0] > lam[0] - 1e-9:
                X = Xn; delta = min(0.25, delta * 1.5); mu *= 0.5
                lam, fs, G, gf = evaluate(pool, X, alpha, case, True)
            elif fs_n < B.FMIN ** 2:
                mu += (B.FMIN ** 2 - fs_n) + 1.0                     # step too optimistic on f1: ask for margin
            else:
                delta *= 0.5
    print(f'DONE {a} N={N} {case}: LB {LB:.4f} UB {UB:.4f} ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
