"""How sensitive is the certificate of lp_bound_fe2 to the finite-difference gradient? At the final relaxed point
of a run, recompute the certificate with forward differences at steps 1e-3 (as the run) and 4e-3, and with central
differences at 1e-3. Usage: certificate_sensitivity.py ALPHA N CASE [workers] [--cuts]. Writes
certificate_sensitivity_<tag>.json."""
import json, sys
import numpy as np
from multiprocessing import Pool
import lp_bound_fe as B
import lp_bound_fe2 as B2
from relaxed_fe import HERE


def grads(pool, X, alpha, case, h, central):
    # perturbed points around X
    pts = [X]
    for i in range(X.size):
        Y = X.copy().ravel(); Y[i] += h; pts.append(Y.reshape(X.shape))
        if central:
            Z = X.copy().ravel(); Z[i] -= h; pts.append(Z.reshape(X.shape))
    # solve every point in parallel
    v = pool.map(B2._job, [(p, alpha, case) for p in pts] + [(p, alpha, 'f1') for p in pts]); n = len(pts)
    lam = np.array(v[:n]); fs = np.array([r[0] for r in v[n:]])
    # finite-difference gradients
    if central:
        G = (lam[1::2] - lam[2::2]) / (2 * h); gf = (fs[1::2] - fs[2::2]) / (2 * h)
    else:
        G = (lam[1:] - lam[0]) / h; gf = (fs[1:] - fs[0]) / h
    return lam[0], fs[0], G, gf


if __name__ == '__main__':
    # parse arguments and load the final relaxed point
    args = [x for x in sys.argv[1:] if x != '--cuts']; B.CUTS = '--cuts' in sys.argv
    a, N, case = args[0], int(args[1]), args[2]; w = int(args[3]) if len(args) > 3 else 9
    tag = f"{a}_N{N}_{case}{'_cuts' if B.CUTS else ''}"
    X = np.array(json.loads((HERE / f'lp_bound_fe2_{tag}.json').read_text())['X'])
    alpha, m = B.ALPHAS[a], N // 2; res = []
    # certificate for each gradient scheme
    with Pool(w) as pool:
        for h, central in ((1e-3, False), (4e-3, False), (1e-3, True)):
            lam, fs, G, gf = grads(pool, X, alpha, case, h, central)
            _, ub = B2.lp(lam, G, fs, gf, m, alpha, X, None)
            res.append(dict(step=h, central=central, lam1=float(lam[0]), f1=float(np.sqrt(fs)), certificate=ub))
            print(res[-1], flush=True)
    # write the result
    (HERE / f'certificate_sensitivity_{tag}.json').write_text(json.dumps(res, indent=1))
