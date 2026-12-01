"""Lamination-parameter (LP) upper bound for the closed-form benchmark (Le Riche-Haftka plate, E4).

The objective of E4 ignores D16/D26, so the buckling factor of mode (p,q) is a LINEAR function of the two
flexural lamination parameters (xi1, xi3) = sum_k w_k (cos 2theta_k, cos 4theta_k), w_k the normalised
through-thickness weights; the factor is the minimum over modes, hence concave, and maximising it over the
convex hull of the per-ply points (cos2theta, cos4theta) is a linear programme. The hull is a relaxation of
every manufacturing rule (contiguity, disorientation, balance, 10% rule) and of discreteness of position,
so its optimum is an UPPER BOUND on any laminate of that thickness with those angles.
Canary: the LP-form factor is checked against E4.blf on 2000 random half-stacks before any bound is printed.
Writes lp_bound_cf.json."""
import json, math, random, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import closed_form_benchmark as E4

# lamination-parameter invariants of the lamina
Q11, Q22, Q12, Q66 = E4.Q11, E4.Q22, E4.Q12, E4.Q66
U1 = (3 * Q11 + 3 * Q22 + 2 * Q12 + 4 * Q66) / 8; U2 = (Q11 - Q22) / 2
U3 = (Q11 + Q22 - 2 * Q12 - 4 * Q66) / 8; U4 = (Q11 + Q22 + 6 * Q12 - 4 * Q66) / 8
U5 = (Q11 + Q22 - 2 * Q12 + 4 * Q66) / 8
H3 = sum(E4.ZW)                                   # = h^3/12
MODES = [(p, q) for p in range(1, E4.PMAX + 1) for q in range(1, E4.PMAX + 1)]

def mode_coeffs(Nx, Ny):
    """factor_pq(xi1, xi3) = c0 + c1*xi1 + c3*xi3 for every mode."""
    rows = []
    for p, q in MODES:
        pa, qb = (p / E4.A_LEN) ** 2, (q / E4.B_LEN) ** 2
        k = math.pi ** 2 * H3 / (pa * Nx + qb * Ny)
        # D11 = H3(U1+U2 x1+U3 x3), D22 = H3(U1-U2 x1+U3 x3), D12 = H3(U4-U3 x3), D66 = H3(U5-U3 x3)
        c0 = k * (U1 * pa * pa + 2 * (U4 + 2 * U5) * pa * qb + U1 * qb * qb)
        c1 = k * (U2 * pa * pa - U2 * qb * qb)
        c3 = k * (U3 * pa * pa - 2 * 3 * U3 * pa * qb + U3 * qb * qb)
        rows.append((c0, c1, c3))
    return np.array(rows)

def xi(h):
    W = [w / H3 for w in E4.ZW]
    return (sum(w * math.cos(math.radians(2 * a)) for w, a in zip(W, h)),
            sum(w * math.cos(math.radians(4 * a)) for w, a in zip(W, h)))

def blf_lp(C, x1, x3): return float(np.min(C[:, 0] + C[:, 1] * x1 + C[:, 2] * x3))

def bound(C, angles):
    """max lam s.t. lam <= c0+c1 x1+c3 x3 (all modes), (x1,x3) = sum_j l_j P_j, l >= 0, sum l = 1."""
    P = [(math.cos(math.radians(2 * a)), math.cos(math.radians(4 * a))) for a in angles]
    n = len(P)                                    # variables: lam, l_1..l_n
    A, b = [], []
    for c0, c1, c3 in C:                          # lam - sum_j l_j (c1 P1j + c3 P3j) <= c0
        A.append([1.0] + [-(c1 * p1 + c3 * p3) for p1, p3 in P]); b.append(c0)
    r = linprog([-1.0] + [0.0] * n, A_ub=A, b_ub=b, A_eq=[[0.0] + [1.0] * n], b_eq=[1.0],
                bounds=[(None, None)] + [(0, None)] * n, method='highs')
    assert r.status == 0, r.message
    l = r.x[1:]; x1 = sum(li * p[0] for li, p in zip(l, P)); x3 = sum(li * p[1] for li, p in zip(l, P))
    return r.x[0], x1, x3

# canary of the LP form, then the bound for each alphabet
out = {'canary': {}, 'bounds': []}
rng = random.Random(0)
for case, (Nx, Ny) in E4.CASES.items():
    C = mode_coeffs(Nx, Ny)
    # canary: LP form against the closed form on random half-stacks
    err = 0.0
    for _ in range(2000):
        h = [rng.choice(E4.SIGMA8) for _ in range(E4.M)]
        err = max(err, abs(blf_lp(C, *xi(h)) - E4.blf(h, Nx, Ny)) / E4.blf(h, Nx, Ny))
    out['canary'][case] = err
    assert err < 1e-9, f'canary: LP form differs from E4.blf by {err}'
    # bound for each alphabet and for the continuous one
    for name, ang in (('S4', E4.SIGMA4), ('S8', E4.SIGMA8),
                      ('continuous', [k / 10 for k in range(-900, 901)])):
        lam, x1, x3 = bound(C, ang)
        out['bounds'].append(dict(case=case, alpha=name, bound=lam, xi1=x1, xi3=x3))
# compare with the best and median runs of the campaign
cf = json.loads((HERE / 'cf_runs.json').read_text())['runs']
for r in out['bounds']:
    if r['alpha'] in ('S4', 'S8'):
        xs = [x['best'] for x in cf if x['alpha'] == r['alpha'] and x['case'] == r['case']]
        r['best_found'] = max(xs)
        for arm in ('GACO', 'P1ACO', 'GGA', 'P1GA'):
            v = sorted(x['best'] for x in cf if x['alpha'] == r['alpha'] and x['case'] == r['case'] and x['arm'] == arm)
            r['median_' + arm] = v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])
# write and print the bounds
(HERE / 'lp_bound_cf.json').write_text(json.dumps(out, indent=1))
print('canary max rel err', {k: f'{v:.1e}' for k, v in out['canary'].items()})
for r in out['bounds']:
    extra = '' if 'best_found' not in r else (f"  best found {r['best_found']:.3f} ({100*r['best_found']/r['bound']:.1f}% of bound)"
            f"  median G-ACO {r['median_GACO']:.3f} ({100*r['median_GACO']/r['bound']:.1f}%)")
    print(f"{r['case']} {r['alpha']:>10}: bound {r['bound']:.3f} at xi=({r['xi1']:+.3f},{r['xi3']:+.3f}){extra}")
