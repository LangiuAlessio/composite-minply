"""Two-level LP route on the closed-form benchmark (Weaver-Herencia paradigm): (1) LP optimum (xi1*, xi3*)
from lp_bound_cf.json, (2) retrieval of the admissible half-stack whose (xi1, xi3) is nearest to it, done by
the guided colony (G-ACO, every candidate admissible by construction) with objective -distance and the same
budget (2000) and seeds (30) as the CF campaign. Retrieval costs NO buckling evaluation; the buckling factor
of the retrieved laminate is computed once at the end. Writes lp_retrieval_cf.json."""
import json, math, random, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics as H
import closed_form_benchmark as E4
from lang import SIGMA4, SIGMA8, Spec, Language
H3 = sum(E4.ZW)
def xi(h):                                         # same as lp_bound_cf.xi (importing it would rerun it)
    W = [w / H3 for w in E4.ZW]
    return (sum(w * math.cos(math.radians(2 * a)) for w, a in zip(W, h)),
            sum(w * math.cos(math.radians(4 * a)) for w, a in zip(W, h)))
# LP optima of the closed-form benchmark
B = json.loads((HERE / 'lp_bound_cf.json').read_text())['bounds']
out = []
# retrieve the nearest admissible half-stack for each block and seed
for a, alpha in (('S4', SIGMA4), ('S8', SIGMA8)):
    L = Language.build(Spec(alpha, 48)); L.g = None
    for c, (Nx, Ny) in E4.CASES.items():
        b = next(r for r in B if r['alpha'] == a and r['case'] == c)
        for seed in range(30):
            best = {'d': float('inf'), 'h': None}
            def obj(h):
                x1, x3 = xi(h); d = math.hypot(x1 - b['xi1'], x3 - b['xi3'])
                if d < best['d'] and not E4.violations(list(h) + list(h)[::-1], h, ar.sp):
                    best.update(d=d, h=list(h))
                return -d
            # arena with the distance objective
            ar = H.Arena.__new__(H.Arena)
            ar.alpha, ar.N, ar.m, ar.sp, ar.lang = list(alpha), 48, 24, Spec(alpha, 48), L
            ar.auto = E4.Auto(list(alpha), ar.sp); ar.obj = obj; ar.mu = 1.0
            H.run(ar, 'GACO', seed, 2000)
            out.append(dict(alpha=a, case=c, seed=seed, dist=best['d'], blf=E4.blf(best['h'], Nx, Ny),
                            bound=b['bound'], h=best['h']))
        # summary of the block
        v = [r['blf'] for r in out if r['alpha'] == a and r['case'] == c]
        print(f"{a} {c}: LP+retrieval median {st.median(v):.3f} best {max(v):.3f} "
              f"({100*st.median(v)/b['bound']:.1f}% / {100*max(v)/b['bound']:.1f}% of bound), "
              f"median dist {st.median(r['dist'] for r in out if r['alpha']==a and r['case']==c):.4f}", flush=True)
# write the result
(HERE / 'lp_retrieval_cf.json').write_text(json.dumps(out))
