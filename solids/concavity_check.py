"""Is the buckling factor concave in the per-ply mixture? Chord test on pairs of admissible laminates:
concave => lam(midpoint) >= mean(lam(ends)). Pre-buckling stresses vary with the laminate, so concavity is
not guaranteed by the argument in relaxed_fe; this measures it. Also for f1^2 (guaranteed concave)."""
import json, random, sys
import numpy as np
from multiprocessing import Pool
from relaxed_fe import CS, blf, f1, onehot, HERE
sys.path.insert(0, str(HERE))
from lang import SIGMA8, Spec, Language
S8 = list(SIGMA8)
def job(a):
    x, case = a
    return blf(x, S8, CS.CASES[case]) if case != 'f1' else f1(x, S8) ** 2
if __name__ == '__main__':
    # draw pairs of admissible laminates and their chord points
    L = Language.build(Spec(tuple(S8), 48)); rng = random.Random(11)
    jobs, meta = [], []
    for case in ('c1_axial', 'c2_side', 'c3_combo', 'f1'):
        for _ in range(6):
            h1, h2 = L.sample(rng), L.sample(rng)
            x1, x2 = onehot(h1, S8), onehot(h2, S8)
            for t in (0.0, 0.5, 1.0):
                jobs.append(((1 - t) * x1 + t * x2, case))
            meta.append(case)
    # solve in parallel
    with Pool(8) as p:
        v = p.map(job, jobs)
    # compare the midpoint with the chord
    out = []
    for i, case in enumerate(meta):
        a, mid, b = v[3 * i:3 * i + 3]
        out.append(dict(case=case, ends=[a, b], mid=mid, excess=(mid - (a + b) / 2) / ((a + b) / 2)))
        print(f'{case:9s} ends {a:8.4f} {b:8.4f}  mid {mid:8.4f}  excess over chord {100*out[-1]["excess"]:+6.2f}%')
    # write the result
    json.dump(out, open(HERE / 'concavity_check.json', 'w'), indent=1)
