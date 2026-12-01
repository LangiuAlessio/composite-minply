"""Mesh convergence of the cantilever S8R evaluator at 100 plies on the AXIAL and SHEAR cases of campaigns D (Sigma4) and
E (Sigma8), with their scaled loads (d_setup.json / e_setup.json 'scale'); the combined case is in
mesh_study_A2*.json.
Laminates per (alphabet, case): the exact rounding (Viterbi on the C++ table) of the bound solution X of
lp_bound_fe_<S>_N100_<case>_t_cuts.json, and two exact uniform draws (seed 7). Meshes 20x10 (the campaigns') .. 120x60,
equal tip forces as in the paper.        python mesh_study_thick.py  -> mesh_study_thick.json"""
import json, random, sys
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'lamtable')); sys.path.insert(0, str(HERE))
import numpy as np
import lamtable_py as LT
import fe_panels as FP

ALPHA = {'S4': (0, 45, -45, 90), 'S8': (0, 30, -30, 45, -45, 60, -60, 90)}
SCALE = {'S4': json.loads((HERE / 'd_setup.json').read_text())['scale'],
         'S8': json.loads((HERE / 'e_setup.json').read_text())['scale']}
BASE = {'c1_axial': (-2400.0, 0.0), 'c2_side': (0.0, 4900.0)}          # constrained_search.CASES
MESHES = [(20, 10), (40, 20), (60, 30), (80, 40), (120, 60)]
PAR = {(20, 10): 8, (40, 20): 8, (60, 30): 6, (80, 40): 4, (120, 60): 2}


def laminates():
    out = []
    # per alphabet: the bound rounding and two uniform draws for each case
    for s, alpha in ALPHA.items():
        T = LT.CTable(list(alpha), 100); U = LT.CWeighted(T, [1.0] * len(alpha)); rng = random.Random(7)
        for case in BASE:
            X = np.asarray(json.loads((HERE / f'lp_bound_fe_{s}_N100_{case}_t_cuts.json').read_text())['X'])
            out.append((s, case, 'bound rounding', list(LT.viterbi(T, np.maximum(X, 1e-300)))))
            out += [(s, case, f'uniform draw {k}', list(U.draw(rng))) for k in range(2)]
        del U, T
    return out


def job(arg):
    i, (s, case, kind, half), (nx, ny) = arg
    Px, Py = (SCALE[s][case] * v for v in BASE[case])
    return i, f'{nx}x{ny}', FP.blf(half, a=100.0, b=50.0, nx=nx, ny=ny, t=0.1, supports='cantilever', Px=Px, Py=Py)


if __name__ == '__main__':
    L = laminates(); res = []
    # solve every laminate on each mesh, writing the results after each mesh
    for m in MESHES:
        with Pool(PAR[m]) as p:
            res += p.map(job, [(i, l, m) for i, l in enumerate(L)])
        out = [dict(alpha=s, case=c, kind=k, plies=2 * len(h), half=h,
                    blf={key: round(v, 4) for j, key, v in res if j == i}) for i, (s, c, k, h) in enumerate(L)]
        (HERE / 'mesh_study_thick.json').write_text(json.dumps(out, indent=1))
        for r in out:
            print(r['alpha'], r['case'], f"{r['kind']:16}", r['blf'], flush=True)
