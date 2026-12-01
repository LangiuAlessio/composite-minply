"""Mesh convergence of the buckling factor on the SIX delivered laminates of the paper (tab:explicitseq),
with the A2 deck (= the paper's evaluator, canary_cantilever_tip.py: identical deck at 20x10) and the paper's load
cases (constrained_search.CASES: c1 axial -2400, c2 side 4900, c3 axial -1500 + side 4900), equal tip forces as in
the paper. Meshes 20x10 (the paper's) .. 120x60.   -> mesh_study_paper.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import fe_panels as FP
CASES = {'C1': (-2400.0, 0.0), 'C2': (0.0, 4900.0), 'C3': (-1500.0, 4900.0)}
LAMS = [  # (case, set, paper BF, half-stack surface -> mid-plane), copied from the manuscript
    ('C1', 'S4', 4.91, '0/0/0/-45/0/0/0/45/0/0/0/45/0/0/0/-45/0/0/0/45/90/90/90/-45'),
    ('C2', 'S4', 4.16, '0/0/0/-45/0/0/0/-45/0/0/0/45/0/0/0/-45/0/0/-45/90/45/90/45/90/45'),
    ('C3', 'S4', 4.28, '0/0/0/-45/0/0/0/-45/0/0/0/-45/0/0/0/45/0/0/0/45/90/90/-45/0/45/90/45'),
    ('C1', 'S8', 4.90, '0/0/0/-30/0/0/0/45/0/0/0/30/0/-45/90/45/0/0/-45/90/45/90/-45/0'),
    ('C2', 'S8', 4.21, '0/0/-45/0/-30/0/0/-30/0/30/0/0/30/0/0/45/90/90/45/90/-45/0/45/90/-45'),
    ('C3', 'S8', 4.38, '0/0/0/-30/0/-30/0/-45/0/0/30/0/-45/0/0/0/45/90/45/90/-45/0/0/30/0/45/90')]
MESHES = [(20, 10), (40, 20), (60, 30), (80, 40), (120, 60)]
PAR = {(20, 10): 8, (40, 20): 8, (60, 30): 6, (80, 40): 4, (120, 60): 2}


def job(arg):
    i, (nx, ny) = arg
    case, _, _, h = LAMS[i]; Px, Py = CASES[case]
    half = [int(x) for x in h.split('/')]
    return i, f'{nx}x{ny}', FP.blf(half, a=100.0, b=50.0, nx=nx, ny=ny, t=0.1, supports='cantilever', Px=Px, Py=Py)


if __name__ == '__main__':
    res = []
    # solve every laminate on each mesh, writing the results after each mesh
    for m in MESHES:
        with Pool(PAR[m]) as p:
            res += p.map(job, [(i, m) for i in range(len(LAMS))])
        out = [dict(case=c, alpha=s, plies=2 * len(h.split('/')), paper_BF=bf,
                    blf={k: round(v, 4) for j, k, v in res if j == i}) for i, (c, s, bf, h) in enumerate(LAMS)]
        (HERE / 'mesh_study_paper.json').write_text(json.dumps(out, indent=1))
        for r in out:
            print(r['case'], r['alpha'], r['plies'], r['paper_BF'], r['blf'], flush=True)
