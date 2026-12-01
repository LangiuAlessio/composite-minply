"""Supplementary tables of the mesh study of the cantilever S8R evaluator (equal tip forces, as in the campaigns):
    tab_mesh_delivered.tex  the six delivered laminates (48-54 plies), 20x10 .. 120x60   <- mesh_study_paper.json
    tab_mesh_thick.tex      100-104 plies, campaigns D/E loads                           <- mesh_study_A2.json, mesh_study_A2b.json
                                                                                            (combined, 104 plies), mesh_study_thick.json
                                                                                            (axial and shear, 100 plies)
The json come from mesh_study_{paper,A2,A2b}.py and mesh_study_thick.py (here).
Also prints the ranges quoted in the text.      python make_tab_mesh.py"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
M = ['20x10', '40x20', '60x30', '80x40', '120x60']
CASE = {'C1': 'axial', 'C2': 'shear', 'C3': 'combined', 'c1_axial': 'axial', 'c2_side': 'shear', 'c3_combo': 'combined'}
SET = {'S4': r'$\Sigma_4$', 'S8': r'$\Sigma_8$'}
KIND = {'DGA-F verified': 'GA design, passed the screen', 'TLR viterbi failed fine': 'bound, rounded',
        'TLR LP-GA failed fine': 'bound, LP-GA', 'bound rounding': 'bound, rounded',
        'uniform draw 0': 'uniform draw', 'uniform draw 1': 'uniform draw'}


def cell(v):
    return f'{v:.3f}' if v is not None else '--'


def drop(b):
    last = [k for k in M if k in b][-1]
    return 100.0 * (b[last] / b['20x10'] - 1.0), last


def rows_delivered():
    out = []
    for r in json.loads((HERE / 'mesh_study_paper.json').read_text()):
        d, _ = drop(r['blf'])
        out.append((CASE[r['case']], SET[r['alpha']], r['plies'], '', [r['blf'].get(k) for k in M], d))
    return out


def rows_thick():
    out = []
    a2 = json.loads((HERE / 'mesh_study_A2.json').read_text())
    a2b = {tuple(r['equal']['20x10'] for _ in [0]): r['equal'] for r in json.loads((HERE / 'mesh_study_A2b.json').read_text())}
    for r in a2:
        b = dict(r['blf'])
        ext = a2b.get((b['20x10'],))
        if ext:
            b.update(ext)
        d, last = drop(b)
        out.append(('combined', SET[r['cell'][3:]], 104, KIND[r['kind']], [b.get(k) for k in M], d))
    p = HERE / 'mesh_study_thick.json'
    if p.exists():
        for r in json.loads(p.read_text()):
            d, _ = drop(r['blf'])
            out.append((CASE[r['case']], SET[r['alpha']], r['plies'], KIND[r['kind']], [r['blf'].get(k) for k in M], d))
    return out


def table(rows, kind_col):
    head = 'Case & Set & Plies & ' + ('Laminate & ' if kind_col else '') + ' & '.join(
        k.replace('x', r'$\times$') for k in M) + r' & $\Delta$ [\%] \\'
    L = [r'\begin{tabular}{@{}ll r' + ('l' if kind_col else '') + 'r' * len(M) + r'r@{}}', r'\toprule', head, r'\midrule']
    for c, s, n, k, v, d in rows:
        L.append(f'{c} & {s} & {n} & ' + (f'{k} & ' if kind_col else '') + ' & '.join(cell(x) for x in v) + f' & ${d:+.1f}$ ' + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    # build both tables
    dl, th = rows_delivered(), rows_thick()
    (HERE / 'tab_mesh_delivered.tex').write_text(table(dl, False))
    (HERE / 'tab_mesh_thick.tex').write_text(table(th, True))
    # ranges quoted in the text
    print('delivered: max |drop| %.3f %%' % max(abs(r[5]) for r in dl))
    for case in ('axial', 'shear', 'combined'):
        for grp, keys in (('screen/draw', ('GA design, passed the screen', 'uniform draw')), ('bound', ('bound, rounded', 'bound, LP-GA'))):
            ds = [r[5] for r in th if r[0] == case and r[3] in keys]
            if ds:
                print(f'{case:9} {grp:12} n={len(ds)} drop {min(ds):+.1f} .. {max(ds):+.1f} %')
