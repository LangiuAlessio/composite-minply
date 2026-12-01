"""Analysis of PREREG_C_2026-10-01.md. Reads c_runs.jsonl, c_setup.json, screen_lpv.json; HC1 needs FE
(full screen) and is run with --screen on the cluster, writing c_screen.json; without --screen it reads it.
Writes OUTPUT_C_2026-10-01.txt and tab_c.tex."""
import json, math, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fe_analysis_helpers import mw
# load the records and the setup
R = [json.loads(l) for l in (HERE / 'c_runs.jsonl').read_text().splitlines()]
SET = json.loads((HERE / 'c_setup.json').read_text())
ARMS = ('GA-G', 'ACO-G', 'PSO-G', 'DGA-F', 'DGA-D', 'LP-D', 'LP-GA')
BLOCKS = [('S8', 'c1_axial', 46), ('S8', 'c3_combo', 52)]
MISS = 689
out = []; P = out.append
rs = lambda a, c, arm: sorted((r for r in R if r['alpha'] == a and r['case'] == c and r['arm'] == arm), key=lambda r: r['seed'])
# the campaign must be complete
assert len(R) == 280 and all(len(rs(a, c, arm)) == 20 for a, c, _ in BLOCKS for arm in ARMS), 'incomplete campaign'
# ---------------- HC1: full screen of the recorded laminates, best first, up to 40 per block
if '--screen' in sys.argv:
    sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'experiments'))
    from optimisers import constrained_search as CS
    from exp3b_c1_freq_constrained import full_screen
    # screen up to 40 recorded laminates per block, best first
    scr = {}
    for a, c, N in BLOCKS:
        pool = {}
        for arm in ARMS:
            for r in rs(a, c, arm):
                for h, f in r['hits']:
                    pool[tuple(h)] = f
        cand = sorted(pool.items(), key=lambda x: -x[1])[:40]
        rows = []
        for h, f in cand:
            full = list(h) + list(h)[::-1]
            row = full_screen(full, f, CS.CASES[c])
            rows.append(dict(half=list(h), blf=f, f1=row.get('f1_Hz'), feasible=row['feasible'], row=row))
            print(a, c, f'{f:.4f}', 'f1', row.get('f1_Hz'), 'feasible', row['feasible'], flush=True)
            if row['feasible']:
                break
        scr[f'{a}|{c}'] = rows
    # store the screen
    (HERE / 'c_screen.json').write_text(json.dumps(scr, indent=1))
# read the stored screen
SCR = json.loads((HERE / 'c_screen.json').read_text())
P('HC1  first laminate at N-2 that passes the full screen (recorded laminates, best BLF first, up to 40)')
feas = {}
for a, c, N in BLOCKS:
    rows = SCR[f'{a}|{c}']; ok = [x for x in rows if x['feasible']]
    feas[(a, c)] = {tuple(x['half']) for x in ok}
    P(f'  {a} {c} N={N}: tried {len(rows)}, ' + (f"FOUND BLF {ok[0]['blf']:.4f} f1 {ok[0]['f1']:.1f} Hz" if ok else 'none passes'))
    for arm in ARMS:
        n = sum(any(tuple(h) in feas[(a, c)] for h, _ in r['hits']) for r in rs(a, c, arm))
        P(f'      {arm:6s}: {n}/20 runs recorded a laminate that passed')
# ---------------- HC2: LP arms vs guided search arms, M2' and M4, two-sided, Holm over 8 per block
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); res = [0] * len(ps); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(ps) - k) * ps[i])); res[i] = run
    return res
P('\nHC2  LP-D, LP-GA vs GA-G, ACO-G (Mann-Whitney two-sided, p = max(asymptotic, permutation), Holm over 8)')
M2 = lambda r: r['first_abs'] if r['first_abs'] is not None else MISS
# test each LP arm against each guided arm
for a, c, N in BLOCKS:
    tests = []
    for lp in ('LP-D', 'LP-GA'):
        for g in ('GA-G', 'ACO-G'):
            for name, fn in (("M2'", M2), ('M4', lambda r: r['best'])):
                x = [fn(r) for r in rs(a, c, lp)]; y = [fn(r) for r in rs(a, c, g)]
                tests.append((lp, g, name, st.median(x), st.median(y), mw(x, y, 'two-sided')[2]))
    ph = holm([t[-1] for t in tests])
    P(f'  {a} {c} N={N}')
    for t, q in zip(tests, ph):
        P(f'      {t[0]:6s} vs {t[1]:6s} {t[2]:4s}: median {t[3]:.4g} vs {t[4]:.4g}   p_Holm {q:.2g}')
# ---------------- HC3: M4 against the bound
P('\nHC3  final best (M4) as % of the LP bound with cuts')
rows_tex = []
for a, c, N in BLOCKS:
    ub = SET['lp'][f'{a}|{c}']['bound_UB']
    P(f'  {a} {c} N={N}: bound {ub:.4f}')
    for arm in ARMS:
        v = [r['best'] for r in rs(a, c, arm)]; hits = sum(r['first_abs'] is not None for r in rs(a, c, arm))
        m2 = st.median(M2(r) for r in rs(a, c, arm))
        g = st.median(1000 * r['gen_time'] / max(1, r['children']) for r in rs(a, c, arm))
        P(f'      {arm:6s}: median {st.median(v):.4f} ({100*st.median(v)/ub:.1f}%)  max {max(v):.4f} ({100*max(v)/ub:.1f}%)  '
          f'reach BLF>=4 {hits}/20, median evals to it {m2:.0f}, gen {g:.2f} ms')
        rows_tex.append((a, c, N, arm, hits, m2, st.median(v), max(v), ub, g))
# ---------------- HC4
LPV = json.loads((HERE / 'screen_lpv.json').read_text())
P('\nHC4  LP-V (rounded relaxed optimum, one evaluation)')
for k, v in LPV.items():
    P(f"  {k} N={v['N']}: BLF {v['buckling']:.4f}, f1 {v['f1_Hz']:.1f} Hz, feasible {v['feasible']}")
# write the text report
txt = '\n'.join(out); print(txt); (HERE / 'OUTPUT_C_2026-10-01.txt').write_text(txt + '\n')
# LaTeX table: one row per block and arm
CN = {'c1_axial': 'axial', 'c3_combo': 'combined'}
NAME = {'GA-G': 'G-GA', 'ACO-G': 'G-ACO', 'PSO-G': 'G-PSO', 'DGA-F': 'DGA', 'DGA-D': 'DGA+Draw', 'LP-D': 'LP-draw', 'LP-GA': 'LP-GA'}
lines = []
for i, (a, c, N, arm, hits, m2, med, mx, ub, g) in enumerate(rows_tex):
    first = i % len(ARMS) == 0
    lab = f"{CN[c]}, ${N}$" if first else ''
    m2s = f'${m2:.0f}$' if m2 < MISS else r'$>688$'
    lines.append(f"{lab} & {NAME[arm]} & ${hits}/20$ & {m2s} & ${med:.3f}$ & ${mx:.3f}$ & ${math.floor(1000*mx/ub)/10:.1f}\\%$ & ${g:.2f}$ \\\\")
    if i % len(ARMS) == len(ARMS) - 1 and i < len(rows_tex) - 1:
        lines.append(r'\midrule')
(HERE / 'tab_c.tex').write_text('% generated by c_analysis.py\n' + r'''\begin{tabular}{ll rr rrr r}
\toprule
block & heuristic & hits & evals & median & best & of bound & gen.\\
\midrule
''' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
