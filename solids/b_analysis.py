"""Analysis of PREREG_B_2026-09-30.md. Reads b_runs.jsonl; writes OUTPUT_B_2026-10-01.txt and tab_b.tex.

Primary measure M2' = evaluations to the first admissible laminate with BLF >= 4 (miss = 689). Every
Mann-Whitney p is the larger of asymptotic and exact-by-permutation (fe_analysis_helpers.mw); Holm over
the 6 blocks within each family; a hypothesis is confirmed in >= 4 blocks of 6.
"""
import json, statistics as st
from pathlib import Path
from fe_analysis_helpers import mw
HERE = Path(__file__).resolve().parent
# load the campaign records
R = [json.loads(l) for l in (HERE / 'b_runs.jsonl').read_text().splitlines() if l.strip()]
# Declared post-hoc correction (not pre-registered): the run below returns at evaluation 501 a buckling factor
# of 9.974 that the verification layer REJECTS (scale invariant BLF x |F| violated between the nominal and the
# doubled load; recover_b.json), i.e. a spurious eigenvalue. Its M4 is the best value before that solve; M2' is
# unaffected (first admissible BLF >= 4 at evaluation 18). A value-range scan of both
# campaigns finds no other outlier (spurious values inside the normal range would not be visible to it).
SPURIOUS = {('S8', 'c2_side', 'ACO-G', 19): 4.432625}
# replace the spurious best of the affected run
for r in R:
    k = (r['alpha'], r['case'], r['arm'], r['seed'])
    if k in SPURIOUS:
        r['best_reported'] = r['best']; r['best'] = SPURIOUS[k]
        r['trace'] = [(e, v) for e, v in r['trace'] if v <= SPURIOUS[k] + 1e-9]
# campaign constants: budget, blocks, arms, delivered references
B = 688
CASES = (('c1_axial', 48), ('c2_side', 50), ('c3_combo', 54))
BLOCKS = [(a, c) for a in ('S4', 'S8') for c, _ in CASES]
NOF = dict(CASES)
FAM = {'GA': ('GA-U', 'GA-G'), 'ACO': ('ACO-U', 'ACO-G'), 'PSO': ('PSO-U', 'PSO-G')}
ARMS = ('GA-U', 'GA-G', 'ACO-U', 'ACO-G', 'PSO-U', 'PSO-G', 'DGA-F', 'DGA-D')
DELIVERED = {('S4', 'c1_axial'): 4.91, ('S4', 'c2_side'): 4.16, ('S4', 'c3_combo'): 4.28,
             ('S8', 'c1_axial'): 4.90, ('S8', 'c2_side'): 4.21, ('S8', 'c3_combo'): 4.38}

def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0] * len(ps); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(ps) - k) * ps[i])); out[i] = run
    return out

def rs(arm, a, c): return sorted((r for r in R if r['arm'] == arm and r['alpha'] == a and r['case'] == c), key=lambda r: r['seed'])
# per-run measures for every block and arm
M2p = {(a, c, arm): [r['first_abs'] if r['first_abs'] is not None else B + 1 for r in rs(arm, a, c)] for a, c in BLOCKS for arm in ARMS}
M4 = {(a, c, arm): [r['best'] for r in rs(arm, a, c)] for a, c in BLOCKS for arm in ARMS}
M3 = {(a, c, arm): [1000 * r['gen_time'] / max(1, r['children']) for r in rs(arm, a, c)] for a, c in BLOCKS for arm in ARMS}
M1 = {(a, c, arm): st.mean(r['infeasible'] / r['evals'] for r in rs(arm, a, c)) for a, c in BLOCKS for arm in ARMS}
WALL = {(a, c, arm): st.median(r['wall'] for r in rs(arm, a, c)) for a, c in BLOCKS for arm in ARMS}
best = {(a, c): max(r['best'] for r in R if r['alpha'] == a and r['case'] == c) for a, c in BLOCKS}
def e2t(r, t): return next((e for e, v in r['trace'] if v >= t), B + 1)
M2 = {(a, c, arm): [e2t(r, 0.99 * best[(a, c)]) for r in rs(arm, a, c)] for a, c in BLOCKS for arm in ARMS}

# summary table per block and arm
out = []; P = out.append
P(f'Campaign (b), node02, {len(R)} runs, budget {B}, 20 seeds; evals per run {sorted({r["evals"] for r in R})}')
P(f'  {"block":>13} {"arm":>6} {"inadm":>7} {"hit4":>6} {"M2pmed":>6} {"M4med":>7} {"M4max":>7} {"gen ms":>8} {"wall s":>7} {"none":>4}')
for a, c in BLOCKS:
    P(f'  -- {a} {c} (N={NOF[c]}): block best {best[(a, c)]:.4f}; delivered {DELIVERED[(a, c)]}')
    for arm in ARMS:
        x = M2p[(a, c, arm)]; none = sum(v < 0 for v in M4[(a, c, arm)])
        P(f'  {a+" "+c:>13} {arm:>6} {100*M1[(a,c,arm)]:6.1f}% {sum(e <= B for e in x):>3}/20 {st.median(x):>6.0f} '
          f'{st.median(M4[(a,c,arm)]):>7.3f} {max(M4[(a,c,arm)]):>7.3f} {st.median(M3[(a,c,arm)]):>8.3f} {WALL[(a,c,arm)]:>7.0f} {none:>4}')

def family(label, M, xa, ya, alt):
    res = [mw(M[(a, c, xa)], M[(a, c, ya)], alt) for a, c in BLOCKS]
    ph = holm([r[2] for r in res]); k = sum(q < 0.05 for q in ph)
    P(f'\n{label}')
    for (a, c), (pa, pe, _), q in zip(BLOCKS, res, ph):
        P(f'  {a} {c}: p asympt {pa:.2e}  p exact {pe:.2e}  -> Holm(max) {q:.2e}')
    P(f'  -> {"CONFIRMED" if k >= 4 else "NOT confirmed"} ({k}/6)')
    return k
# HB1 and HB2 for each family
verdict = {}
for fam, (u, g) in FAM.items():
    verdict[('HB1', fam)] = family(f"HB1-{fam}: {g} reaches admissible BLF>=4 with fewer evaluations than {u} (M2', one-sided)", M2p, g, u, 'less')
    verdict[('HB2', fam)] = family(f"HB2-{fam}: {g} final best >= {u} (M4, one-sided greater)", M4, g, u, 'greater')
P('\nHB3 delivery GA: DGA-D vs DGA-F')
for a, c in BLOCKS:
    r = st.median(M3[(a, c, 'DGA-F')]) / st.median(M3[(a, c, 'DGA-D')])
    p2 = mw(M2p[(a, c, 'DGA-D')], M2p[(a, c, 'DGA-F')], 'two-sided')[2]
    p4 = mw(M4[(a, c, 'DGA-D')], M4[(a, c, 'DGA-F')], 'two-sided')[2]
    P(f"  {a} {c}: gen ratio F/D {r:.1f}x  M2' p={p2:.3g} (hits D {sum(e<=B for e in M2p[(a,c,'DGA-D')])}, F {sum(e<=B for e in M2p[(a,c,'DGA-F')])})  "
      f"M4 p={p4:.3g} (med D {st.median(M4[(a,c,'DGA-D')]):.3f}, F {st.median(M4[(a,c,'DGA-F')]):.3f})"
      + ('' if a == 'S4' else ('  -> time criterion MET' if r >= 10 else '  -> time criterion NOT met')))
P('\nHB4 ranking by median M4 (descriptive), block best vs delivered at the same N')
for a, c in BLOCKS:
    P(f'  {a} {c}: ' + ' > '.join(f'{arm} {st.median(M4[(a,c,arm)]):.3f}' for arm in sorted(ARMS, key=lambda z: -st.median(M4[(a, c, z)]))))
    who = max(ARMS, key=lambda z: max(M4[(a, c, z)]))
    bestrun = max(rs(who, a, c), key=lambda r: r['best'])
    P(f'      best {best[(a,c)]:.4f} ({who}, seed {bestrun["seed"]}) vs delivered {DELIVERED[(a,c)]} at N={NOF[c]}; '
      f'median of the best arm {st.median(M4[(a,c,who)]):.3f}')
# write the text report
txt = '\n'.join(out); print(txt); (HERE / 'OUTPUT_B_2026-10-01.txt').write_text(txt + '\n')

# ---- tab_b.tex (generated; one table per alphabet, the manuscript \input's both) -------------------
NAME = {'GA-U': 'GA', 'GA-G': 'G-GA', 'ACO-U': 'ACO', 'ACO-G': 'G-ACO', 'PSO-U': 'PSO', 'PSO-G': 'G-PSO',
        'DGA-F': 'DGA', 'DGA-D': 'DGA+Draw'}
HEAD = r'''\begin{tabular}{l rrr rrr rrr r}
\toprule
& \multicolumn{3}{c}{axial, $N=48$} & \multicolumn{3}{c}{shear, $N=50$} & \multicolumn{3}{c}{combined, $N=54$} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
& \textbf{inadm.\,(\%)} & \boldmath$\ge4$ & \textbf{best} & \textbf{inadm.\,(\%)} & \boldmath$\ge4$ & \textbf{best} & \textbf{inadm.\,(\%)} & \boldmath$\ge4$ & \textbf{best} & \textbf{gen.}\\
\midrule
'''
# one LaTeX table per alphabet
for a in ('S4', 'S8'):
    lines = [f'% generated by b_analysis.py from b_runs.jsonl (alphabet {a})', HEAD.rstrip('\n')]
    for k, arm in enumerate(ARMS):
        cells = []
        for c, _ in CASES:
            inad = 100 * M1[(a, c, arm)]
            cells += ['$0$' if inad == 0 else f'${inad:.0f}$', f'${sum(e <= B for e in M2p[(a, c, arm)])}$',
                      f'${st.median(M4[(a, c, arm)]):.3f}$']
        g = st.median(v for c, _ in CASES for v in M3[(a, c, arm)])
        sep = '\\addlinespace[2pt]\n' if k in (2, 4, 6) else ''
        lines.append(sep + f'{NAME[arm]} & ' + ' & '.join(cells) + (f' & ${g:.2f}$ \\\\' if g < 10 else f' & ${g:.0f}$ \\\\'))
    lines += [r'\bottomrule', r'\end{tabular}']
    (HERE / f'tab_b_{a}.tex').write_text('\n'.join(lines) + '\n')

# ---- tab_b_m2.tex: the secondary measure M2 (evaluations to 99% of the block best), pre-registered ---
lines = ['% generated by b_analysis.py: M2 = runs reaching 99% of the block best / median evaluations to it',
         r'\begin{tabular}{l rr rr rr rr rr rr}', r'\toprule',
         r'& \multicolumn{6}{c}{$\Sigma_4$} & \multicolumn{6}{c}{$\Sigma_8$}\\',
         r'\cmidrule(lr){2-7}\cmidrule(lr){8-13}',
         r'& \multicolumn{2}{c}{axial} & \multicolumn{2}{c}{shear} & \multicolumn{2}{c}{combined} & \multicolumn{2}{c}{axial} & \multicolumn{2}{c}{shear} & \multicolumn{2}{c}{combined}\\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}',
         r'& ' + ' & '.join(['hits & evals'] * 6) + r'\\',
         r'\midrule']
for arm in ARMS:
    cells = []
    for a in ('S4', 'S8'):
        for c, _ in CASES:
            x = M2[(a, c, arm)]; h = sum(e <= B for e in x); m = st.median(x)
            cells += [f'${h}$', '$>688$' if m > B else f'${m:.0f}$']
    lines.append(f'{NAME[arm]} & ' + ' & '.join(cells) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
(HERE / 'tab_b_m2.tex').write_text('\n'.join(lines) + '\n')
P('\nM2 (secondary, pre-registered): DGA-D vs DGA-F, two-sided')
for a, c in BLOCKS:
    p = mw(M2[(a, c, 'DGA-D')], M2[(a, c, 'DGA-F')], 'two-sided')[2]
    P(f"  {a} {c}: hits D {sum(e<=B for e in M2[(a,c,'DGA-D')])}, F {sum(e<=B for e in M2[(a,c,'DGA-F')])}, p={p:.3g}")
# rewrite the report with the M2 section
txt = '\n'.join(out); (HERE / 'OUTPUT_B_2026-10-01.txt').write_text(txt + '\n')
