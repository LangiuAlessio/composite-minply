"""Analysis of PREREG_E_2026-10-03.md (thick part, S8 at 100 plies, C++ table). Reads e_runs.jsonl, e_setup.json and,
for HE5, lp_bound_fe_S8_N100_<case>_t_cuts.json. Writes OUTPUT_E_2026-10-03.txt and tab_e.tex."""
import json, math, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fe_analysis_helpers import mw
# load the campaign records
R = [json.loads(l) for l in (HERE / 'e_runs.jsonl').read_text().splitlines()]
# W1 of revision_2026-11/PREREG_REVISION_2026-11-16.md: with REV_RUNS=<runs_E.jsonl> the runs are those of
# run_revision.py, with the verification INSIDE the loop: best, first hit, trace and inadmissible share come from there
# and the post-hoc correction below is not applied (no spurious value is left to correct); generation times are those
# of e_runs.jsonl, since the verified runs are timed on different machines.
import os
REVF = os.environ.get('REV_RUNS')
if REVF:
    V = {(v['case'], v['arm'], v['seed']): v for v in map(json.loads, Path(REVF).read_text().splitlines())}
    for r in R:
        v = V[(r['case'], r['arm'], r['seed'])]
        r.update({k: v[k] for k in ('best', 'first_abs', 'trace', 'infeasible', 'evals')})
# setup and constants
SET = json.loads((HERE / 'e_setup.json').read_text())
CASES = ('c1_axial', 'c2_side', 'c3_combo')
ARMS = ('GA-U', 'GA-G', 'ACO-U', 'ACO-G', 'PSO-U', 'PSO-G', 'DGA-F', 'DGA-D')
MISS = 689
# Declared post-hoc correction (as in campaign B): runs whose final value fails the scale invariant of the
# verification layer (recover_e.py replays them; EVERY replayed value that fails is excluded, not only the last: 2*BLF(2F)/BLF(F) != 1) are spurious eigenvalues; the run keeps the
# best value before the spurious solve, and its first hit of BLF >= 4 is recomputed without it.
REC = [x for f in ('recover_e.json', 'recover_e2.json') if (HERE / f).exists() for x in json.loads((HERE / f).read_text())]
SPURIOUS = {(x['case'], x['arm'], x['seed']) for x in REC
            if x['hits'] and abs(x['invariant'][0]['ratio'] - 1) > 0.01 and abs(x['hits'][0][1] - x['best']) < 1e-9}
if REVF:
    SPURIOUS = set()
# apply the correction to the spurious runs
CORRECTED = []
for r in R:
    if (r['case'], r['arm'], r['seed']) in SPURIOUS:
        bad_vals = [f for x in REC if (x['case'], x['arm'], x['seed']) == (r['case'], r['arm'], r['seed'])
                    for (h, f), v in zip(x['hits'], x['invariant']) if abs(v['ratio'] - 1) > 0.01]
        tr = [t for t in r['trace'] if t[1] < r['best'] - 1e-12 and not any(abs(t[1] - f) < 1e-9 for f in bad_vals)]
        old = r['best']; r['best'] = tr[-1][1] if tr else -1.0; r['trace'] = tr
        r['first_abs'] = next((e for e, v in tr if v >= 4.0), None)
        CORRECTED.append((r['case'], r['arm'], r['seed'], old, r['best']))
# per-run measures
rs = lambda c, a: sorted((r for r in R if r['case'] == c and r['arm'] == a), key=lambda r: r['seed'])
assert len(R) == 480 and all(len(rs(c, a)) == 20 for c in CASES for a in ARMS), 'incomplete campaign'
M2 = lambda r: r['first_abs'] if r['first_abs'] is not None else MISS
M3 = lambda r: 1000 * r['gen_time'] / max(1, r['children'])
inad = lambda r: r['infeasible'] / r['evals']
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); res = [0] * len(ps); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(ps) - k) * ps[i])); res[i] = run
    return res
# report header
out = []; P = out.append
scales = ', '.join('%s %.4f' % (c, SET['scale'][c]) for c in CASES)
P('Campaign E: S8, N=100, load scales ' + scales + '; 480 runs')
P('declared correction (spurious eigenvalues, scale invariant failed on replay): ' +
  '; '.join('%s %s seed %d %.4f -> %.4f' % x for x in sorted(CORRECTED)))
# HE1 and HE2 for each family
for fam in ('GA', 'ACO', 'PSO'):
    for name, fn, alt in (('HE1 M2\'', M2, 'less'), ('HE2 M4', lambda r: r['best'], 'greater')):
        ps = [mw([fn(r) for r in rs(c, fam + '-G')], [fn(r) for r in rs(c, fam + '-U')], alt)[2] for c in CASES]
        ph = holm(ps); ok = sum(q < 0.05 for q in ph)
        P(f"{name} {fam}: p_Holm " + ', '.join(f'{c} {q:.2g}' for c, q in zip(CASES, ph))
          + f"  -> {'CONFIRMED' if ok >= 2 else 'NOT confirmed'} ({ok}/3)")
P('HE3 DGA-D vs DGA-F')
for c in CASES:
    ratio = st.median(M3(r) for r in rs(c, 'DGA-F')) / st.median(M3(r) for r in rs(c, 'DGA-D'))
    p2 = mw([M2(r) for r in rs(c, 'DGA-D')], [M2(r) for r in rs(c, 'DGA-F')], 'two-sided')[2]
    p4 = mw([r['best'] for r in rs(c, 'DGA-D')], [r['best'] for r in rs(c, 'DGA-F')], 'two-sided')[2]
    P(f"  {c}: gen time ratio F/D {ratio:.1f}x ({'>=10x MET' if ratio >= 10 else 'criterion NOT met'}); "
      f"M2' p={p2:.3g}; M4 p={p4:.3g} (median D {st.median(r['best'] for r in rs(c,'DGA-D')):.4f}, F {st.median(r['best'] for r in rs(c,'DGA-F')):.4f})")
P('HE4 inadmissible share (M1) and ranking by median M4')
for c in CASES:
    P(f"  {c}: " + '; '.join(f"{a} {100*st.mean(inad(r) for r in rs(c,a)):.1f}%" for a in ARMS))
    P(f"    ranking: " + ' > '.join(f"{a} {st.median(r['best'] for r in rs(c,a)):.3f}" for a in sorted(ARMS, key=lambda a: -st.median(r['best'] for r in rs(c, a)))))
P('HE5 LP bound with cuts at N=100 (scaled loads)')
ub = {}
ABOVE = []
# runs above the bound explained after the check (recover_d.py): (case, arm, seed) -> reason
DECLARED = {}
# compare each case's runs with its LP bound
for c in CASES:
    f = HERE / f'lp_bound_fe_S8_N100_{c}_t_cuts.json'
    if f.exists():
        b = json.loads(f.read_text())
        f2 = HERE / f'lp_bound_fe2_S8_N100_{c}_t_cuts.json'      # two eigenvalues: tighter where modes cross
        if f2.exists():
            b2 = json.loads(f2.read_text()); b = dict(b, LB=max(b['LB'], b2['LB']), UB=min(b['UB'], b2['UB']))
        ub[c] = b['UB']; best = max(r['best'] for r in R if r['case'] == c)
        P(f"  {c}: bound LB {b['LB']:.4f} UB {b['UB']:.4f}; best run {best:.4f} = {math.floor(1000*best/b['UB'])/10:.1f}% of bound")
        for r in R:
            if r['case'] == c and r['best'] > b['UB'] + 1e-6 and (c, r['arm'], r['seed']) not in DECLARED:
                ABOVE.append((c, r['arm'], r['seed'], r['best']))
    else:
        P(f"  {c}: bound not available")
if ABOVE:
    P('CANARY: runs above the bound, not explained: ' + '; '.join('%s %s seed %d %.4f' % x for x in ABOVE))
# write the text report
txt = '\n'.join(out); print(txt); (HERE / ('OUTPUT_E_REV_2026-11-18.txt' if REVF else 'OUTPUT_E_2026-10-03.txt')).write_text(txt + '\n')
# LaTeX table: one row per case and arm
CN = {'c1_axial': 'axial', 'c2_side': 'shear', 'c3_combo': 'combined'}
NAME = {'GA-U': 'GA', 'GA-G': 'G-GA', 'ACO-U': 'ACO', 'ACO-G': 'G-ACO', 'PSO-U': 'PSO', 'PSO-G': 'G-PSO', 'DGA-F': 'DGA', 'DGA-D': 'DGA+Draw'}
lines = []
for i, c in enumerate(CASES):
    for j, a in enumerate(ARMS):
        x = rs(c, a); m2 = st.median(M2(r) for r in x); hits = sum(r['first_abs'] is not None for r in x)
        lab = CN[c] if j == 0 else ''
        im = 100 * st.mean(inad(r) for r in x)
        ims = '$0$' if im == 0 else '$%.1f\\%%$' % im
        m2s = ('$%.0f$' % m2) if m2 < MISS else '$>688$'
        lines.append('%s & %s & %s & $%d/20$ & %s & $%.3f$ & $%.2f$ \\\\' % (
            lab, NAME[a], ims, hits, m2s, st.median(r['best'] for r in x), st.median(M3(r) for r in x)))
    if i < 2:
        lines.append(r'\midrule')
(HERE / ('tab_e.tex' if REVF else 'tab_e_2026-10.tex')).write_text('% generated by e_analysis.py\n' + r'''\begin{tabular}{ll rrrrr}
\toprule
case & heuristic & inadm. & hits & evals & best & gen.\\
\midrule
''' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
assert not ABOVE, 'runs above the bound not explained: see OUTPUT'
