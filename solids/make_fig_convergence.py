"""fig_convergence_b.{pdf,png}: campaign (b), median (and interquartile band) over 20 seeds of the best admissible buckling factor
against FE evaluations, eight arms, six blocks. Reads b_runs.jsonl with the declared correction of
b_analysis.py (imported), and REFUSES to draw if the final medians differ from the table it illustrates."""
import math, re, statistics as st
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType, not Type 3 (production)
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import b_analysis as BA          # same data, same correction, same arm names
HERE = Path(__file__).resolve().parent
B = BA.B
COL = {'GA': '#0072B2', 'ACO': '#D55E00', 'PSO': '#009E73', 'DGA': '#555555'}   # Okabe-Ito, safe for colour-vision deficiency
MK = {'GA': 'o', 'ACO': 's', 'PSO': '^', 'DGA': 'D'}           # family marker: families stay apart in greyscale
def style(arm):
    fam = arm.split('-')[0]
    guided = arm.endswith('-G') or arm == 'DGA-D'
    return dict(color=COL[fam], ls='-' if guided else (0, (3, 2)), lw=1.6 if guided else 1.2,
                marker=MK[fam], ms=3.5, markevery=(40 + 25 * list(MK).index(fam), 160),
                mfc=COL[fam] if guided else 'white', mew=0.9)
def curve(r):
    y = np.full(B, -np.inf); best = -np.inf; k = 0
    tr = sorted(r['trace'])
    for e in range(1, B + 1):
        while k < len(tr) and tr[k][0] <= e:
            best = max(best, tr[k][1]); k += 1
        y[e - 1] = best
    return y
# one panel per block: median curve and interquartile band of every arm
fig, axes = plt.subplots(2, 3, figsize=(5.5, 4.4), sharex=True)
bad = []
for i, a in enumerate(('S4', 'S8')):
    for j, (c, N) in enumerate(BA.CASES):
        ax = axes[i, j]
        for arm in BA.ARMS:
            Y = np.array([curve(r) for r in BA.rs(arm, a, c)])
            med = np.median(Y, axis=0)
            med = np.where(np.isfinite(med), med, np.nan)
            # interquartile band over the 20 seeds (a run with no admissible laminate yet is -inf)
            q1, q3 = np.percentile(Y, 25, axis=0), np.percentile(Y, 75, axis=0)
            q1, q3 = np.where(np.isfinite(q1), q1, np.nan), np.where(np.isfinite(q3), q3, np.nan)
            ax.fill_between(np.arange(1, B + 1), q1, q3, color=COL[arm.split('-')[0]], alpha=0.13 if style(arm)['ls'] == '-' else 0.07, lw=0)
            ax.plot(np.arange(1, B + 1), med, label=BA.NAME[arm], **style(arm))
            # canary: the curve must end on the table median
            tab = st.median(BA.M4[(a, c, arm)])
            fin = med[-1] if np.isfinite(med[-1]) else -1.0
            if abs(fin - tab) > 1e-9 and not (tab < 0 and not np.isfinite(med[-1])):
                bad.append(f'{a} {c} {arm}: curve ends at {fin}, table median {tab}')
        # reference lines and axes
        ax.axhline(4.0, color='0.3', lw=0.8, ls=':')
        ax.axhline(BA.DELIVERED[(a, c)], color='k', lw=0.8, ls='-.')
        sig = r'$\Sigma_4$' if a == 'S4' else r'$\Sigma_8$'
        ax.set_title(sig + ', ' + {'c1_axial': 'axial', 'c2_side': 'shear', 'c3_combo': 'combined'}[c] + f', $N={N}$', fontsize=9)
        lo = 3.0 if a == 'S4' else 2.8
        ax.set_ylim(lo, max(5.2, BA.DELIVERED[(a, c)] + 0.4) if c == 'c1_axial' else BA.DELIVERED[(a, c)] + 0.5)
        ax.tick_params(labelsize=8)
        ax.set_xticks([0, 200, 400, 600])
        ax.yaxis.set_major_locator(MultipleLocator(0.5)); ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        if i == 1: ax.set_xlabel('FE evaluations', fontsize=8.5)
        if j == 0: ax.set_ylabel('best admissible BLF', fontsize=8.5)
# refuse to draw if any curve disagrees with the table
if bad:
    raise SystemExit('CANARY FAILED: ' + '; '.join(bad))
# shared legend with the two reference lines
h, l = axes[0, 0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h += [Line2D([], [], color='0.3', lw=0.8, ls=':'), Line2D([], [], color='k', lw=0.8, ls='-.')]
l += ['target BLF = 4', 'delivered design']
fig.legend(h, l, loc='lower center', ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01),
           handlelength=2.6, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.09, 1, 1))
# write the figure
for ext in ('pdf', 'png'):
    fig.savefig(HERE / f'fig_convergence_b.{ext}', dpi=300, bbox_inches='tight')
print('canary: final medians = table medians for 48 curves; figure written')
