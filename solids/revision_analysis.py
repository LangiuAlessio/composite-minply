"""Analysis of campaigns B, D, E with the verification INSIDE the loop (run_revision.py,
revision_2026-11/PREREG_REVISION_2026-11-16.md); "original" = the same runs without it (b/d/e_runs.jsonl).
Same tests as b_analysis / d_analysis / e_analysis (one-sided Mann-Whitney, p = max(asymptotic, permutation), Holm over the blocks of a family), plus what the PREREG
declares:
  - Cliff's delta (guided vs unguided arm) with 95 % bootstrap CI (10 000 resamples, percentile);
  - Wilcoxon signed-rank paired on the seed index, as a SENSITIVITY analysis only (seeds are shared as an index,
    the streams diverge at once, run_revision docstring / heuristics_b.py:162);
  - verified best against the best of the original campaign, run by run;
  - variability bands of the best-so-far traces (median, IQR, 10-90 %) at fixed evaluation counts.
    python revision_analysis.py B|D|E FILE...      -> prints, and writes revision_runs/OUTPUT_<camp>.txt
"""
import json, random, statistics as st, sys
from pathlib import Path
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fe_analysis_helpers import mw

camp, files = sys.argv[1], sys.argv[2:]
ORIG = {'B': 'b_runs.jsonl', 'D': 'd_runs.jsonl', 'E': 'e_runs.jsonl'}[camp]
B, MISS, THR = 688, 689, 4.0
ARMS = ('GA-U', 'GA-G', 'ACO-U', 'ACO-G', 'PSO-U', 'PSO-G', 'DGA-F', 'DGA-D')
FAM = {'GA': ('GA-U', 'GA-G'), 'ACO': ('ACO-U', 'ACO-G'), 'PSO': ('PSO-U', 'PSO-G')}
CASES = ('c1_axial', 'c2_side', 'c3_combo')
ALPHAS = ('S4', 'S8') if camp == 'B' else ({'D': 'S4', 'E': 'S8'}[camp],)
BLOCKS = [(a, c) for a in ALPHAS for c in CASES]
NEED = 4 if camp == 'B' else 2                       # confirmed in >= 4 of 6 blocks (B), >= 2 of 3 (D, E)
CHECK = (50, 100, 200, 400, 688)

# load the verified runs and the original ones
R = {}
for fn in files:
    for l in Path(fn).read_text().splitlines():
        r = json.loads(l); R[(r['alpha'], r['case'], r['arm'], r['seed'])] = r
O = {}
for l in (HERE / ORIG).read_text().splitlines():
    r = json.loads(l); O[(r['alpha'] if camp == 'B' else ALPHAS[0], r['case'], r['arm'], r['seed'])] = r
assert len(R) == {'B': 960, 'D': 480, 'E': 480}[camp], f'{len(R)} runs: incomplete'

# per-block samples for M2' and M4
def runs(a, c, arm): return [R[(a, c, arm, s)] for s in range(20)]
def m2p(r): return r['first_abs'] if r['first_abs'] is not None else MISS
M2p = {(a, c, arm): [m2p(r) for r in runs(a, c, arm)] for a, c in BLOCKS for arm in ARMS}
M4 = {(a, c, arm): [r['best'] for r in runs(a, c, arm)] for a, c in BLOCKS for arm in ARMS}

def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0] * len(ps); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(ps) - k) * ps[i])); out[i] = run
    return out

def cliff(x, y):
    """P(X > Y) - P(X < Y)."""
    gt = sum(xi > yi for xi in x for yi in y); lt = sum(xi < yi for xi in x for yi in y)
    return (gt - lt) / (len(x) * len(y))

def cliff_ci(x, y, n=10000, seed=12345):
    rng = random.Random(seed); d = []
    for _ in range(n):
        d.append(cliff([rng.choice(x) for _ in x], [rng.choice(y) for _ in y]))
    d.sort(); return d[int(0.025 * n)], d[int(0.975 * n) - 1]

def wil(x, y, alt):
    diff = [a - b for a, b in zip(x, y)]
    if all(v == 0 for v in diff):
        return 1.0
    return wilcoxon(x, y, alternative=alt, zero_method='wilcox').pvalue

# report header
out = []; P = out.append
P(f'Revision campaign {camp}: {len(R)} runs, budget {B}, verification inside the loop (amendment A1)')

# ---- verified against original, run by run ------------------------------------------------------------
P('\n== verified best vs original best (same seed, same arm)')
same = sum(abs(R[k]['best'] - O[k]['best']) <= max(1e-6, 1e-6 * abs(O[k]['best'])) for k in R)
P(f'  identical within 1e-6: {same}/{len(R)}; runs with corrected > 0: {sum(r["corrected"] > 0 for r in R.values())}; '
  f'with any disagreement: {sum(r["rejected"] > 0 for r in R.values())}')
for k, r in sorted(R.items()):
    if abs(r['best'] - O[k]['best']) > max(1e-6, 1e-6 * abs(O[k]['best'])):
        P(f'  {k}: original {O[k]["best"]:.6f} -> verified {r["best"]:.6f}; rejected {r["rejected"]}, corrected {r["corrected"]}, '
          f'M2\' original {m2p(O[k])} verified {m2p(r)}')

# ---- pre-registered hypotheses on the verified data ---------------------------------------------------
def family(label, M, g, u, alt):
    res = [mw(M[(a, c, g)], M[(a, c, u)], alt) for a, c in BLOCKS]
    ph = holm([x[2] for x in res]); k = sum(q < 0.05 for q in ph)
    P(f'\n{label}')
    for (a, c), (pa, pe, _), q in zip(BLOCKS, res, ph):
        x, y = M[(a, c, g)], M[(a, c, u)]
        d = cliff(x, y); lo, hi = cliff_ci(x, y)
        pw = wil(x, y, alt)
        P(f'  {a} {c}: med {g} {st.median(x):.3f} vs {u} {st.median(y):.3f}; p asympt {pa:.2e} exact {pe:.2e} -> Holm {q:.2e}; '
          f'Cliff d {d:+.2f} [{lo:+.2f}, {hi:+.2f}]; Wilcoxon paired p {pw:.2e}')
    P(f'  -> {"CONFIRMED" if k >= NEED else "NOT confirmed"} ({k}/{len(BLOCKS)})')
for fam, (u, g) in FAM.items():
    family(f"H1-{fam}: {g} reaches admissible BLF>=4 with fewer evaluations than {u} (M2', one-sided less)", M2p, g, u, 'less')
    family(f"H2-{fam}: {g} final best >= {u} (M4, one-sided greater)", M4, g, u, 'greater')

# ---- variability bands of the best-so-far traces ------------------------------------------------------
def bsf(r, e):
    v = -1.0
    for ee, vv in r['trace']:
        if ee <= e:
            v = vv
        else:
            break
    return v

def q(xs, p):
    xs = sorted(xs); i = p * (len(xs) - 1); lo = int(i); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)

P('\n== best-so-far bands over the 20 seeds: median [IQR] {10-90 %} at ' + ', '.join(map(str, CHECK)) + ' evaluations')
for a, c in BLOCKS:
    P(f'  -- {a} {c}')
    for arm in ARMS:
        cells = []
        for e in CHECK:
            xs = [bsf(r, e) for r in runs(a, c, arm)]
            cells.append(f'{q(xs, .5):.3f} [{q(xs, .25):.3f},{q(xs, .75):.3f}] {{{q(xs, .1):.3f},{q(xs, .9):.3f}}}')
        P(f'  {arm:>6} ' + ' | '.join(cells))

# print and write the report
txt = '\n'.join(out); print(txt)
(HERE / 'revision_runs').mkdir(exist_ok=True)
(HERE / 'revision_runs' / f'OUTPUT_{camp}.txt').write_text(txt + '\n')
