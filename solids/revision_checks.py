"""Gates C-RIPRO and C-CONTEGGIO of revision_2026-11/PREREG_REVISION_2026-11-16.md on the records of run_revision.py.
    python revision_checks.py B|D|E FILE...
C-RIPRO (amendment A1): every run with corrected == 0 must give the best of the same run in b/d/e_runs.jsonl within 1e-6,
absolute or relative (the cross-site check is at the sixth digit). Prints every discordance; exit 1 if any.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ORIG = {'B': 'b_runs.jsonl', 'D': 'd_runs.jsonl', 'E': 'e_runs.jsonl'}
EXPECT = {'B': 960, 'D': 480, 'E': 480}

camp, files = sys.argv[1], sys.argv[2:]
# best of each run of b/d/e_runs.jsonl
orig = {}
for l in (HERE / ORIG[camp]).read_text().splitlines():
    r = json.loads(l)
    orig[(r['alpha'], r['case'], r['arm'], r['seed'])] = r['best']
# load the revision records, counting duplicates
rows, dup = {}, 0
for fn in files:
    for l in Path(fn).read_text().splitlines():
        r = json.loads(l)
        k = (r['alpha'], r['case'], r['arm'], r['seed'])
        dup += k in rows
        rows[k] = r
# runs without corrections must reproduce that best
clean = [r for r in rows.values() if r.get('corrected', r['rejected']) == 0]
bad = []
for r in clean:
    o = orig[(r['alpha'], r['case'], r['arm'], r['seed'])]
    if abs(r['best'] - o) > max(1e-6, 1e-6 * abs(o)):
        bad.append((r['alpha'], r['case'], r['arm'], r['seed'], o, r['best'], r['host']))
# runs with rejections
rej = [r for r in rows.values() if r.get('corrected', r['rejected']) > 0]
# report, listing the worst rejections
print(f'{camp}: {len(rows)}/{EXPECT[camp]} runs, duplicates {dup}; corrected==0: {len(clean)}, discordant {len(bad)}; '
      f'runs with rejections: {len(rej)} (evaluations rejected: {sum(r["rejected"] for r in rej)})')
for b in bad:
    print('  DISCORDANT', b)
for r in sorted(rej, key=lambda r: -r['rejected'])[:15]:
    o = orig[(r['alpha'], r['case'], r['arm'], r['seed'])]
    print(f"  rej {r['alpha']} {r['case']} {r['arm']} s{r['seed']}: {r['rejected']} disagreements, {r.get('corrected')} corrected, best orig {o:.4f} -> verified {r['best']:.4f}, first {r['rejected_log'][:2]}")
sys.exit(1 if bad else 0)
