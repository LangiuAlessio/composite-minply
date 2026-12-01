"""Merge the d_runs_*.jsonl of campaign D into d_runs.jsonl: one record per (case, arm, seed). A run done on two
nodes (a slice walked from both ends) must coincide in every outcome field: if not, stop. Usage: merge_d.py DIR"""
import json, sys, glob
from pathlib import Path
D = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent
FIELDS = ('evals', 'infeasible', 'best', 'trace', 'first_abs', 'children')
seen, dup, bad = {}, 0, []
# collect one record per run, checking duplicates for agreement
for f in sorted(glob.glob(str(D / 'd_runs_*.jsonl'))):
    for l in open(f):
        r = json.loads(l); k = (r['case'], r['arm'], r['seed'])
        if k in seen:
            dup += 1
            if any(seen[k][x] != r[x] for x in FIELDS):
                bad.append((k, seen[k]['host'], r['host']))
        else:
            seen[k] = r
print(f'{len(seen)} distinct runs, {dup} duplicates, {len(bad)} duplicates that differ')
assert not bad, bad[:5]
# write the merged file only when complete and asked to
if len(seen) == 480 and '--write' in sys.argv:
    with open(HERE / 'd_runs.jsonl', 'w') as o:
        for k in sorted(seen):
            o.write(json.dumps(seen[k]) + '\n')
    print('d_runs.jsonl written')
