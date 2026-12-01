"""FE solves spent by each lamination-parameter bound, counted from the iteration histories: one gradient
(2 (n+1) solves: buckling and frequency at the point and at n forward-perturbed points) at the start and after
every accepted step, plus 2 solves per attempted step. Writes lp_bound_cost.json."""
import json, glob
from pathlib import Path
HERE = Path(__file__).resolve().parent
P = {'S4': 4, 'S8': 8}
out = {}
# solves spent by each bound run
for f in sorted(glob.glob(str(HERE / 'lp_bound_fe*_*.json'))):
    name = Path(f).name
    if 'cost' in name:
        continue
    d = json.loads(Path(f).read_text()); h = d['hist']
    n = (d['N'] // 2) * P[d['alpha']]
    key = 'lam1' if 'lam1' in h[0] else 'lam'
    acc = sum(1 for a, b in zip(h, h[1:]) if (a[key], a['f1']) != (b[key], b['f1']))
    steps = len(h) - 1
    out[name] = dict(variables=n, iterations=len(h), accepted=acc, solves=(1 + acc) * 2 * (n + 1) + 2 * steps)
# print the counts and the total
for k, v in out.items():
    print(f"{k:45s} {v['solves']:6d} solves  ({v['iterations']} it, {v['accepted']} accepted)")
tot = sum(v['solves'] for k, v in out.items() if k.startswith('lp_bound_fe_'))
print('total over the 24 lp_bound_fe runs:', tot)
# write the result
(HERE / 'lp_bound_cost.json').write_text(json.dumps(out, indent=1))
