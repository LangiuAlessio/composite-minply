"""POST-HOC, declared (not in PREREG_C): the pre-registered HC1 stops at the first laminate that passes,
so its per-arm counts only say who recorded THAT laminate. Here, per block and per arm, the arm's own recorded
laminates (union over its 20 runs), best BLF first, through the full screen until one passes or 10 are tried.
Writes c_posthoc_screen.json."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'experiments'))
from optimisers import constrained_search as CS
from exp3b_c1_freq_constrained import full_screen
# load the campaign records
R = [json.loads(l) for l in (HERE / 'c_runs.jsonl').read_text().splitlines()]
ARMS = ('GA-G', 'ACO-G', 'PSO-G', 'DGA-F', 'DGA-D', 'LP-D', 'LP-GA')
out = {}
# screen each arm's recorded laminates, best first
for c in ('c1_axial', 'c3_combo'):
    for arm in ARMS:
        # union of the arm's recorded laminates over its runs
        pool = {}
        for r in R:
            if r['case'] == c and r['arm'] == arm:
                for h, f in r['hits']:
                    pool[tuple(h)] = f
        # full screen until one passes or ten are tried
        rows = []
        for h, f in sorted(pool.items(), key=lambda x: -x[1])[:10]:
            row = full_screen(list(h) + list(h)[::-1], f, CS.CASES[c])
            rows.append(dict(half=list(h), blf=f, f1=row.get('f1_Hz'), feasible=row['feasible']))
            if row['feasible']:
                break
        ok = [x for x in rows if x['feasible']]
        out[f'{c}|{arm}'] = dict(recorded=len(pool), tried=len(rows), found=ok[0] if ok else None,
                                 f1_tried=[round(x['f1'], 1) if x['f1'] else None for x in rows])
        print(c, arm, 'recorded', len(pool), 'tried', len(rows),
              (f"PASS BLF {ok[0]['blf']:.4f} f1 {ok[0]['f1']:.1f}" if ok else 'none passes'),
              'f1 of tried:', out[f'{c}|{arm}']['f1_tried'], flush=True)
# write the result
(HERE / 'c_posthoc_screen.json').write_text(json.dumps(out, indent=1))
