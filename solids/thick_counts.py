"""Counts for thick symmetric laminates (designer argument of the paper). Output thick_counts.jsonl."""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lang import SIGMA4, SIGMA8, SIGMA12, Spec, Language, count_manufacturing
out = HERE / 'thick_counts.jsonl'
# count every alphabet and thickness, building the table where it fits
for name, a in (('S4', SIGMA4), ('S8', SIGMA8), ('S12', SIGMA12)):
    for N in (20, 48, 100, 200):
        man = count_manufacturing(a, N // 2, True)
        rec = dict(alpha=name, N=N, manufacturing=str(man), unconstrained=str(len(a) ** (N // 2)))
        if not (name == 'S12' and N > 48) and not (name == 'S8' and N > 100):
            t0 = time.time()
            L = Language.build(Spec(a, N)); rec['compliant'] = str(L.total); rec['seconds'] = round(time.time() - t0, 1)
            rec['max_cells'] = max(L.cells()); del L
        with out.open('a') as f: f.write(json.dumps(rec) + '\n')
        print(rec, flush=True)
