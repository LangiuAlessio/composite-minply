"""Up to which ply count can every compliant laminate be enumerated by FE, i.e. when is trying every combination of
a small part affordable? Counts by the table (Count operation), symmetric laminates, every rule; cost per solve from
time_solve_vs_plies.json (measured on node02, one core, linear interpolation in N; a flat cost per solve would
overstate it at 20-32 plies), thirty solves in flight. Writes enum_threshold.json."""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lang import SIGMA4, SIGMA8, Spec, Language
PAR = 30
import numpy as np
# solve time per ply count, interpolated
T = json.loads((HERE / 'time_solve_vs_plies.json').read_text())['rows']
SOLVE_S = lambda N: float(np.interp(N, [r['N'] for r in T], [r['seconds'] for r in T]))
# count the compliant laminates and the FE enumeration cost
out = []
for a, al in (('S4', SIGMA4), ('S8', SIGMA8)):
    for N in range(16, 50, 2):
        t = time.time(); n = Language.build(Spec(al, N)).total
        days = n * SOLVE_S(N) / PAR / 86400
        out.append(dict(alpha=a, N=N, compliant=str(n), solve_s=SOLVE_S(N), fe_days=days))
        print(f'{a} N={N:2d}  compliant {n:>22,}  FE enumeration {days:12.3g} days  ({time.time()-t:.1f}s)', flush=True)
# write the result
(HERE / 'enum_threshold.json').write_text(json.dumps(out, indent=1))
