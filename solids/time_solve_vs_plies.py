"""Wall time of one buckling solve of the panel vs the number of plies (one process, one core, the production
deck): the cost model behind the enumeration threshold and the '47 times at 100 plies' of the paper.
Three admissible laminates per N, median. Writes time_solve_vs_plies.json (with the host)."""
import json, platform, random, statistics as st, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import heuristics_b  # noqa: F401  (sets the paths of lang)
from lang import SIGMA4, Spec, Language
from optimisers import constrained_search as CS
out = dict(host=platform.node(), rows=[])
# time three solves per thickness
for N in (20, 24, 28, 32, 40, 48, 64, 80, 100):
    L = Language.build(Spec(SIGMA4, N)); rng = random.Random(N); ts = []
    for _ in range(3):
        h = L.sample(rng); t = time.perf_counter()
        CS.buckling_factor((list(h) + list(h)[::-1], CS.CASES['c1_axial'])); ts.append(time.perf_counter() - t)
    out['rows'].append(dict(N=N, seconds=st.median(ts), all=ts)); print(N, round(st.median(ts), 3), flush=True)
# write the timings
(HERE / 'time_solve_vs_plies.json').write_text(json.dumps(out, indent=1))
