"""HC4 of PREREG_C: the LP-V laminates (rounding of the relaxed optimum) through the full screen of the
delivered designs (exp3b.full_screen: buckling >= 4, static stresses and displacement, f1 > 600 Hz, Q < 1).
Reads c_setup.json (or c_setup_dry.json); writes screen_lpv.json."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'experiments'))
from optimisers import constrained_search as CS
from exp3b_c1_freq_constrained import full_screen
src = HERE / ('c_setup.json' if (HERE / 'c_setup.json').exists() else 'c_setup_dry.json')
lp = json.loads(src.read_text())['lp']
# screen each LP-V laminate
out = {}
for key, r in lp.items():
    case = key.split('|')[1]; h = r['viterbi']; full = h + h[::-1]
    b = CS.buckling_factor((full, CS.CASES[case]))
    row = full_screen(full, b, CS.CASES[case])
    out[key] = dict(N=r['N'], half=h, blf=b, **{k: v for k, v in row.items()})
    print(key, json.dumps(out[key]), flush=True)
# write the results
(HERE / 'screen_lpv.json').write_text(json.dumps(out, indent=1))
