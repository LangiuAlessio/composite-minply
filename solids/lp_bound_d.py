"""HD5 of PREREG_D: the lamination-parameter bound (lp_bound_fe, with cuts) at 100 plies on four
orientations, under the loads of campaign D (scaled per case as in d_setup.json). Installs the scaled cases as
'<case>_t' in constrained_search.CASES and runs lp_bound_fe unchanged.
    python lp_bound_d.py CASE [workers]      -> lp_bound_fe_S4_N100_<CASE>_t_cuts.json"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from relaxed_fe import CS
import lp_bound_fe as B
# install the scaled load cases
scale = json.loads((HERE / 'd_setup.json').read_text())['scale']
for c, s in scale.items():
    CS.CASES[c + '_t'] = {k: (v * s if k in ('axial', 'side', 'torsion') else v) for k, v in CS.CASES[c].items()}
if __name__ == '__main__':
    # run the bound on the scaled case
    case, w = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else '16')
    sys.argv = ['lp_bound_fe.py', 'S4', '100', case + '_t', w, '--cuts']
    B.main()
