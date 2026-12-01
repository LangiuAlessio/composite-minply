"""HE5 of PREREG_E: the lamination-parameter bound (lp_bound_fe, with cuts) at 100 plies on eight
orientations, under the loads of campaign E (scaled per case as in e_setup.json). Installs the scaled cases as
'<case>_t' in constrained_search.CASES and runs lp_bound_fe unchanged.
    python lp_bound_e.py CASE [workers]      -> lp_bound_fe_S8_N100_<CASE>_t_cuts.json"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from relaxed_fe import CS
import lp_bound_fe as B
# install the scaled load cases
scale = json.loads((HERE / 'e_setup.json').read_text())['scale']
for c, s in scale.items():
    CS.CASES[c + '_t'] = {k: (v * s if k in ('axial', 'side', 'torsion') else v) for k, v in CS.CASES[c].items()}
if __name__ == '__main__':
    # run the bound on the scaled case
    case, w = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '--long' else '16')
    sys.argv = ['lp_bound_fe.py', 'S8', '100', case + '_t', w, '--cuts'] + (['--long'] if '--long' in sys.argv[3:] else [])
    B.main()
