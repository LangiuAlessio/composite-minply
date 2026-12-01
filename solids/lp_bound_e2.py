"""HE5, second pass: lp_bound_fe2 (two eigenvalues linearised, adaptive frequency margin) from the stalled point of
lp_bound_e, under the loads of campaign E. Usage: lp_bound_e2.py CASE [workers] -> lp_bound_fe2_S8_N100_<CASE>_t_cuts.json"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from relaxed_fe import CS
import lp_bound_fe2 as B2
# install the scaled load cases
scale = json.loads((HERE / 'e_setup.json').read_text())['scale']
for c, s in scale.items():
    CS.CASES[c + '_t'] = {k: (v * s if k in ('axial', 'side', 'torsion') else v) for k, v in CS.CASES[c].items()}
if __name__ == '__main__':
    # run the bound on the scaled case
    case, w = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else '16')
    sys.argv = ['lp_bound_fe2.py', 'S8', '100', case + '_t', w, '--cuts']
    B2.main()
