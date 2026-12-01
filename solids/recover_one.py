import json, sys
sys.argv = ['x']
import recover_b as RB
from pathlib import Path
# replay one run, screen it and write the record
f = RB.rerun(('S8', 'c2_side', 'PSO-G', 18, 4.483725))
f['screen'] = RB.screen(f['half'], 'c2_side')
print(json.dumps({k: f[k] for k in ('alpha', 'case', 'arm', 'seed', 'best', 'reproduced')}), {k: f['screen'].get(k) for k in ('buckling', 'f1_Hz', 'Q', 'feasible')}, f['screen']['scale_invariant'])
Path('recover_b_s8c2_second.json').write_text(json.dumps(f, indent=1))
