"""HB4, Σ8 shear: the block best fails the frequency floor; screen the next eight runs to find the best
laminate that passes every constraint the delivered design passed."""
import json, multiprocessing as mp, sys
sys.argv = ['x']
import recover_b as RB
from pathlib import Path
T = json.loads(Path('top8.json').read_text())
def one(t):
    arm, seed, best = t
    f = RB.rerun(('S8', 'c2_side', arm, seed, best))
    f['screen'] = RB.screen(f['half'], 'c2_side')
    return f
if __name__ == '__main__':
    # replay and screen the next eight runs in parallel
    with mp.get_context('fork').Pool(8) as pool:
        out = pool.map(one, T)
    # report and write the results
    for f in out:
        print(f['arm'], f['seed'], round(f['best'], 4), f['reproduced'], {k: f['screen'].get(k) for k in ('f1_Hz', 'Q', 'feasible')}, f['screen']['scale_invariant']['verdict'], flush=True)
    Path('recover_b_s8c2_top8.json').write_text(json.dumps(out, indent=1))
