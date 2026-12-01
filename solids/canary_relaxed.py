"""Canary of relaxed_fe: a one-hot mixture IS the discrete laminate, so its buckling factor and first
frequency must equal those of the production decks (CS.buckling_factor, reference_cases.first_freq)."""
import random, sys, time
from relaxed_fe import CS, blf, f1, onehot
from fe.reference_cases import first_freq
S8 = [0, 30, -30, 45, -45, 60, -60, 90]
# compare relaxed and production solves on random one-hot laminates
rng = random.Random(3); worst = 0.0; log = []
for t in range(4):
    h = [rng.choice(S8) for _ in range(24)]
    full = h + h[::-1]
    case = list(CS.CASES)[t % 3]
    t0 = time.time(); a = blf(onehot(h, S8), S8, CS.CASES[case]); ta = time.time() - t0
    b = CS.buckling_factor((full, CS.CASES[case]))
    fa, fb = f1(onehot(h, S8), S8), first_freq(full)
    worst = max(worst, abs(a - b) / b, abs(fa - fb) / fb)
    log.append(dict(case=case, relaxed=a, production=b, f1_relaxed=fa, f1_production=fb))
    print(f'{case}: relaxed {a:.6f} production {b:.6f} | f1 {fa:.3f} vs {fb:.3f} | {ta:.1f}s', flush=True)
print('max rel diff', f'{worst:.2e}', 'CANARY OK' if worst < 1e-5 else 'CANARY FAILED')

# bite test: the same laminate with every sign flipped (+theta <-> -theta) must give a DIFFERENT factor on
# shear, otherwise the mixture could be ignoring the orientation and the equality above would be empty.
h = [rng.choice(S8) for _ in range(24)]; hf = [-a if a not in (0, 90) else a for a in h]
a1, a2 = blf(onehot(h, S8), S8, CS.CASES['c2_side']), blf(onehot(hf, S8), S8, CS.CASES['c2_side'])
print(f'bite: shear {a1:.5f} vs sign-flipped {a2:.5f}', 'OK (differs)' if abs(a1 - a2) / a1 > 1e-4 else 'NO BITE')
# write the canary record
import json, platform
json.dump(dict(host=platform.node(), rows=log, max_rel_diff=worst, bite=dict(shear=a1, sign_flipped=a2)),
          open('canary_relaxed.json', 'w'), indent=1)
sys.exit(0 if worst < 1e-5 and abs(a1 - a2) / a1 > 1e-4 else 1)
