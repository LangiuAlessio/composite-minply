"""Canary of liblamtable against the Python table (lang.py / heuristics_b), on sizes where both fit:
(1) same total; (2) along 300 random admissible words, complete_opts gives the same orientations, in the same order,
at every position; (3) with the same rng, CWeighted.draw and heuristics_b.Weighted.draw return IDENTICAL words, for
uniform and preferred weights; (4) a full run of the guided heuristics gives the same result on both arenas."""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lamtable_py as LT
import heuristics_b as HB
from lang import Spec, Language
bad = 0
for alpha, N in (((0, 45, -45, 90), 24), ((0, 30, -30, 45, -45, 60, -60, 90), 20), ((0, 30, -30, 45, -45, 60, -60, 90), 28)):
    # (1) same total
    L = Language.build(Spec(alpha, N)); T = LT.CTable(alpha, N)
    ok_total = abs(T.total - L.total) < 0.5
    # (2) completion options along random admissible words
    pa = HB.Arena.__new__(HB.Arena); pa.alpha, pa.N, pa.m, pa.sp, pa.L = list(alpha), N, N // 2, Spec(alpha, N), L
    rng = random.Random(1); mism = 0
    for _ in range(300):
        h = L.sample(rng); pc = cc = None
        for pos in range(N // 2):
            po, co = HB.Arena.complete_opts(pa, pos, pc), T.complete_opts(pos, cc)
            if [b for b, _ in po] != [b for b, _ in co]:
                mism += 1; break
            pc = next(c for b, c in po if b == h[pos]); cc = next(c for b, c in co if b == h[pos])
    # (3) identical draws from the same rng
    draw_bad = 0
    for pref, beta in ((None, 0.0), ([0], 1.7), ([45, -45], 2.5)):
        wp, wc = HB.Weighted(L, pref, beta), LT.CWeighted.pref(T, pref, beta)
        r1, r2 = random.Random(7), random.Random(7)
        draw_bad += sum(wp.draw(r1) != wc.draw(r2) for _ in range(2000))
    print(f'S{len(alpha)} N={N}: total {"ok" if ok_total else "DIFF"} ({L.total}), opts mismatches {mism}/300, '
          f'draws differing {draw_bad}/6000')
    bad += (not ok_total) + mism + draw_bad
# (4) one guided run per family on both arenas, closed-form objective, must coincide
alpha, N = (0, 30, -30, 45, -45, 60, -60, 90), 28
import closed_form_benchmark as E4
obj = lambda h: E4.blf(list(h) + [0] * (E4.M - len(h)), 175.0, 43.75)
pa = HB.Arena(alpha, N, obj, 1.0); ca = LT.CArena(alpha, N, obj, 1.0)
for arm in ('GA-G', 'ACO-G', 'PSO-G', 'DGA-D'):
    a, b = HB.run(pa, arm, 3, 120), HB.run(ca, arm, 3, 120)
    same = a['best'] == b['best'] and a['trace'] == b['trace']
    print(f'run {arm}: python {a["best"]:.6f} C++ {b["best"]:.6f} {"identical" if same else "DIFFERENT"}')
    bad += not same
print('CANARY OK' if bad == 0 else f'CANARY FAILED ({bad})')
sys.exit(0 if bad == 0 else 1)
