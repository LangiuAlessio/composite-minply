"""Tests of heuristics_b.py before the campaign: exactness of the weighted Draw, budgets, admissibility."""
import math, random, sys
from fractions import Fraction
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heuristics_b as HB
import closed_form_benchmark as E4
from lang import SIGMA4, SIGMA8

def enum_words(L):
    """all admissible half-stacks, by DFS over the table."""
    sp, out = L.spec, []
    def rec(j, cell, w):
        if j == sp.L:
            out.append(w); return
        if j == 0:
            opts = [(b, (L.idx[(b, 1)], sp.step(sp.zero(), b))) for b in sp.alpha]
        else:
            q, s = cell
            opts = [(b, (q2, sp.step(s, b))) for (q2, b) in L.trans[q]]
        for b, c in opts:
            if L.f[j].get(c, 0) > 0:
                rec(j + 1, c, w + [b])
    rec(0, None, [])
    return out

def prob_of(wd, word):
    """exact probability of `word` under Weighted.draw, from its transition probabilities."""
    L, sp = wd.L, wd.sp
    tot0 = sum(w for _, w in wd.first)
    cell = (L.idx[(word[0], 1)], sp.step(sp.zero(), word[0]))
    p = dict(wd.first)[cell] / tot0
    for j in range(1, sp.L):
        q, s = cell
        opts = {}
        for (q2, b) in L.trans[q]:
            c2 = (q2, sp.step(s, b)); w = wd.W[j].get(c2)
            if w: opts[b] = (c2, wd.om[b] * w)
        p *= opts[word[j]][1] / sum(v for _, v in opts.values())
        cell = opts[word[j]][0]
    return p

# exactness: enumerated law against the weighted draw, on small tables
ok = True
for alpha, N in ((SIGMA4, 16), (SIGMA8, 12)):
    ar = HB.Arena(alpha, N, lambda h: 1.0, 0.0)
    words = enum_words(ar.L)
    assert len(words) == ar.L.total, (len(words), ar.L.total)
    for pref, beta in (([0], 0.0), ([0], 1.3), ([45, -45], -0.7), ([0, 45, -45], 2.1)):
        wd = HB.Weighted(ar.L, pref, beta)
        Z = sum(math.exp(beta * sum(b in pref for b in w)) for w in words)
        err = max(abs(prob_of(wd, w) - math.exp(beta * sum(b in pref for b in w)) / Z) for w in words)
        print(f'  exactness S{len(alpha)} N={N} pref={pref} beta={beta}: {len(words)} words, max |P - w/Z| = {err:.2e}')
        ok &= err < 1e-12
# budgets and admissibility with the closed form
for alpha in (SIGMA4, SIGMA8):
    for N in (48, 54):
        obj = (lambda h: E4.blf(list(h), 175.0, 43.75)) if N == 48 else \
              (lambda h: 10 + sum(math.cos(math.radians(2 * a)) * (k + 1) for k, a in enumerate(h)) / N)
        ar = HB.Arena(alpha, N, obj, mu=5.0, betas={})
        for arm in HB.ARMS:
            st = HB.run(ar, arm, seed=3, budget=688)
            guided = arm.endswith('-G') or arm == 'DGA-D' or arm == 'DGA-F'
            bad = (st['evals'] != 688) or (guided and st['infeasible'] != 0)
            ok &= not bad
            print(f'  S{len(alpha)} N={N} {arm:6s} evals {st["evals"]} inadm {st["infeasible"]:3d} best {st["best"]:.3f} '
                  f'gen {1000*st["gen_time"]/max(1,st["children"]):.3f} ms{"  <-- FAIL" if bad else ""}')
print('ALL OK' if ok else 'FAILED')
