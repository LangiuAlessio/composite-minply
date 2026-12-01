"""Campaign C (PREREG_C_2026-10-01.md): two plies below the delivered thickness where the LP bound
with cuts leaves room (S8 axial 46, S8 combined 52). Adds to heuristics_b:
  PositionWeighted  exact Draw from the admissible half-stacks with P(h) proportional to prod_k w[k][h_k],
                    w = the relaxed optimum of lp_bound_fe (one weight per orientation per position, floored);
                    viterbi() returns the admissible half-stack of largest weight (LP rounding, one laminate);
  arms LP-D   the two-level LP route with stochastic retrieval: `budget` exact draws from PositionWeighted;
       LP-GA  the guided GA (GA-G) with every Draw taken from PositionWeighted (the LP-seeded hybrid);
and a recorder that keeps every admissible laminate with buckling factor >= 4 a run evaluates."""
from __future__ import annotations
import copy, math, random
import heuristics_b as HB
from heuristics_b import E4, _pick_weighted

FLOOR = 1e-6


class PositionWeighted:
    def __init__(self, L, X, alpha, floor=FLOOR):
        self.L, self.sp = L, L.spec
        m = self.sp.L
        # floored position weights
        self.om = [{b: max(float(X[k][alpha.index(b)]), floor) for b in alpha} for k in range(m)]
        # backward pass: total weight and best path of each cell
        W = [dict() for _ in range(m)]; V = [dict() for _ in range(m)]
        W[m - 1] = {c: 1.0 for c, v in L.f[m - 1].items() if v > 0}
        V[m - 1] = {c: (0.0, None) for c in W[m - 1]}
        for j in range(m - 2, -1, -1):
            for c, v in L.f[j].items():
                if v <= 0:
                    continue
                q, s = c
                tot, best = 0.0, (-math.inf, None)
                for (q2, b) in L.trans[q]:
                    c2 = (q2, self.sp.step(s, b))
                    w2 = W[j + 1].get(c2)
                    if w2:
                        tot += self.om[j + 1][b] * w2
                        lv = math.log(self.om[j + 1][b]) + V[j + 1][c2][0]
                        if lv > best[0]:
                            best = (lv, (c2, b))
                if tot > 0:
                    W[j][c] = tot; V[j][c] = best
        self.W, self.V = W, V
        self.first = [(c, self.om[0][L.S[c[0]][0]] * w) for c, w in W[0].items()]

    def draw(self, rng):
        sp, L = self.sp, self.L
        cell = _pick_weighted(rng, self.first)
        word = [L.S[cell[0]][0]]
        # forward draw, proportional to the completion weights
        for j in range(1, sp.L):
            q, s = cell
            opts = []
            for (q2, b) in L.trans[q]:
                c2 = (q2, sp.step(s, b))
                w = self.W[j].get(c2)
                if w:
                    opts.append(((c2, b), self.om[j][b] * w))
            cell, b = _pick_weighted(rng, opts)
            word.append(b)
        return word

    def viterbi(self):
        L = self.L
        c0 = max(self.W[0], key=lambda c: math.log(self.om[0][L.S[c[0]][0]]) + self.V[0][c][0])
        word, cell = [L.S[c0[0]][0]], c0
        for j in range(self.sp.L - 1):
            cell, b = self.V[j][cell][1]
            word.append(b)
        return word


def recorder(ar, target=4.0):
    """wrap ar.obj so that every admissible laminate with factor >= target is kept (h -> factor)."""
    seen, obj = {}, ar.obj

    def rec(h):
        f = obj(h)
        if f >= target and not E4.violations(list(h) + list(h)[::-1], h, ar.sp):
            seen[tuple(h)] = f
        return f
    return rec, seen


def run(ar, arm, seed, budget, lpw=None, target_abs=4.0):
    pr = copy.copy(ar)
    pr.obj, seen = recorder(ar, target_abs)
    if arm == 'LP-GA':
        pr.weighted = lambda gen, pref: lpw
        st = HB.run(pr, 'GA-G', seed, budget, target_abs)
    elif arm == 'LP-D':
        rng = random.Random(104729 * seed + 7)
        st = dict(evals=0, infeasible=0, best=-1.0, trace=[], first_abs=None, gen_time=0.0, children=0)
        import time
        # exact draws from the LP weights until the budget is spent
        while st['evals'] < budget:
            t0 = time.perf_counter(); h = lpw.draw(rng); st['gen_time'] += time.perf_counter() - t0
            st['children'] += 1
            f = pr.obj(h); st['evals'] += 1
            if f > st['best']:
                st['best'] = f; st['trace'].append((st['evals'], f))
            if st['first_abs'] is None and f >= target_abs:
                st['first_abs'] = st['evals']
    else:
        st = HB.run(pr, arm, seed, budget, target_abs)
    # keep the best recorded laminates
    st['hits'] = sorted(([list(h), f] for h, f in seen.items()), key=lambda x: -x[1])[:50]
    return st
