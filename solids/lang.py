"""Generalised language of admissible stacking sequences (companion arXiv:2610.23146).

One construction, four uses: COUNT the admissible sequences, SAMPLE them uniformly by a forward
walk, decide whether a PREFIX can still be completed (the oracle a branch-and-bound lacks), and
serve as the pseudocode of the paper.

Generalises `optimisers/laminate_language.py` (which it leaves unchanged):
  - any alphabet of ply angles (Sigma4, Sigma8, Sigma12 = {0,+-15,...,+-75,90});
  - symmetric laminates (half-stack of N/2 plies ending with a run of one: Lemma mirror) OR
    non-symmetric ones (the whole N-ply word, no end condition);
  - balance on/off, 10% rule on/off.

The DP is over cells (automaton state, counter state). Counters are kept as small as the
constraints allow:
  - a principal direction (0, 45, -45, 90) carrying the 10% threshold is counted up to the
    threshold and then CAPPED -- beyond it the exact value is irrelevant, unless it belongs
    to a balanced pair, in which case the pair's DIFFERENCE is carried as well;
  - a balanced pair without threshold (+-15, +-30, +-60, +-75) is carried by its difference;
  - anything else is not counted at all.
`need()` is an exact lower bound on the plies still required to close every constraint, and
it drops by at most one per ply, so pruning on `need > remaining` never removes a cell from
which a completion exists, and never removes a predecessor of a kept cell.

Levels are computed forward (reachable, unpruned cells, with the number g of prefixes reaching
them) and then backward (the number f of completions of each cell). Then:
  total = sum over level-1 cells of f;   a prefix is completable iff f(its cell) > 0;
  a uniform sample is a forward walk choosing each ply with probability proportional to f.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

PRINCIPAL = (0, 45, -45, 90)

SIGMA4 = (0, 45, -45, 90)
SIGMA8 = (0, 30, -30, 45, -45, 60, -60, 90)
SIGMA12 = (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)


def adiff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def build_dfa(alpha, maxrun=3, maxdelta=45):
    """States (angle, run 1..maxrun); trans[i] = list of (j, angle)."""
    S = [(a, r) for a in alpha for r in range(1, maxrun + 1)]
    idx = {s: i for i, s in enumerate(S)}
    trans = [[] for _ in S]
    # allowed transitions: misorientation limit and run cap
    for (a, r) in S:
        for b in alpha:
            if adiff(a, b) > maxdelta:
                continue
            if b == a:
                if r < maxrun:
                    trans[idx[(a, r)]].append((idx[(a, r + 1)], b))
            else:
                trans[idx[(a, r)]].append((idx[(b, 1)], b))
    return S, idx, trans


@dataclass
class Spec:
    alpha: tuple
    N: int
    symmetric: bool = True
    balanced: bool = True
    tenpct: bool = True
    maxrun: int = 3
    maxdelta: int = 45
    frac: float = 0.1

    def __post_init__(self):
        if self.symmetric:
            assert self.N % 2 == 0, 'symmetric laminates: even N only'
            self.L, self.mult = self.N // 2, 2
        else:
            self.L, self.mult = self.N, 1
        # threshold on the WORD counter, float comparison as in the live code: mult*c >= frac*N
        t = 0
        while self.mult * t < self.frac * self.N:
            t += 1
        self.thr = t if self.tenpct else 0
        self.capped = [a for a in self.alpha if a in PRINCIPAL] if self.tenpct else []
        self.ci = {a: i for i, a in enumerate(self.capped)}
        self.pairs = ([t for t in self.alpha if t > 0 and -t in self.alpha]
                      if self.balanced else [])
        self.pi = {}
        for k, t in enumerate(self.pairs):
            self.pi[t] = (k, +1)
            self.pi[-t] = (k, -1)

    # --- counter algebra ------------------------------------------------------------------
    def zero(self):
        return (0,) * len(self.capped) + (0,) * len(self.pairs)

    def step(self, s, b):
        s = list(s)
        if b in self.ci:
            i = self.ci[b]
            if s[i] < self.thr:
                s[i] += 1
        if b in self.pi:
            k, sg = self.pi[b]
            s[len(self.capped) + k] += sg
        return tuple(s)

    def _true_pair(self, s, t):
        """(a, b, exact_a, exact_b): for a pair +-t, the capped counts and the difference
        let one recover the minimum plies needed to raise both to thr and equalise them."""
        nc = len(self.capped)
        k, _ = self.pi[t]
        d = s[nc + k]
        if t in self.ci and -t in self.ci:
            a, b = s[self.ci[t]], s[self.ci[-t]]
            T = self.thr
            if a >= T and b >= T:          # both capped: only the difference matters
                return abs(d)
            if a < T and b < T:            # both exact: raise both to max(a, b, T)
                F = max(a, b, T)
                return 2 * F - a - b
            if a < T:                      # a exact, b = a - d >= T
                bt = a - d
                F = max(a, bt, T)
                return 2 * F - a - bt
            at = b + d                      # b exact, a = b + d >= T
            F = max(at, b, T)
            return 2 * F - at - b
        return abs(d)

    def need(self, s):
        tot = 0
        paired45 = set()
        # plies to balance each pair and lift it to the threshold
        for t in self.pairs:
            tot += self._true_pair(s, t)
            if t in self.ci:
                paired45.add(t)
                paired45.add(-t)
        # plies to lift the unpaired principal directions
        for a, i in self.ci.items():
            if a in paired45:
                continue
            if s[i] < self.thr:
                tot += self.thr - s[i]
        return tot

    def accept(self, s):
        nc = len(self.capped)
        if any(s[i] < self.thr for i in range(nc)):
            return False
        return all(x == 0 for x in s[nc:])


@dataclass
class Language:
    spec: Spec
    S: list = field(default_factory=list)
    trans: list = field(default_factory=list)
    g: list = field(default_factory=list)      # g[j][cell] = prefixes of length j+1 reaching cell
    f: list = field(default_factory=list)      # f[j][cell] = completions from cell at length j+1
    total: int = 0

    @classmethod
    def build(cls, spec: Spec):
        S, idx, trans = build_dfa(spec.alpha, spec.maxrun, spec.maxdelta)
        L = spec.L
        # forward: first level of cells
        lev = {}
        for a in spec.alpha:
            s = spec.step(spec.zero(), a)
            if spec.need(s) > L - 1:
                continue
            c = (idx[(a, 1)], s)
            lev[c] = lev.get(c, 0) + 1
        g = [lev]
        # forward: reachable, unpruned cells of each level
        for j in range(1, L):
            rem = L - j - 1
            nxt = {}
            for (q, s), w in lev.items():
                for (q2, b) in trans[q]:
                    s2 = spec.step(s, b)
                    if spec.need(s2) > rem:
                        continue
                    c = (q2, s2)
                    nxt[c] = nxt.get(c, 0) + w
            g.append(nxt)
            lev = nxt
        # backward: completions
        f = [None] * L
        last = {}
        for (q, s) in g[L - 1]:
            ok = spec.accept(s) and (not spec.symmetric or S[q][1] == 1)
            if ok:
                last[(q, s)] = 1
        f[L - 1] = last
        for j in range(L - 2, -1, -1):
            cur = {}
            fn = f[j + 1]
            for (q, s) in g[j]:
                tot = 0
                for (q2, b) in trans[q]:
                    tot += fn.get((q2, spec.step(s, b)), 0)
                if tot:
                    cur[(q, s)] = tot
            f[j] = cur
        lang = cls(spec=spec, S=S, trans=trans, g=g, f=f)
        lang.idx = idx
        lang.total = sum(f[0].values())
        # consistency: forward and backward totals agree
        fwd = sum(w for c, w in g[L - 1].items() if c in f[L - 1])
        assert fwd == lang.total, (fwd, lang.total)
        return lang

    # --- queries ---------------------------------------------------------------------------
    def cells(self):
        return [len(x) for x in self.g]

    def live_cells(self):
        return [len(x) for x in self.f]

    def completable(self, prefix):
        """True iff the prefix extends to at least one admissible word (O(len) walk)."""
        sp = self.spec
        if not prefix:
            return self.total > 0
        # walk the prefix through the cells
        cell = None
        for j, b in enumerate(prefix):
            if j == 0:
                cell = (self.idx[(b, 1)], sp.step(sp.zero(), b))
            else:
                q, s = cell
                nxt = [q2 for (q2, bb) in self.trans[q] if bb == b]
                if not nxt:
                    return False
                cell = (nxt[0], sp.step(s, b))
        return self.f[len(prefix) - 1].get(cell, 0) > 0

    def sample(self, rng):
        """Uniform admissible word (half-stack if symmetric), forward walk, no rejection."""
        sp = self.spec
        if self.total == 0:
            return None
        # first cell, proportional to its completions
        r = rng.randrange(self.total)
        cell = None
        for c, w in self.f[0].items():
            if r < w:
                cell = c
                break
            r -= w
        word = [self.S[cell[0]][0]]
        # each next ply, proportional to its completions
        for j in range(1, sp.L):
            q, s = cell
            fn = self.f[j]
            opts = []
            tot = 0
            for (q2, b) in self.trans[q]:
                c2 = (q2, sp.step(s, b))
                w = fn.get(c2, 0)
                if w:
                    opts.append((c2, b, w))
                    tot += w
            r = rng.randrange(tot)
            for c2, b, w in opts:
                if r < w:
                    break
                r -= w
            cell = c2
            word.append(b)
        return word

    def full(self, word):
        return list(word) + list(word)[::-1] if self.spec.symmetric else list(word)


# --- independent predicate (for brute force; shares nothing with the DP) -----------------
def admissible_full(full, alpha, N, balanced=True, tenpct=True, maxrun=3, maxdelta=45, frac=0.1):
    # misorientation between adjacent plies
    for i in range(len(full) - 1):
        if adiff(full[i], full[i + 1]) > maxdelta:
            return False
    # run length
    run = 1
    for i in range(1, len(full)):
        run = run + 1 if full[i] == full[i - 1] else 1
        if run > maxrun:
            return False
    # balance and 10% rule
    cnt = {a: 0 for a in alpha}
    for x in full:
        cnt[x] += 1
    if balanced:
        for t in alpha:
            if t > 0 and -t in alpha and cnt[t] != cnt[-t]:
                return False
    if tenpct:
        for a in PRINCIPAL:
            if a in cnt and cnt[a] < frac * N:
                return False
    return True


def count_manufacturing(alpha, L, symmetric_end=False, maxrun=3, maxdelta=45):
    """Manufacturing-only words of length L (end run 1 if symmetric_end), integer arithmetic."""
    S, idx, trans = build_dfa(alpha, maxrun, maxdelta)
    v = [0] * len(S)
    for a in alpha:
        v[idx[(a, 1)]] = 1
    # propagate word counts through the automaton
    for _ in range(L - 1):
        w = [0] * len(S)
        for i, x in enumerate(v):
            if x:
                for (j, _b) in trans[i]:
                    w[j] += x
        v = w
    if symmetric_end:
        return sum(v[idx[(a, 1)]] for a in alpha)
    return sum(v)


def spectral(alpha, maxrun=3, maxdelta=45):
    """Perron eigenvalue, entropy per ply (nat), |lambda2|/lambda1 of the automaton."""
    import numpy as np
    S, idx, trans = build_dfa(alpha, maxrun, maxdelta)
    # adjacency matrix of the automaton
    A = np.zeros((len(S), len(S)))
    for i, tl in enumerate(trans):
        for (j, _b) in tl:
            A[i, j] += 1
    # leading eigenvalues
    ev = sorted(np.linalg.eigvals(A), key=lambda z: -abs(z))
    l1 = abs(ev[0])
    l2 = abs(ev[1])
    return l1, math.log(l1), l2 / l1, len(S), int(A.sum())
