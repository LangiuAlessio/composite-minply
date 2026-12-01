"""PositionWeighted is exact: on a small table (S4, N=12) the empirical law of 60 000 draws matches
prod_k w[k][h_k] / Z over the enumerated admissible half-stacks; viterbi() is the argmax of that law."""
import math, random, sys, collections
import numpy as np
from heuristics_b import Spec, Language
from heuristics_c import PositionWeighted
alpha = [0, 45, -45, 90]; N = 12
L = Language.build(Spec(tuple(alpha), N)); m = N // 2
# random position weights and the enumerated admissible set
rng = random.Random(5); X = np.array([[rng.random() for _ in alpha] for _ in range(m)])
pw = PositionWeighted(L, X, alpha)
words = [tuple(w) for w in L.enumerate()] if hasattr(L, 'enumerate') else None
if words is None:                                         # enumerate by exhaustive sampling support
    words = list({tuple(L.sample(rng)) for _ in range(200000)})
assert len(words) == L.total, (len(words), L.total)   # the support is the whole admissible set
# target law, and the empirical law of the draws
p = {w: math.prod(X[k][alpha.index(b)] for k, b in enumerate(w)) for w in words}
Z = sum(p.values()); n = 60000
cnt = collections.Counter(tuple(pw.draw(rng)) for _ in range(n))
assert set(cnt) <= set(p), 'drew a non-admissible half-stack'
# total variation, and Viterbi against the argmax
tv = 0.5 * sum(abs(cnt[w] / n - p[w] / Z) for w in p)
vit = tuple(pw.viterbi()); top = max(p, key=p.get)
print(f'{len(words)} admissible half-stacks; total variation {tv:.4f}; viterbi == argmax: {vit == top}')
sys.exit(0 if tv < 0.03 and vit == top else 1)
