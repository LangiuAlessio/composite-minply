"""Mann-Whitney with asymptotic and exact-by-permutation p; the verdict uses the larger."""
import random
from scipy.stats import mannwhitneyu

def perm_p(x, y, alt, n=20000, seed=1):
    def u(a, b): return mannwhitneyu(a, b, alternative=alt).statistic
    obs = u(x, y); pool = list(x) + list(y); nx = len(x); rng = random.Random(seed); ge = 0
    # permutation distribution of the statistic
    for _ in range(n):
        rng.shuffle(pool); v = u(pool[:nx], pool[nx:])
        if alt == 'less': ge += v <= obs
        elif alt == 'greater': ge += v >= obs
        else:
            m = nx * (len(pool) - nx) / 2; ge += abs(v - m) >= abs(obs - m)
    return (ge + 1) / (n + 1)

def mw(x, y, alt):
    pa = mannwhitneyu(x, y, alternative=alt).pvalue
    pe = perm_p(x, y, alt)
    return pa, pe, max(pa, pe)
