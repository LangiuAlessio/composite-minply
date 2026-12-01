"""Python side of liblamtable (ctypes): the table F in C++ behind the interface the heuristics of heuristics_b use.
CTable: complete_opts(pos, cell) as Arena.complete_opts, total, m. CWeighted: draw(rng) with P(h) ~ prod om(pos, h_pos),
one rng.random() per ply as heuristics_b.Weighted.draw. CArena: an Arena whose table lives in C++ (one copy per process
tree: built before fork, read-only after). Validated by test_lamtable.py against lang.py / heuristics_b."""
import ctypes, math, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import heuristics_b as HB
from heuristics_b import E4, Spec
# load the shared library and declare the C signatures
_lib = ctypes.CDLL(str(HERE / ('liblamtable.dylib' if sys.platform == 'darwin' else 'liblamtable.so')))
_lib.lt_build.restype = ctypes.c_void_p; _lib.lt_build.argtypes = [ctypes.c_int, ctypes.c_int]
_lib.lt_total.restype = ctypes.c_double; _lib.lt_total.argtypes = [ctypes.c_void_p]
_lib.lt_m.restype = ctypes.c_int; _lib.lt_m.argtypes = [ctypes.c_void_p]
_lib.lt_cells.restype = ctypes.c_long; _lib.lt_cells.argtypes = [ctypes.c_void_p]
_lib.lt_opts.restype = ctypes.c_int
_lib.lt_opts.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64)]
_lib.lt_weighted.restype = ctypes.c_void_p; _lib.lt_weighted.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
_lib.lt_free_weighted.restype = None; _lib.lt_free_weighted.argtypes = [ctypes.c_void_p]
_lib.lt_draw.restype = ctypes.c_int
_lib.lt_viterbi.restype = ctypes.c_int
_lib.lt_viterbi.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
_lib.lt_draw.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
NA = {4: (0, 45, -45, 90), 8: (0, 30, -30, 45, -45, 60, -60, 90), 12: (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)}


class CTable:
    def __init__(self, alpha, N):
        self.alpha, self.N = tuple(alpha), N
        na = {v: k for k, v in NA.items()}[self.alpha]
        self.h = _lib.lt_build(na, N); self.m = _lib.lt_m(self.h); self.total = _lib.lt_total(self.h)
        self.cells = _lib.lt_cells(self.h)
        self._a = (ctypes.c_int * 16)(); self._c = (ctypes.c_uint64 * 16)()

    def complete_opts(self, pos, cell):
        n = _lib.lt_opts(self.h, pos, 0 if cell is None else cell, self._a, self._c)
        return [(self._a[i], self._c[i]) for i in range(n)]


class CWeighted:
    """om: one weight per orientation (same at every position) or an m x len(alpha) matrix (per position)."""
    def __init__(self, T, om):
        A = T.alpha; m = T.m
        rows = om if isinstance(om[0], (list, tuple)) else [om] * m
        arr = (ctypes.c_double * (m * len(A)))(*[float(x) for r in rows for x in r])
        self.T, self.w = T, _lib.lt_weighted(T.h, arr)
        self._u = (ctypes.c_double * m)(); self._o = (ctypes.c_int * m)()

    def __del__(self):                     # the C++ table is ~1.3 GB at 100 plies on S8: free it with the object
        if getattr(self, 'w', None):
            _lib.lt_free_weighted(self.w); self.w = None

    @classmethod
    def pref(cls, T, pref, beta):
        p = set(pref or ())
        return cls(T, [math.exp(beta) if a in p else 1.0 for a in T.alpha])

    def draw(self, rng):
        for i in range(self.T.m):
            self._u[i] = rng.random()
        if not _lib.lt_draw(self.T.h, self.w, self._u, self._o):
            raise RuntimeError('empty table')
        return [self._o[i] for i in range(self.T.m)]


def calibrate_beta(T, pref, target, rng, n=400):
    """heuristics_b.calibrate_beta on the C++ table."""
    if not pref:
        return 0.0
    lo, hi = -4.0, 8.0
    # bisection on beta against the target mean of preferred plies
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        wd = CWeighted.pref(T, pref, mid)
        got = HB.mean_pref([wd.draw(rng) for _ in range(n)], pref)
        del wd                             # free before the next build
        lo, hi = (mid, hi) if got < target else (lo, mid)
    return 0.5 * (lo + hi)


def viterbi(T, om):
    """the admissible half-stack of largest prod om[pos][h_pos] (om: m x len(alpha) matrix)."""
    m, A = T.m, T.alpha
    arr = (ctypes.c_double * (m * len(A)))(*[max(float(x), 1e-300) for r in om for x in r])
    out = (ctypes.c_int * m)()
    if not _lib.lt_viterbi(T.h, arr, out):
        raise RuntimeError('empty table')
    return [out[i] for i in range(m)]


class CArena:
    """heuristics_b.Arena with the table in C++ (complete_opts, weighted draws); Test and the cut stay in Python."""
    def __init__(self, alpha, N, objective, mu, betas=None):
        self.alpha, self.N, self.m = list(alpha), N, N // 2
        self.sp = Spec(tuple(alpha), N)
        self.T = CTable(alpha, N)
        self.auto = E4.Auto(self.alpha, self.sp)
        self.obj, self.mu, self.betas, self._w = objective, mu, betas or {}, {}
        self.uniform = CWeighted(self.T, [1.0] * len(self.alpha))

    warm = HB.Arena.warm
    admissible = HB.Arena.admissible

    def weighted(self, gen, pref):
        key = (gen, tuple(pref or ()))
        if key not in self._w:
            self._w[key] = CWeighted.pref(self.T, pref, self.betas.get(key, 0.0))
        return self._w[key]

    def complete_opts(self, pos, cell):
        return self.T.complete_opts(pos, cell)
