"""Relaxed (per-ply mixture) FE model of the cantilever panel, for the lamination-parameter bound.

Each ply k of the half-stack carries weights x[k][a] >= 0, sum_a x[k][a] = 1, over the orientations of
the set; its 3D stiffness is the weighted mean of the rotated lamina stiffnesses (Voigt mixture, as in
discrete material optimisation). The element stiffness is then LINEAR in x, so with the pre-buckling
stresses held fixed the buckling factor and the squared first frequency are concave in x (minimum of
Rayleigh quotients whose numerator is linear in x and whose denominator does not depend on it: the mass
does not, the geometric stiffness only through the pre-buckling stresses). A one-hot x is the discrete
laminate itself: the canary checks it against the production deck before anything else.
Material axes = global axes, rotation about z; engineering-strain Voigt order 11,22,33,12,13,23."""
from __future__ import annotations
import os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from optimisers import constrained_search as CS          # noqa: E402
from fe.reference_cases import _parse_freqs              # noqa: E402
from fe.materials import get_material                    # noqa: E402
from fe.ccx_bin import CCX                               # noqa: E402

M = get_material('canale2018')
PAIRS = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2), (0, 3), (1, 3), (2, 3), (3, 3), (0, 4), (1, 4),
         (2, 4), (3, 4), (4, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]   # Abaqus/ccx ANISO order
VOIGT = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}


def lamina_C():
    # orthotropic compliance, inverted to the lamina stiffness
    E1, E2, E3 = M['E1'], M['E2'], M['E3']
    n12, n13, n23 = M['nu12'], M['nu13'], M['nu23']
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
    S[0, 1] = S[1, 0] = -n12 / E1; S[0, 2] = S[2, 0] = -n13 / E1; S[1, 2] = S[2, 1] = -n23 / E2
    S[3, 3], S[4, 4], S[5, 5] = 1 / M['G12'], 1 / M['G13'], 1 / M['G23']
    return np.linalg.inv(S)


def to_tensor(C):
    T = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    T[i, j, k, l] = C[VOIGT[(i, j)], VOIGT[(k, l)]]
    return T


def to_voigt(T):
    C = np.zeros((6, 6))
    for (i, j), I in VOIGT.items():
        for (k, l), J in VOIGT.items():
            C[I, J] = T[i, j, k, l]
    return C


_C0 = to_tensor(lamina_C())


def rotated_C(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return to_voigt(np.einsum('ia,jb,kc,ld,abcd->ijkl', R, R, R, R, _C0))


def make_relaxed_deck(x, alpha, case, freq=False):
    """x: (m, len(alpha)) weights for the half-stack, outer ply first; the laminate is mirrored."""
    x = np.asarray(x, float); m = x.shape[0]
    base = CS.make_ccx_deck([alpha[0]] * (2 * m), case)          # geometry, mesh, clamp, loads
    head, rest = base.split('*ORIENTATION', 1)
    tail = rest[rest.index('*NSET, NSET=CLAMP'):]
    # one anisotropic material per ply, the weighted mean of the rotated stiffnesses
    Cs = [rotated_C(a) for a in alpha]
    L = []
    mats = []
    for k in range(m):
        Ck = sum(w * C for w, C in zip(x[k], Cs))
        mats += [f'*MATERIAL, NAME=L{k}', '*ELASTIC, TYPE=ANISO']
        vals = [f'{Ck[i, j]:.10g}' for i, j in PAIRS]
        mats += [','.join(vals[s:s + 8]) + ',' for s in range(0, 21, 8)]
        mats += ['*DENSITY', f"{M['rho']:.2e},"]
    # mirrored composite section
    order = list(range(m)) + list(range(m))[::-1]
    L.append('*SHELL SECTION, COMPOSITE, ELSET=EALL')
    L += [f'{CS.PLY_T},,L{k}' for k in order]
    deck = head + '\n'.join(L) + '\n' + '\n'.join(mats) + '\n' + tail
    # frequency step in place of buckling, without loads
    if freq:
        deck = deck.replace('*STEP\n*BUCKLE\n2\n', '*STEP\n*FREQUENCY\n6\n')
        a, b = deck.split('*CLOAD', 1)
        deck = a + b[b.index('*END STEP'):]
    return deck


def solve(deck, timeout=300):
    d = tempfile.mkdtemp()
    # run ccx in a scratch directory and return the .dat
    try:
        open(d + '/job.inp', 'w').write(deck)
        r = subprocess.run([CCX, '-i', 'job'], cwd=d, capture_output=True, timeout=timeout,
                           env={**os.environ, 'OMP_NUM_THREADS': '1'})
        if r.returncode != 0 or not os.path.exists(d + '/job.dat'):
            raise RuntimeError(f'ccx failed rc={r.returncode}: {r.stdout[-400:]!r}')
        return open(d + '/job.dat').read()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def blf(x, alpha, case):
    dat = solve(make_relaxed_deck(x, alpha, case))
    f = re.findall(r'^\s*1\s+([\d.E+\-]+)\s*$', dat, re.M)
    if not f:
        raise RuntimeError('no eigenvalue')
    return float(f[0])


def f1(x, alpha):
    fr = _parse_freqs(solve(make_relaxed_deck(x, alpha, CS.CASES['c1_axial'], freq=True)))
    if not fr:
        raise RuntimeError('no frequency')
    return fr[0]


def onehot(h, alpha):
    x = np.zeros((len(h), len(alpha)))
    for k, a in enumerate(h):
        x[k, alpha.index(a)] = 1.0
    return x
