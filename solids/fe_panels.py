"""Rectangular laminated panels for the minimum-thickness line: S8R composite-shell decks for CalculiX with
configurable supports and consistent edge loads.
  supports: 'ss'   simply supported on all four edges (w = 0), in-plane rigid body removed at three nodes
            'clamped' all six dofs fixed on all four edges except the in-plane ones needed to load them
            'cantilever' x = 0 clamped (the panel of the paper)
  loads per unit length (N/mm), compression positive: Nx on the x = 0, a edges, Ny on y = 0, b, Nxy shear on all four.
Material: the canale2018 lamina of the paper (fe/materials.py). The laminate is the half-stack mirrored."""
from __future__ import annotations
import os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fe.materials import get_material          # noqa: E402
from fe.ccx_bin import CCX                     # noqa: E402
from fe.reference_cases import _parse_freqs    # noqa: E402
M = get_material('canale2018')


def mesh(a, b, nx, ny):
    # corner and mid-side nodes of the quadratic grid
    ID, nodes, nid = {}, [], 1
    for I in range(2 * nx + 1):
        for J in range(2 * ny + 1):
            if I % 2 == 1 and J % 2 == 1:
                continue
            ID[(I, J)] = nid; nodes.append((nid, I * a / (2 * nx), J * b / (2 * ny))); nid += 1
    # eight-node elements
    elems = []
    for i in range(nx):
        for j in range(ny):
            I, J = 2 * i, 2 * j
            elems.append([ID[(I, J)], ID[(I + 2, J)], ID[(I + 2, J + 2)], ID[(I, J + 2)],
                          ID[(I + 1, J)], ID[(I + 2, J + 1)], ID[(I + 1, J + 2)], ID[(I, J + 1)]])
    return ID, nodes, elems


def _edge(ID, along, fixed, n2):
    """nodes of an edge in order, with consistent weights for a unit line load (quadratic edges: 1/6, 2/3, 1/6)."""
    pts = [((k, fixed) if along == 'x' else (fixed, k)) for k in range(n2 + 1)]
    nodes = [ID[p] for p in pts]
    w = [0.0] * len(nodes)
    for e in range(0, n2, 2):
        w[e] += 1 / 6; w[e + 1] += 2 / 3; w[e + 2] += 1 / 6
    return nodes, w


TIPLOAD = 'equal'          # 'consistent': the tip resultant spread with the quadratic-edge weights (control only)


def deck(half, a, b, nx, ny, t, supports='ss', Nx=0.0, Ny=0.0, Nxy=0.0, step='buckle', nmodes=2, Px=0.0, Py=0.0):
    # nodes, elements, orientations and composite section
    ID, nodes, elems = mesh(a, b, nx, ny)
    seq = list(half) + list(half)[::-1]
    L = ['*HEADING', 'panel', '*NODE'] + [f'{n}, {x:.6f}, {y:.6f}, 0.0' for n, x, y in nodes]
    L.append('*ELEMENT, TYPE=S8R, ELSET=EALL')
    L += [f'{e + 1}, ' + ', '.join(map(str, c)) for e, c in enumerate(elems)]
    for ang in sorted(set(seq)):
        L += [f"*ORIENTATION, NAME=O{str(ang).replace('-', 'm')}", '1.,0.,0.,0.,1.,0.', f'3, {ang}.']
    L.append('*SHELL SECTION, COMPOSITE, ELSET=EALL')
    L += [f"{t},,LAM,O{str(ang).replace('-', 'm')}" for ang in seq]
    L += ['*MATERIAL, NAME=LAM', '*ELASTIC, TYPE=ENGINEERING CONSTANTS',
          f"{M['E1']},{M['E2']},{M['E3']},{M['nu12']},{M['nu13']},{M['nu23']},{M['G12']},{M['G13']}", f"{M['G23']},",
          '*DENSITY', f"{M['rho']:.3e},"]
    # edge node sets
    X0 = _edge(ID, 'y', 0, 2 * ny); X1 = _edge(ID, 'y', 2 * nx, 2 * ny)
    Y0 = _edge(ID, 'x', 0, 2 * nx); Y1 = _edge(ID, 'x', 2 * ny, 2 * nx)
    allE = sorted(set(X0[0] + X1[0] + Y0[0] + Y1[0]))
    L.append('*NSET, NSET=EDGES'); L += [','.join(map(str, allE[k:k + 16])) for k in range(0, len(allE), 16)]
    L.append('*NSET, NSET=X0'); L += [','.join(map(str, X0[0][k:k + 16])) for k in range(0, len(X0[0]), 16)]
    L.append('*BOUNDARY')
    if supports == 'ss':
        L += ['EDGES, 3, 3', f'{ID[(0, 0)]}, 1, 2', f'{ID[(2 * nx, 0)]}, 2, 2', f'{ID[(0, 2 * ny)]}, 1, 1']
    elif supports == 'clamped':
        L += ['EDGES, 3, 6', f'{ID[(0, 0)]}, 1, 2', f'{ID[(2 * nx, 0)]}, 2, 2', f'{ID[(0, 2 * ny)]}, 1, 1']
    elif supports == 'cantilever':
        L += ['X0, 1, 6']
    else:
        raise ValueError(supports)
    L.append('*STEP')
    if step == 'buckle':
        L += ['*BUCKLE', str(nmodes), '*CLOAD']
        da, db = a / nx, b / ny                       # element edge lengths
        # accumulate consistent nodal loads on the edges
        loads = {}
        def add(n, dof, f):
            loads[(n, dof)] = loads.get((n, dof), 0.0) + f
        for (nodes_, w), sgn in ((X0, +1), (X1, -1)):                 # Nx: compression on x-edges
            for n, wi in zip(nodes_, w):
                if Nx: add(n, 1, sgn * Nx * wi * db)
                if Nxy: add(n, 2, -sgn * Nxy * wi * db)               # shear: -y on x=0, +y on x=a
        for (nodes_, w), sgn in ((Y0, +1), (Y1, -1)):                 # Ny on y-edges
            for n, wi in zip(nodes_, w):
                if Ny: add(n, 2, sgn * Ny * wi * da)
                if Nxy: add(n, 1, -sgn * Nxy * wi * da)               # shear: -x on y=0, +x on y=b
        if Px or Py:                                                  # tip forces of the cantilever (constrained_search)
            tip, wt = X1
            for nn, wi in zip(tip, wt):
                share = (wi * db / b) if TIPLOAD == 'consistent' else 1.0 / len(tip)   # default: equal, as the paper
                if Px: add(nn, 1, Px * share)
                if Py: add(nn, 2, Py * share)
        L += [f'{n}, {d}, {f:.8f}' for (n, d), f in sorted(loads.items()) if abs(f) > 0]
    else:
        L += ['*FREQUENCY', str(nmodes)]
    L.append('*END STEP')
    return '\n'.join(L) + '\n'


def solve(text, timeout=600):
    d = tempfile.mkdtemp()
    try:
        # run CalculiX in a scratch directory
        open(d + '/job.inp', 'w').write(text)
        r = subprocess.run([CCX, '-i', 'job'], cwd=d, capture_output=True, timeout=timeout,
                           env={**os.environ, 'OMP_NUM_THREADS': '1'})
        if r.returncode != 0 or not os.path.exists(d + '/job.dat'):
            raise RuntimeError(f'ccx failed: {r.stdout[-300:]!r}')
        return open(d + '/job.dat').read()
    finally:
        shutil.rmtree(d, ignore_errors=True)


# CalculiX *BUCKLE returns the buckling factors CLOSEST TO 1, not the smallest (measured on the A1 panel:
# true factor 0.6755, returned 1.035 with 2 modes, 0.775 with 10, right only with 30; at load x4 wrong even with 30).
# Factors above 1 come out right because then the smallest are also the closest to 1. So the load is pre-scaled by
# kappa until the raw factor is >= 3, and the factor is reported times kappa (canary_buckle_scaling.py).
def robust_factors(make, nmodes=4, kappa=0.1, rmin=3.0, tries=4):
    """make(load_scale, nmodes) -> deck text; returns the lowest buckling factors at load scale 1."""
    for _ in range(tries):
        dat = solve(make(kappa, nmodes))
        v = [float(m) for m in re.findall(r'^\s*\d+\s+([\d.E+\-]+)\s*$', dat[dat.find('B U C K L I N G'):], re.M)][:nmodes]
        v = sorted(v)
        if v[0] >= rmin:
            return [x * kappa for x in v]
        kappa = kappa * max(v[0], 1e-3) / (2 * rmin)          # aim the raw factor at ~2 rmin
    raise RuntimeError('buckling factor did not settle above rmin')


def _scaled(kw, k):
    return {**kw, **{x: k * kw.get(x, 0.0) for x in ('Nx', 'Ny', 'Nxy', 'Px', 'Py')}}


def blf_modes(half, **kw):
    return robust_factors(lambda k, nm: deck(half, step='buckle', nmodes=nm, **_scaled(kw, k)))


def blf(half, **kw):
    return blf_modes(half, **kw)[0]


def f1(half, **kw):
    kw = {k: v for k, v in kw.items() if k not in ('Nx', 'Ny', 'Nxy', 'Px', 'Py')}
    return _parse_freqs(solve(deck(half, step='freq', nmodes=3, **kw)))[0]


# ---- relaxed (per-ply mixture) panels, for the lamination-parameter bound -----------------------------------
sys.path.insert(0, str(HERE))
import numpy as np                                   # noqa: E402
from relaxed_fe import rotated_C, PAIRS              # noqa: E402  (the validated mixture stiffness of the cantilever)


def relaxed_deck(X, alpha, a, b, nx, ny, t, supports='ss', Nx=0.0, Ny=0.0, Nxy=0.0, step='buckle', nmodes=2, Px=0.0, Py=0.0):
    """deck() with ply k of the half-stack a mixture sum_theta X[k][theta] C(theta) (anisotropic, global axes)."""
    # base deck with a placeholder laminate
    X = np.asarray(X, float); m = X.shape[0]
    base = deck([alpha[0]] * m, a, b, nx, ny, t, supports, Nx, Ny, Nxy, step, nmodes, Px, Py)
    head = base[:base.index('*ORIENTATION')]; tail = base[base.index('*NSET, NSET=EDGES'):]
    # one anisotropic mixture material per ply
    Cs = [rotated_C(th) for th in alpha]; mats = []
    for k in range(m):
        Ck = sum(w * C for w, C in zip(X[k], Cs))
        vals = [f'{Ck[i, j]:.10g}' for i, j in PAIRS]
        mats += [f'*MATERIAL, NAME=L{k}', '*ELASTIC, TYPE=ANISO'] + [','.join(vals[s:s + 8]) + ',' for s in range(0, 21, 8)]
        mats += ['*DENSITY', f"{M['rho']:.3e},"]
    # mirrored composite section over the mixture materials
    order = list(range(m)) + list(range(m))[::-1]
    sec = ['*SHELL SECTION, COMPOSITE, ELSET=EALL'] + [f'{t},,L{k}' for k in order]
    return head + '\n'.join(sec + mats) + '\n' + tail


def relaxed_blf_modes(X, alpha, **kw):
    return robust_factors(lambda k, nm: relaxed_deck(X, alpha, step='buckle', nmodes=nm, **_scaled(kw, k)))


def relaxed_blf(X, alpha, **kw):
    return relaxed_blf_modes(X, alpha, **kw)[0]


def relaxed_f1(X, alpha, **kw):
    kw = {k: v for k, v in kw.items() if k not in ('Nx', 'Ny', 'Nxy', 'Px', 'Py')}
    return _parse_freqs(solve(relaxed_deck(X, alpha, step='freq', nmodes=3, **kw)))[0]


def onehot(half, alpha):
    X = np.zeros((len(half), len(alpha)))
    for k, a_ in enumerate(half):
        X[k, list(alpha).index(a_)] = 1.0
    return X
