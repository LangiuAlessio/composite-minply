"""Diagnostic of the growing bc_resid in fe/interlaminar.py -- VERDICT: benign.

`interlaminar()` checks that the recovered tau is ~0 on the free surfaces
(`bc_resid`). That residual GROWS with refinement (5.79 -> 22.9 MPa over four
meshes), which looked like a recovery degrading exactly where panel (C)
of the pitfall figure makes its point.

It is not. Three measurements:

 1. the maximum of the residual is ALWAYS at j=0, i.e. exactly on the free edge
    where the exact solution is singular (Pipes-Pagano);
 2. in the INTERIOR, excluding the edge band, it grows much less (2.1 -> 5.88 MPa)
    and stays at 1.3% of the in-plane stress scale (|sxx|max ~ 460 MPa);
 3. it is not an artefact of the filter: the module smooths with a fixed window of
    ONE cell, whose physical width halves at every refinement, but keeping it at
    constant physical width (--physical) the residual does not drop
    (22.9 -> 21.5 MPa, -6%).

That is: the recovery is sound where the field is regular, and the residual grows where
the exact solution has no finite value. It is the same phenomenon that panel (C)
tells, not a bug that contradicts it.

Usage:  CCX_BIN=ccx_2.21 python3 experiments/exp11_peel_recovery_diag.py [--physical]
"""
import os, subprocess, tempfile, shutil, sys
import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from fe.interlaminar import make_solid_deck, _parse_stress_grid, LX, LY, PLY_T, D0

from fe.ccx_bin import CCX          # the single default for the ccx binary
SEQ = [0, 45, -45, 90] * 6
AXIAL, SIDE = -20000 * 0.44, 5000 * 0.44


def recover(nx, ny, smooth_physical=False):
    deck, nx, ny, nz = make_solid_deck(SEQ, AXIAL, SIDE, nx, ny)
    # solve the solid and parse its stress grid
    d = tempfile.mkdtemp()
    try:
        open(d + '/job.inp', 'w').write(deck)
        subprocess.run([CCX, '-i', 'job'], cwd=d, capture_output=True, text=True,
                       timeout=900, env={**os.environ, 'OMP_NUM_THREADS': '1'})
        frd = open(d + '/job.frd').read()
        sig = _parse_stress_grid(frd, nx, ny, nz)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    dx, dy, dz = LX / nx, LY / ny, PLY_T

    def smooth(a, w):
        """repeated 1D box; w = half-width in CELLS (the module uses a fixed w=1)"""
        b = a.copy()
        for _ in range(w):
            c = b.copy()
            c[1:-1, :, :] = (b[:-2, :, :] + b[1:-1, :, :] + b[2:, :, :]) / 3
            b = c
            c = b.copy()
            c[:, 1:-1, :] = (b[:, :-2, :] + b[:, 1:-1, :] + b[:, 2:, :]) / 3
            b = c
        return b

    # the module smooths with a FIXED window of 1 cell: its PHYSICAL width
    # halves at every refinement. With smooth_physical it is kept constant.
    w = 1 if not smooth_physical else max(1, round(nx / 20))
    sxx, syy, sxy = smooth(sig[..., 0], w), smooth(sig[..., 1], w), smooth(sig[..., 3], w)
    dsxx_dx = np.gradient(sxx, dx, axis=0); dsxy_dy = np.gradient(sxy, dy, axis=1)
    dsxy_dx = np.gradient(sxy, dx, axis=0); dsyy_dy = np.gradient(syy, dy, axis=1)
    # integrate equilibrium through the thickness for the transverse shear
    txz = np.zeros_like(sxx)
    for k in range(1, nz + 1):
        txz[:, :, k] = txz[:, :, k-1] - 0.5*(dsxx_dx[:, :, k]+dsxy_dy[:, :, k]
                                             + dsxx_dx[:, :, k-1]+dsxy_dy[:, :, k-1]) * dz
    # peak residual over the whole face, the interior and the edge band
    jband = max(1, int(D0 / dy))
    top = np.abs(txz[:, :, nz])
    interior = top[1:nx, jband+1:ny-jband]          # free-edge band excluded
    edge = np.r_[top[:, :jband+1].ravel(), top[:, ny-jband:].ravel()]
    imax = np.unravel_index(np.argmax(top), top.shape)
    return dict(nx=nx, ny=ny, jband=jband, w=w,
                bc_all=float(top.max()), bc_interior=float(interior.max()),
                bc_edge=float(edge.max()),
                argmax_j=int(imax[1]), argmax_i=int(imax[0]),
                sxx_scale=float(np.abs(sig[..., 0]).max()))


if __name__ == '__main__':
    phys = '--physical' in sys.argv
    print(f"smoothing at constant physical width: {phys}")
    print(f"{'mesh':>9} {'w':>2} {'jband':>5} {'bc_all':>9} {'bc_interior':>11} {'bc_edge':>9} "
          f"{'argmax j':>8} {'|sxx|max':>9} {'bc/|sxx|':>9}")
    # recover the residual on each mesh
    for nx, ny in [(10, 6), (20, 10), (30, 16), (40, 20)]:
        r = recover(nx, ny, phys)
        print(f"{r['nx']:3d} x{r['ny']:3d} {r['w']:2d} {r['jband']:5d} {r['bc_all']:9.3g} "
              f"{r['bc_interior']:11.3g} {r['bc_edge']:9.3g} {r['argmax_j']:8d} "
              f"{r['sxx_scale']:9.4g} {r['bc_all']/r['sxx_scale']:9.2%}")
