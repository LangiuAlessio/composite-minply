"""Does the free-surface condition residual diverge, or does it only move?

Born on 2026-08-26, when the exp10 sweep regenerated with the corrected .frd parser tripped
the module's internal check: `bc_resid` -- the maximum of |tau_xz| on the outer faces, which the
equilibrium recovery should leave at zero -- GROWS with refinement instead of falling, from
12.6 to 74.2 MPa. It looked like a degradation of the recovery, i.e. of the method on which
the whole interlaminar block rests.

It is not. At every mesh the maximum sits in the corner where the clamp meets a free edge, and
it grows because refinement resolves a singular field better and better. Measured at a constant
PHYSICAL distance from the edges -- instead of at a constant number of NODES, which with
refinement gets closer to the singularity -- the residual does not grow at all:

    margin  0 mm : 12.63 -> 74.24   (~h^-1.28, diverges)
    margin  5 mm :  3.43 ->  1.96   (falls)
    margin 10 mm :  0.80 ->  0.71   (flat)
    margin 20 mm :  0.23 ->  0.06   (~h^+0.93, first-order convergence)

That is, the recovery is consistent wherever the field is smooth, and it is the averaged
criterion that inherits the boundary-layer sensitivity, because its averaging band lies on the
free edge by construction. This experiment is the measurement, not the reasoning: re-run it if
anyone touches the smoothing, the gradients or the through-thickness integration.

⚠️ Trap met while writing the diagnosis, and it holds in general: a first version of this
probe also smoothed the edge rows (with `np.roll`, hence with periodic wrap-around) whereas
the module leaves them untouched. With that treatment the residual seemed to converge, and the
conclusion -- "it is an artefact of the decreasing-window smoothing" -- was WRONG and would have
ended up in the paper. A probe that does not reproduce the module's number is not measuring the
module: the first check is that the 3x3-window column gives exactly the bc_resid of exp10.

Usage:  CCX_BIN=ccx_2.21 PYTHONPATH=$PWD python3 -m experiments.exp28_bc_residual_boundary_layer
"""
import os, subprocess, tempfile, shutil, math
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fe.interlaminar as il

SEQ=[0,45,-45,90]*6; AXIAL,SIDE=10000.0,3000.0
MESHES=[(10,6),(20,10),(30,16),(40,20)]
MARGINI_MM=[0.0, 5.0, 10.0, 20.0]

def solve(nx,ny):
    deck,nx,ny,nz = il.make_solid_deck(SEQ,AXIAL,SIDE,nx,ny)
    d=tempfile.mkdtemp()
    try:
        open(d+"/job.inp","w").write(deck)
        subprocess.run([il.CCX,"-i","job"],cwd=d,capture_output=True,text=True,timeout=3600,
                       env={**os.environ,"OMP_NUM_THREADS":"1"})
        return il._parse_stress_grid(open(d+"/job.frd").read(),nx,ny,nz),nx,ny,nz
    finally: shutil.rmtree(d,ignore_errors=True)

def smooth(a):
    b=a.copy(); b[1:-1,:,:]=(a[:-2,:,:]+a[1:-1,:,:]+a[2:,:,:])/3
    c=b.copy(); c[:,1:-1,:]=(b[:,:-2,:]+b[:,1:-1,:]+b[:,2:,:])/3
    return c

rows={m:[] for m in MARGINI_MM}
print(f"{'mesh':>8} " + " ".join(f"{'|tau| a >'+str(int(m))+'mm':>16}" for m in MARGINI_MM))
for nx,ny in MESHES:
    sig,nx,ny,nz=solve(nx,ny)
    dx,dy,dz = il.LX/nx, il.LY/ny, il.PLY_T
    sxx,sxy = smooth(sig[...,0]), smooth(sig[...,3])
    a=np.gradient(sxx,dx,axis=0)+np.gradient(sxy,dy,axis=1)
    txz=np.zeros_like(sxx)
    for k in range(1,nz+1):
        txz[:,:,k]=txz[:,:,k-1]-0.5*(a[:,:,k]+a[:,:,k-1])*dz
    top=np.abs(txz[:,:,nz])
    out=[]
    for m in MARGINI_MM:
        mi=int(math.ceil(m/dx)); mj=int(math.ceil(m/dy))
        sub=top[mi:top.shape[0]-mi or None, mj:top.shape[1]-mj or None]
        v=float(sub.max()) if sub.size else float('nan')
        rows[m].append(v); out.append(f"{v:16.2f}")
    print(f"{nx:3d}x{ny:<4d} " + " ".join(out))
print()
for m in MARGINI_MM:
    v=rows[m]
    print(f"margine {int(m):2d} mm: {v[0]:7.2f} -> {v[-1]:7.2f}   scaling ~ h^-{math.log(v[-1]/v[0])/math.log(4):+.2f}")
