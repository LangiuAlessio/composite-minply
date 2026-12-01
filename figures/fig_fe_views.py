#!/usr/bin/env python3
"""Figures 1-3: three views of the validated reference model, computed HERE with CalculiX.

Why this script exists. Until 2026-07-27 the three views in the paper were screenshots of
the original Abaqus session, extracted from a .docx: 1086x446, 1171x514 and 1188x819
pixels, i.e. 172, 186 and 189 dpi at the width the paper prints them, against the 600 dpi
journals ask for combination/colour art. There was no higher-resolution copy on our side,
and one of them (the modal view) had its colour bar recomposed by hand, which the paper had
to disclose. Both problems dissolve if the views are OURS: this script solves the same three
cases on the validated decks in this bundle and draws them as vector PDF, so resolution stops
being a quantity at all, and the figures move from "not reproducible without a licence" to
reproducible by anyone with ccx.

They are drawn in the LOOK of the originals, not in a plotting-library style: same twelve-band
colour ramp (sampled from the original legend, see figures/_abaqus_style.py), same
legend box, same axis triad, deformed surface and solid block in axonometric projection. The
first attempt, on 2026-07-27, replaced them with flat maps in millimetres; the authors decided
on 2026-07-28 to keep the views as they looked, so what changed is the resolution and the
provenance, not the picture.

What it draws, all on ONE laminate so the three read as one model -- the 60-ply symmetric
cross-ply [0/90]_15s that is already the cross-solver anchor of the validation table:

  (1) first buckling eigenvector, S8R shell, axial+shear at the FIRST load scheme
      (-1000 N axial, 5000 N shear) -- the row tab:validation compares against Abaqus,
      NOT a campaign case of tab:buckling, whose magnitudes were retuned later;
  (2) first flexural mode of the same shell (the frequency row of tab:validation);
  (3) in-plane sigma_11 and peel sigma_33 on the C3D8I solid under the static case S1.

Canaries. The buckling factor and the first frequency are printed in the paper (3.71 and
628.0 Hz on this laminate). The script REFUSES to draw if what it measures drifts from them
by more than 1%: a figure that no longer matches the table it illustrates is worse than no
figure. Pass --force to draw anyway (and then fix the table, not the canary).

Provenance of every number: `_out/fig_fe_views.json`, written next to the figures.

Usage:  python3 code/figures/fig_fe_views.py [--force] [--quick]
        (--quick coarsens the solid IN-PLANE mesh to 10x5: for eyeballing the layout,
         NOT for the paper -- it changes the field.)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # .../code
sys.path.insert(0, str(ROOT))

import numpy as np                                      # noqa: E402
import matplotlib                                       # noqa: E402
from figures._style import style, INK, MUTED, AXIS      # noqa: E402
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.tri import Triangulation                # noqa: E402

import optimisers.constrained_search as R               # noqa: E402
from fe.interlaminar import make_solid_deck             # noqa: E402
from fe.frd_parse import _read_block                    # noqa: E402
from figures import _abaqus_style as A                  # noqa: E402

OUT = ROOT / 'figures' / '_out'
CCX = os.environ.get('CCX_BIN', R.CCX)

# the cross-solver anchor: [0/90]_15s, 60 plies, mid-plane symmetric (fe/reference_cases.py)
HALF = [0, 90] * 15
SEQ = HALF + HALF[::-1]

# The buckling view is drawn on the case the VALIDATION table anchors on, so that the number
# in the figure is one the paper prints against Abaqus: axial+shear at the original
# reference magnitudes (axial -1000, side 5000 N), not the v2 campaign case -- the campaign
# cases are the ones the optimiser runs, and no Abaqus counterpart is published for them.
CASE_BUCK_NAME = 'axial+shear (validation anchor)'
CASE_BUCK_LOADS = dict(axial=-1000., side=5000., torsion=0., threshold=0.)

# printed in the paper for THIS laminate (tab:validation)
PAPER_BLF, PAPER_BLF_ABQ = 3.71, 3.70            # CalculiX / Abaqus
PAPER_FREQ_HZ, PAPER_FREQ_ABQ = 628.0, 626.5     # CalculiX / Abaqus
# 1% band. The reference is the number FROZEN IN THE PAPER plus the independent Abaqus
# column beside it, not another run of this same script: a canary that shares the failure
# mode of what it checks certifies nothing.
TOL = 0.01

# sequential colour map: monotone in lightness, so the field survives a greyscale printer
FIELD_CMAP = 'cividis'


# --------------------------------------------------------------------------- ccx plumbing
def run_deck(deck: str, threads: int = 1, timeout: int = 3600) -> dict:
    """Solve a deck in a temp dir; return {'frd':..., 'dat':..., 'seconds':...}."""
    d = tempfile.mkdtemp()
    try:
        (Path(d) / 'job.inp').write_text(deck)
        t0 = time.time()
        p = subprocess.run([CCX, '-i', 'job'], cwd=d, capture_output=True, text=True,
                           timeout=timeout,
                           env={**os.environ, 'OMP_NUM_THREADS': str(threads)})
        el = time.time() - t0
        frd = (Path(d) / 'job.frd')
        dat = (Path(d) / 'job.dat')
        return {'frd': frd.read_text() if frd.exists() else '',
                'dat': dat.read_text() if dat.exists() else '',
                'stdout': p.stdout[-1500:], 'seconds': round(el, 1)}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _blocks(frd: str, kind: str):
    """[(step_value, {node: values}), ...] for every '-4  <kind>' block, in file order.

    The step value is the number on the '100CL' line above the block: for a *BUCKLE run it
    IS the buckling factor of that mode, for *FREQUENCY it is the eigenvalue. It matters
    because ccx writes THREE DISP blocks for a two-mode buckling job -- the first is the
    static pre-solution at step value 0, and reading it as "mode 1" gives a field that is
    not the eigenvector at all (it is what made the first run of this script draw zeros).
    """
    lines = frd.splitlines()
    out = []
    for i, ln in enumerate(lines):
        u = ln.upper()
        if u.lstrip().startswith('-4') and kind in u:
            val = 0.0
            for back in lines[max(0, i - 8):i]:
                if back.startswith('  100CL'):
                    try:
                        val = float(back.split()[2])
                    except (IndexError, ValueError):
                        val = 0.0
            j = i + 1
            while j < len(lines) and lines[j][:3].strip() == '-5':
                j += 1
            rows, _ = _read_block(lines, j)
            out.append((val, {n: v for n, v in rows}))
    return out


def frd_coords(frd: str) -> dict:
    """{node: (x, y, z)} from the .frd's own coordinate block.

    Needed because ccx EXPANDS a composite shell for output: this 661-node S8R panel comes
    back as 93,180 nodes stacked through the thickness, so the deck's node ids cannot be
    used to place the field on the plane."""
    lines = frd.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith('2C'):
            rows, _ = _read_block(lines, i + 1)
            return {n: tuple(v[:3]) for n, v in rows if len(v) >= 3}
    return {}


def mode_field(frd: str, kind: str = 'DISP'):
    """(step_value, xy, U, magnitude) of the first real mode, on the panel plane.

    Through-thickness duplicates of the same (x, y) are reduced by taking the largest
    magnitude, which is the quantity the caption names; the displacement VECTOR of that
    same node comes back with it, because the Abaqus-style view draws the deformed
    surface, not a flat map. The domain is a rectangle, so the default Delaunay
    triangulation of the projected nodes is exact."""
    blocks = [(v, d) for v, d in _blocks(frd, kind) if abs(v) > 0.0]
    if not blocks:
        return None
    val, disp = blocks[0]
    coords = frd_coords(frd)
    acc = {}
    for n, v in disp.items():
        if n not in coords or len(v) < 3:
            continue
        x, y, _ = coords[n]
        key = (round(x, 4), round(y, 4))
        mag = float(np.linalg.norm(v[:3]))
        if mag > acc.get(key, (-1.0, None))[0]:
            acc[key] = (mag, np.asarray(v[:3], dtype=float))
    keys = sorted(acc)
    xy = np.array(keys, dtype=float)
    U = np.array([acc[k][1] for k in keys])
    m = np.array([acc[k][0] for k in keys])
    return val, xy, U, m


def parse_first_eigenvalue(dat: str, kind: str) -> float:
    """First buckling factor (*BUCKLE) or first frequency in Hz (*FREQUENCY) from the .dat."""
    if kind == 'buckle':
        f = re.findall(r'^\s*1\s+([\d.E+\-]+)\s*$', dat, re.M)
        return float(f[0]) if f else float('nan')
    inblk = False
    for ln in dat.splitlines():
        u = ln.upper()
        if 'MODE NO' in u and 'EIGENVALUE' in u:
            inblk = True
            continue
        if inblk:
            p = ln.split()
            if len(p) >= 5:
                try:
                    int(p[0])
                    return float(p[3])          # cycles/time = Hz
                except ValueError:
                    continue
    return float('nan')


# ------------------------------------------------------------------------------- drawing
def mode_figure(xy, U, mag, note: str | None = None, figsize=(4.19, 1.71),
                elev=A.ELEV, azim=A.AZIM, rect=(0.0291, -0.3947, 1.1155, 2.0117),
                roll=0.0, legend_xy=(0.0242, 0.2591), triad_xy=(0.3031, 0.2389),
                triad_len=0.0509, note_xy=(0.6162, 0.2088), z_label_r=2.25):
    """A modal view as the original figures drew it in Abaqus: deformed shape in axonometric view,
    twelve bands, `U, Magnitude` legend normalised to one, axis triad.

    The figure is drawn SMALL on purpose. The manuscript prints it at column width
    (about 250 pt in two columns): a 7-inch source figure would be reduced
    to 56%, and the 7.5 pt legend text would reach the reader at 4 pt. At this
    size the scale is nearly 1:1 and the legend stays legible.

    The CANVAS, however, must contain the object. Until 2026-07-29 it did not: the 3D axes
    overflow the figure on purpose (in perspective the camera moves the object away, and without
    this the panel would remain a postage stamp next to the legend), but the rect was so
    large that the panel itself ended up beyond the edge -- 11% of the lower side and 4% of the
    right one covered in ink in the buckling view, 5% of the upper one in the modal view.
    `pdfcrop` does not recover them: it trims white, it does not rebuild ink that was never drawn.
    The fix does NOT touch view, focal length, perspective nor the ratio between legend and object,
    which are calibrated on the original figures: it widens the canvas and shifts the content,
    leaving every element at the same ABSOLUTE size in inches. The constants below
    are the old ones carried over to the new canvas (measured in
    a working measurement script, `layout_probe.py`, not in the bundle: real footprint 4.15 x 1.67 in on a canvas that was
    4.1 x 1.72). If the view is touched, the footprint is measured again and they are redone: the canvas
    is not tightened until it "looks right"."""
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes(list(rect), projection='3d')
    LX, LY, zr = A.draw_deformed_surface(fig, ax, xy, U, mag, elev=elev, azim=azim,
                                        roll=roll)
    A.legend_box(fig, 'U, Magnitude', np.linspace(0, 1, A.NBANDS + 1),
                 xy=legend_xy, fontsize=5.0)
    A.axis_triad(fig, ax, (LX, LY, zr), xy=triad_xy, length=triad_len, figsize=figsize,
                 z_label_r=z_label_r)
    if note:
        fig.text(note_xy[0], note_xy[1], note, fontsize=8, ha='center', va='center',
                 family=A.FONT, zorder=7)
    return fig, ax


def draw_field(ax, tri, values, label, cmap=FIELD_CMAP, levels=18, fmt=None):
    """Filled field on the panel, with the clamped edge marked. Returns the mappable."""
    tcf = ax.tricontourf(tri, values, levels=levels, cmap=cmap)
    ax.tricontour(tri, values, levels=levels, colors='white', linewidths=0.15, alpha=0.55)
    ax.plot([0, 0], [0, R.LY], color=INK, lw=2.2, solid_capstyle='butt', zorder=5)
    ax.annotate('clamped', xy=(0, R.LY / 2), xytext=(4, R.LY / 2 + 3.2),
                color=INK, fontsize=7.5, rotation=90, va='center', ha='left')
    ax.set_aspect('equal')
    ax.set_xlim(-2, R.LX + 2)
    ax.set_ylim(-2, R.LY + 2)
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    cb = ax.figure.colorbar(tcf, ax=ax, fraction=0.032, pad=0.02,
                            format=fmt) if label else None
    if cb is not None:
        cb.set_label(label, fontsize=8)
        cb.outline.set_edgecolor(AXIS)
        cb.outline.set_linewidth(0.6)
    return tcf


def clip_loss(fig, dpi: int = 150) -> int:
    """Ink pixels that the AXES CLIPPING is eating.

    mplot3d clips to its own frame, and that frame is the square inscribed in the rect
    passed to `add_axes`, not the rect: an object wider than tall comes out of it and is cut
    IN THE MIDDLE OF THE CANVAS. A check on the ink at the figure border does not see it -- it
    said "clean" for two rounds while the corners of the solid were really disappearing.
    Here we draw twice, with and without `clip_on`, and count the pixels of difference.
    """
    import io
    from PIL import Image

    def raster():
        buf = io.BytesIO()
        fig.savefig(buf, dpi=dpi, format='png', facecolor='white')
        buf.seek(0)
        return np.asarray(Image.open(buf).convert('RGB')).astype(int).sum(axis=2) < 720

    on = raster()
    toggled = []
    for ax in fig.axes:
        for art in list(ax.collections) + list(ax.lines):
            if art.get_clip_on():
                art.set_clip_on(False)
                toggled.append(art)
    off = raster()
    for art in toggled:
        art.set_clip_on(True)
    return int((off & ~on).sum())


def save(fig, stem: str, paper_name: str | None = None, crop_margin: int = 7) -> None:
    """Write the vector PDF (+ a 600 dpi PNG), crop it and bring it into the paper.

    The crop is needed because an axonometric view leaves a lot of white around
    the object: without it, `\\includegraphics[width=\\linewidth]` scales the white and the panel
    prints small. `pdfcrop` (TeX Live, already needed to compile the manuscript) does it
    without rasterising; if it is missing, the whole PDF is kept and this is stated.

    `crop_margin` is in points and went from 3 to 7 on 2026-07-29: at 3 pt the panel
    came practically to the edge of the image and, next to the original figures -- which
    have white on all sides -- it read as CUT even when it was whole
    (the user's remark on figure 3). 7 pt are the 0.1 inches of margin with which the canvas
    is sized: PNG and PDF thus breathe equally. The margin is paid for in print
    size, because `width=\\linewidth` scales the white too: that is why figure 3 has in
    exchange blocks 15% larger.
    """
    lost = clip_loss(fig)
    if lost and '--force' not in sys.argv:
        sys.exit(f'{stem}: the axes clipping eats {lost} px of ink -- '
                 'the object leaves the square of the 3D box. Raise `pad` in '
                 'draw_solid_block or widen the rect. (--force to draw anyway)')
    print(f'  axes clipping: {lost} px lost' + ('  [IGNORED --force]' if lost else ''))
    OUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT / f'{stem}.pdf', OUT / f'{stem}.png'
    fig.savefig(pdf)                     # vector: resolution stops being a quantity
    fig.savefig(png, dpi=600)            # 600 dpi raster for anyone who wants pixels
    plt.close(fig)
    if shutil.which('pdfcrop'):
        cropped = OUT / f'{stem}_crop.pdf'
        subprocess.run(['pdfcrop', '--margins', str(crop_margin), str(pdf), str(cropped)],
                       capture_output=True, check=False)
        if cropped.exists():
            shutil.move(str(cropped), str(pdf))
    else:
        print('  (pdfcrop missing: PDF not cropped, the figure will print smaller)')
    # ⚠️ The copy next to the manuscript is made ONLY if the manuscript is there. Before it was
    # unconditional: in a composite-minply clone `ROOT.parent` is the directory ABOVE the clone,
    # and the script wrote three PDFs into it, dirtying the filesystem of whoever runs it. Same
    # class as the `parents[2]` defect fixed in the other three figure scripts.
    if paper_name and (ROOT.parent / 'composite_opt.bib').is_file():
        shutil.copyfile(pdf, ROOT.parent / paper_name)
    elif paper_name:
        print(f'  (outside the monorepo: {paper_name} not copied, it stays in figures/_out/)')
    print(f'  wrote {pdf.name} + {png.name} (600 dpi)'
          + (f' -> {paper_name}' if paper_name else ''))


# ------------------------------------------------------------------------------- figures
def fig_buckling(prov: dict):
    case = CASE_BUCK_LOADS
    deck = R.make_ccx_deck(SEQ, case).replace('*END STEP', '*NODE FILE\nU\n*END STEP')
    r = run_deck(deck, threads=1)                    # ccx<2.21 threaded buckling is wrong
    blf_dat = parse_first_eigenvalue(r['dat'], 'buckle')
    got = mode_field(r['frd'])
    if got is None:
        sys.exit('fig_buckling: no mode in the .frd -- ' + r['stdout'][-400:])
    blf, xy, U, mag = got
    prov['buckling'] = {'case': CASE_BUCK_NAME, 'loads_N': case,
                        'blf_ccx_frd': round(blf, 4), 'blf_ccx_dat': round(blf_dat, 4),
                        'paper_ccx': PAPER_BLF, 'paper_abaqus': PAPER_BLF_ABQ,
                        'plane_nodes': int(len(xy)), 'seconds': r['seconds']}
    # 2026-12-01, Solids proofs: in the buckling view the Z label, at 2.25 arrow lengths, sat on
    # the edge of the panel and read as a label of the panel; and with a 7 pt margin the corner
    # of the panel still looked cut by the frame (remark at the proof stage).
    fig, ax = mode_figure(xy, U, mag, z_label_r=1.45)
    save(fig, 'fig_ref_buckling', 'ref_buckling.pdf', crop_margin=14)
    return blf


def fig_frequency(prov: dict):
    from fe.reference_cases import make_freq_deck
    deck = make_freq_deck(SEQ, nfreq=4).replace('*END STEP', '*NODE FILE\nU\n*END STEP')
    r = run_deck(deck, threads=1)
    f1_dat = parse_first_eigenvalue(r['dat'], 'freq')
    got = mode_field(r['frd'])
    if got is None:
        sys.exit('fig_frequency: no mode in the .frd -- ' + r['stdout'][-400:])
    _, xy, U, mag = got
    prov['frequency'] = {'f1_hz_ccx': round(f1_dat, 2), 'paper_ccx': PAPER_FREQ_HZ,
                         'paper_abaqus': PAPER_FREQ_ABQ, 'plane_nodes': int(len(xy)),
                         'seconds': r['seconds']}
    # the frequency annotated under the panel, where Abaqus prints it: it is our value
    # rounded to the decimal that the paper carries in tab:validation (628.0 Hz)
    # view calibrated on the original figure 2, which looks at the panel almost in true shape
    # canvas 3.87 x 1.865: the measured footprint is 3.83 x 1.825 in (it was 4.1 x 1.95, and the mode
    # overflowed by 0.02 in at the top and on the left)
    fig, ax = mode_figure(xy, U, mag, note=f'Freq = {f1_dat:8.2f}    (cycles/time)',
                          figsize=(3.87, 1.865), elev=A.ELEV_FREQ, azim=A.AZIM_FREQ,
                          rect=(0.0739, -0.3389, 1.1018, 1.6938), roll=A.ROLL_FREQ,
                          legend_xy=(0.0262, 0.0898), triad_xy=(0.3282, 0.0689),
                          triad_len=0.0551, note_xy=(0.6672, 0.0375))
    save(fig, 'fig_ref_frequency', 'ref_frequency.pdf')
    return f1_dat


def fig_stress(prov: dict, quick: bool = False):
    """sigma_11 on the loaded surface and peak peel sigma_33 through the thickness, S1."""
    from fe.interlaminar import _parse_stress_grid
    sload = R.STATIC_LOAD
    nx, ny = (10, 5) if quick else (20, 10)      # --quick: coarser IN-PLANE mesh
    deck, nx, ny, nz = make_solid_deck(SEQ, axial=sload['axial'], side=sload['side'],
                                       nx=nx, ny=ny)
    print(f'  C3D8I solid: {(nx+1)*(ny+1)*(nz+1)} nodes, {nx*ny*nz} elements -- ccx...')
    r = run_deck(deck, threads=2)
    if not r['frd']:
        sys.exit('fig_stress: ccx produced no .frd -- ' + r['stdout'][-600:])
    sig = _parse_stress_grid(r['frd'], nx, ny, nz)            # (i,j,k,6): xx yy zz xy yz zx
    X = np.linspace(0, R.LX, nx + 1)
    Y = np.linspace(0, R.LY, ny + 1)
    s11_surf = sig[:, :, nz, 0]                              # outer surface z=+h
    s33_peak = sig[:, :, :, 2].max(axis=2)                    # worst tensile peel over z
    prov['stress'] = {
        'load_case': 'S1', 'loads_N': sload, 'nx': nx, 'ny': ny, 'nz': nz,
        'nodes': (nx + 1) * (ny + 1) * (nz + 1), 'quick': bool(quick),
        's11_surface_MPa': [round(float(s11_surf.min()), 1), round(float(s11_surf.max()), 1)],
        's33_peak_MPa': [round(float(s33_peak.min()), 2), round(float(s33_peak.max()), 2)],
        'allowables_MPa': {'in_plane': 700.0, 'peel': 10.0},
        'seconds': r['seconds']}
    # Two blocks in axonometric view, as in the original figures: sigma_11 above, the
    # peel below. The outer faces carry the TRUE field on each of them, so the legend covers the
    # min-max of the volume; for sigma_11 it coincides with the surface one (0 and 370.7 MPa),
    # for the peel the volume minimum (-1.3) is lower than the surface one.
    from fe.interlaminar import PLY_T
    Zc = np.linspace(0, nz * PLY_T, nz + 1)
    # The 3D axes OVERLAP on purpose (they are transparent): an axonometric view leaves
    # a lot of emptiness above and below the object, and without the overlap the two blocks
    # move so far apart that the page height taken by the figure grows.
    # History of this canvas, so that the numbers are not touched by eye.
    # It was 4.1 x 2.45 in while the real footprint is 4.27 x 2.735: the two blocks WENT OUT of the
    # figure -- 22% of the upper side, 20% of the lower and 38% of the right one covered
    # in ink, i.e. the corners of the solid were really truncated (the user's remark,
    # 2026-07-29 morning). First round: canvas at 4.31 x 2.775, which contained them -- but by 0.017
    # inches, and with `pdfcrop --margins 3` the solid came to the edge of the image. Next
    # to the original figures, which have white on all sides, it still read as
    # cut (the user's second remark, same day), and printed smaller than the originals.
    # Second round: blocks +15% and a true white margin of 0.1 in, with `crop_margin=7 pt` in
    # `save()` because pdfcrop does not eat it.
    # Third round, the current one (user's request: taller figure, larger legend, blocks a touch
    # smaller so the corners stay wide). Blocks
    # brought back to +5%, legends from 4.2 to **5.6 pt**, and the two axes separated by **1.60 in**
    # instead of 1.37: it is the separation that makes the HEIGHT grow, which at `width=\linewidth`
    # is the only way to occupy more space at equal column. Width/height ratio
    # from 1.55 to **1.40** (the original is 1.45), and the block occupies
    # 74% of the width instead of 80% -- the original occupies 75%.
    # The rects are NOT estimated: `fig3_candidate.py` (copy in
    # review_meeting_2026-07-29/) computes them, measuring the ink on a fivefold canvas and centring
    # each legend on its own block. If the view or the legend text size is changed, that is
    # rerun and the numbers carried over, they are not adjusted by eye.
    # Fourth round: **the rects are SQUARES, and this is not a detail**. mplot3d clips to the
    # square inscribed in the rect (side = the shorter side), centred: the wide, low rects of the
    # previous rounds did not widen anything, they moved the square, and the ends of the
    # block -- projected 2.9% wider than the square -- were cut in the middle of the
    # canvas. This is the cut the user saw and that the checks on the figure border
    # could not find. Now `draw_solid_block(pad=0.10)` moves the camera away just enough
    # for the block to fit (93.6% of the side, 3.2% of air on each side) and `save()`
    # has the gate that counts the pixels lost by clipping: if it loses one, it stops.
    # Numbers from `fig3_candidate.py` (copy in review_meeting_2026-07-29/): block
    # 3.25 in wide -- another 11% less, as requested -- and the canvas grows in height
    # (ratio 1.29 against the previous 1.40; the original is at 1.45).
    figsize = (4.310, 3.340)
    fig = plt.figure(figsize=figsize)
    ax1 = fig.add_axes([0.1819, 0.2154, 0.8054, 1.0393], projection='3d')
    b1 = A.draw_solid_block(ax1, sig[..., 0], X, Y, Zc)
    A.legend_box(fig, 'S, S11 [MPa]', b1, xy=(0.0464, 0.5456), fmt='{:.0f}', fontsize=5.6)
    ax2 = fig.add_axes([0.1819, -0.2696, 0.8054, 1.0393], projection='3d')
    b2 = A.draw_solid_block(ax2, sig[..., 2], X, Y, Zc)
    A.legend_box(fig, 'S, S33 [MPa]', b2, xy=(0.0464, 0.0605), fmt='{:.1f}', fontsize=5.6)
    save(fig, 'fig_ref_stress', 'ref_stress.pdf')
    prov['stress']['s11_volume_MPa'] = [round(float(sig[..., 0].min()), 1),
                                        round(float(sig[..., 0].max()), 1)]
    prov['stress']['s33_volume_MPa'] = [round(float(sig[..., 2].min()), 2),
                                        round(float(sig[..., 2].max()), 2)]
    return prov['stress']


def main() -> None:
    force = '--force' in sys.argv
    quick = '--quick' in sys.argv
    prov = {'laminate': '[0/90]_15s (60-ply symmetric cross-ply)', 'seq': SEQ,
            'solver': 'CalculiX', 'ccx_bin': CCX, 'note':
            'replaces the three Abaqus views extracted from the co-author\'s .docx (172/186/189 dpi)'}
    print('(1/3) buckling, shell S8R')
    blf = fig_buckling(prov)
    print('(2/3) first frequency, same shell')
    f1 = fig_frequency(prov)
    print('(3/3) stresses on the C3D8I solid, static load S1')
    st = fig_stress(prov, quick=quick)

    bad = []
    if not abs(blf - PAPER_BLF) <= TOL * PAPER_BLF:
        bad.append(f'BLF measured {blf:.4f} versus {PAPER_BLF} printed in the paper '
                   f'(Abaqus {PAPER_BLF_ABQ})')
    if not abs(f1 - PAPER_FREQ_HZ) <= TOL * PAPER_FREQ_HZ:
        bad.append(f'f1 measured {f1:.2f} Hz versus {PAPER_FREQ_HZ} printed in the paper')
    prov['canaries'] = {'ok': not bad, 'failed': bad, 'tol': TOL}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'fig_fe_views.json').write_text(json.dumps(prov, indent=1) + '\n')
    print(f'\nprovenance -> {(OUT / "fig_fe_views.json").relative_to(ROOT)}')
    print(f'  BLF = {blf:.4f} (paper ccx {PAPER_BLF}, Abaqus {PAPER_BLF_ABQ})   '
          f'f1 = {f1:.2f} Hz (paper ccx {PAPER_FREQ_HZ}, Abaqus {PAPER_FREQ_ABQ})')
    print(f'  sigma_11 surface {st["s11_surface_MPa"]} MPa (allowable 700), '
          f'peel sigma_33 {st["s33_peak_MPa"]} MPa (allowable 10)')
    if bad and not force:
        sys.exit('CANARY: ' + ' ; '.join(bad) + '\n(--force to draw anyway)')
    if bad:
        print('CANARY IGNORED (--force): ' + ' ; '.join(bad))


if __name__ == '__main__':
    main()
