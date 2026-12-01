#!/usr/bin/env python3
"""Abaqus/Viewer-style rendering for the three views of the reference model.

Why it exists. Until 2026-07-27 Figures 1-3 were screenshots from the co-author's Abaqus session,
at 172/186/189 dpi against the 600 that Springer asks for. Redoing them in-house solved the
resolution but changed the look: flat maps with axes in millimetres instead of the
three-dimensional views the co-author had produced. The co-author preferred them as they were
(2026-07-28), so the views are recomputed here BUT drawn like his: same colour scale,
same banded legend, same axis triad, solid block in axonometric view. Vector output, so
resolution ceases to be a quantity in play.

The colour ramp is NOT invented nor approximated by a matplotlib colormap: the twelve
colours are sampled pixel by pixel from the legend of `gc_buckling.png`, the co-author's
original figure (now in `archive/figure-gc-superate-2026-07-27/`). They are the RGB values
that Abaqus prints, in the order in which it prints them.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d

# from maximum to minimum, as the Abaqus legend lists them
_ABQ_TOP_DOWN = [(255, 0, 0), (255, 93, 0), (255, 185, 0), (232, 255, 0), (139, 255, 0),
                 (46, 255, 0), (0, 255, 46), (0, 255, 139), (0, 255, 232), (0, 185, 255),
                 (0, 93, 255), (0, 0, 255)]
BANDS = [tuple(c / 255 for c in rgb) for rgb in reversed(_ABQ_TOP_DOWN)]   # min -> max
CMAP = ListedColormap(BANDS)
NBANDS = 12
FONT = 'DejaVu Sans'

# View and focal length calibrated on the original figure, not chosen by eye. The four vertices
# of the panel in `gc_buckling.png` sit at (443,144), (1066,141), (977,336), (322,409)
# pixels: the two short edges measure 290 and 214 px, i.e. the co-author's view has
# PERSPECTIVE -- in orthographic they would be equal, which is why the first
# attempt, orthographic, could not resemble it however much the angles were turned.
#
# The Procrustes fit on the four vertices gives a residual of 2.6% ONLY if reflections are
# admitted: his view is mirrored with respect to our axes, because in his model the width
# grows on the other side. Mirroring our drawing to make it match would mean flipping a
# field that is NOT symmetric in y (the cut unsweeps it), i.e. lying about the figure.
# Among the NON-mirrored views the most similar was taken --
# Abaqus isometric azimuth, low elevation, marked perspective.
ELEV, AZIM, FOCAL = 20.0, -60.0, 1.5

# The view is NOT the same in the co-author's two figures, and must be calibrated on each. In
# his Figure 2 the panel is seen almost in true shape: the ratio between the projected sides is
# 1.94 against the real 2.0 (in Figure 1 it is 2.53), i.e. he looks at it almost perpendicularly
# instead of edge-on. Hence the high elevation of the modal view.
ELEV_FREQ, AZIM_FREQ = 68.0, -80.0
# The azimuth was rotated from -96 to -80 to SEPARATE the Y and Z axes of the triad, which at -96
# were projected almost on top of each other (2-6 degrees apart; at -80 they are 10). Rotating
# the azimuth does however tilt the lower edge of the panel: the `roll` -- rotation in the image
# plane, which touches neither view nor field -- brings it back to horizontal. The value is not
# by eye: it is a bisection on the angle of the projected edge, which closes at 0.00 degrees.
ROLL_FREQ = 9.4

# Amplification of the deformed shape, as a fraction of the panel length. An eigenvector has
# arbitrary scale, so this is a DRAWING parameter -- the same "deformation scale
# factor" that Abaqus chooses by itself. At 0.03-0.13 the plate reads as an inclined plane:
# the bending is there (the profile of uz along the span is 0, -0.02, -0.18, -0.53, -1.00, i.e.
# a bent cantilever) but cannot be seen. At 0.20 the curvature can be read, which is the point of a
# mode figure.
AMPL = 0.20


def band_colors(values, vmin: float, vmax: float):
    """Band colour for each value, with the twelve equal Abaqus intervals."""
    bounds = np.linspace(vmin, vmax, NBANDS + 1)
    return CMAP(BoundaryNorm(bounds, NBANDS)(np.asarray(values))), bounds


def legend_box(fig, title: str, bounds, xy=(0.015, 0.42), size=None,
               fmt='{:.2f}', fontsize=7.5, lead=1.2) -> None:
    """The Abaqus legend: stacked bands, tick marks, values on the right, black frame.

    The height is NOT a fixed fraction of the figure: it is computed from the thirteen labels
    it must contain, at the size in points they will have. With a fixed fraction the
    legend fitted as long as the figure was large and collapsed as soon as it was shrunk --
    which is exactly what was done to print it at 1:1 in a column.
    """
    W, H = (s * 72 for s in fig.get_size_inches())          # figure in points
    fx, fy = (lambda p: p / W), (lambda p: p / H)           # points -> figure fraction
    lx, ly = xy
    # The frame starts 5 pt to the left of the colour bar: if `lx` is closer to the margin
    # than that, the LEFT side of the box falls outside the canvas and vanishes -- the other
    # three remain, and the legend looks open on the left. It really happened, with lx=0.015 on
    # a 295 pt figure. We move inwards instead of drawing a clipped rectangle.
    lx = max(lx, fx(6.0))
    if size is None:
        lw = fx(10.0)                                        # colour bar, 10 pt
        lh = fy((NBANDS + 1) * fontsize * lead)              # what the 13 labels need
    else:
        lw, lh = size
    tick, gap = fx(4.0), fx(7.0)
    for i in range(NBANDS):
        fig.patches.append(plt.Rectangle((lx, ly + i * lh / NBANDS), lw, lh / NBANDS,
                                         transform=fig.transFigure, facecolor=BANDS[i],
                                         edgecolor='none', zorder=5))
    label_w = fx(fontsize * 0.62 * max(len(fmt.format(b)) for b in bounds))
    # The TITLE can be wider than the column of labels -- "S, S11 [MPa]" against
    # "331" -- and then it breaks through the frame on the right. It happened with the 5.6 pt body of
    # figure 3 (2026-07-29). The title width is MEASURED on the renderer instead of
    # being estimated from an average character width: the estimate fails on titles with
    # parentheses and digits, and it is the kind of error that is only seen in print.
    title_art = fig.text(lx - fx(3), ly + lh + fy(fontsize * 1.4), title,
                         fontsize=fontsize + 0.5, va='center', ha='left', family=FONT,
                         zorder=6)
    try:
        rend = fig.canvas.get_renderer()
        title_w = title_art.get_window_extent(renderer=rend).width / (W / 72 * fig.dpi)
    except Exception:                        # backend without renderer: fall back to the estimate
        title_w = fx(fontsize * 0.62 * len(title))
    box_w = max(lw + tick + gap + label_w + fx(8), title_w + fx(5))
    fig.patches.append(plt.Rectangle((lx - fx(5), ly - fy(fontsize * 0.9)),
                                     box_w, lh + fy(fontsize * 3.2),
                                     transform=fig.transFigure, fill=False,
                                     edgecolor='black', lw=0.8, zorder=4))
    for i, b in enumerate(bounds):
        y = ly + i * lh / NBANDS
        fig.text(lx + lw + tick + gap, y, fmt.format(b), fontsize=fontsize, va='center',
                 ha='left', family=FONT, zorder=6)
        fig.add_artist(plt.Line2D([lx + lw, lx + lw + tick], [y, y],
                                  transform=fig.transFigure, color='black', lw=0.7,
                                  zorder=6))


def axis_triad(fig, ax, scale, xy=(0.30, 0.13), length=0.052, figsize=(7.2, 3.0)) -> None:
    """x/y/z triad projected with the same view, as in Abaqus.

    The directions are taken from a SMALL displacement around the centre of the scene, not
    from the full axis vectors: in perspective projection the projected direction depends
    on where the point is, and using (LX,0,0) gave a triad that contradicted the drawing --
    X pointed up while the long side of the panel was horizontal.
    """
    M = ax.get_proj()
    c = np.array([scale[0] / 2, scale[1] / 2, 0.0])
    eps = 0.01 * max(scale[0], scale[1])
    o = np.array(proj3d.proj_transform(*c, M)[:2])
    x0, y0 = xy
    ar = figsize[0] / figsize[1]
    # The labels sit at DIFFERENT distances from the origin (Z further out, Y further in): with
    # the nearly top-down view of the modal figure, Y and Z are projected about ten degrees
    # from each other and with the same radius the two texts ended up printed on top of each other.
    for name, vec, col, lab_r in (('X', c + [eps, 0, 0], (0.85, 0, 0), 1.45),
                                  ('Y', c + [0, eps, 0], (0, 0.60, 0), 1.30),
                                  ('Z', c + [0, 0, eps], (0, 0, 0.85), 2.25)):
        p = np.array(proj3d.proj_transform(*vec, M)[:2]) - o
        d = p / np.linalg.norm(p)
        fig.add_artist(plt.matplotlib.patches.FancyArrow(
            x0, y0, d[0] * length, d[1] * length * ar, transform=fig.transFigure,
            color=col, width=0.004, head_width=0.014, head_length=0.016,
            length_includes_head=True, zorder=7))
        fig.text(x0 + d[0] * length * lab_r, y0 + d[1] * length * lab_r * ar, name,
                 fontsize=8, weight='bold', ha='center', va='center', family=FONT,
                 zorder=7)


def draw_deformed_surface(fig, ax, xy, U, mag, ampl=AMPL, elev=ELEV, azim=AZIM,
                          focal=FOCAL, subdiv=3, edge=True, roll=0.0) -> None:
    """Deformed surface of a mode, coloured in bands on the normalised magnitude.

    `subdiv` refines the DRAWING mesh (not the FE one): colouring by face, the band edges
    would otherwise follow the triangles, and would look jagged.

    View and focal length are not chosen by eye: they come from the fit on the four vertices of the
    panel in the co-author's original figure (see ELEV/AZIM/FOCAL).
    """
    from matplotlib.tri import Triangulation, UniformTriRefiner, LinearTriInterpolator

    mn = mag / mag.max()
    LX, LY = xy[:, 0].max(), xy[:, 1].max()
    scale = ampl * LX / np.abs(U).max()
    P = np.column_stack([xy[:, 0] + scale * U[:, 0], xy[:, 1] + scale * U[:, 1],
                         scale * U[:, 2]])
    tri = Triangulation(xy[:, 0], xy[:, 1])
    ref = UniformTriRefiner(tri)
    rtri, rvals = ref.refine_field(mn, triinterpolator=LinearTriInterpolator(tri, mn),
                                   subdiv=subdiv)
    rP = [ref.refine_field(P[:, k], triinterpolator=LinearTriInterpolator(tri, P[:, k]),
                           subdiv=subdiv)[1] for k in range(3)]
    P = np.column_stack(rP)
    faces = P[rtri.triangles]
    cols, _ = band_colors(rvals[rtri.triangles].mean(1), 0.0, 1.0)
    ax.add_collection3d(Poly3DCollection(faces, facecolors=cols, edgecolors=cols,
                                         linewidths=0.25, shade=False, antialiased=False))
    zr = max(np.abs(P[:, 2]).max(), 1e-9)
    ax.set_xlim(0, LX)
    ax.set_ylim(0, LY)
    ax.set_zlim(-zr, zr)
    ax.set_box_aspect((LX, LY, 2 * zr))          # true physical proportions
    ax.set_proj_type('persp', focal_length=focal)
    ax.view_init(elev=elev, azim=azim, roll=roll)
    ax.set_axis_off()
    if edge:
        _outline(ax, xy, U, scale, LX, LY)
    return LX, LY, zr


def _outline(ax, xy, U, scale, LX, LY, n=60):
    """Outer edge of the model, like the feature edge that Abaqus draws."""
    def at(px, py):
        i = int(np.argmin((xy[:, 0] - px) ** 2 + (xy[:, 1] - py) ** 2))
        return (xy[i, 0] + scale * U[i, 0], xy[i, 1] + scale * U[i, 1], scale * U[i, 2])
    t = np.linspace(0, 1, n)
    for a, b in (((0, 0), (LX, 0)), ((LX, 0), (LX, LY)),
                 ((LX, LY), (0, LY)), ((0, LY), (0, 0))):
        pts = [at(a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])) for s in t]
        P = np.array(pts)
        ax.plot(P[:, 0], P[:, 1], P[:, 2], color='black', lw=0.5, zorder=10)


def _refine2d(A, U, V, k):
    """Bilinear interpolation of A(len(U), len(V)) onto a grid k times finer."""
    u = np.linspace(U[0], U[-1], (len(U) - 1) * k + 1)
    v = np.linspace(V[0], V[-1], (len(V) - 1) * k + 1)
    tmp = np.empty((len(u), len(V)))
    for j in range(len(V)):
        tmp[:, j] = np.interp(u, U, A[:, j])
    out = np.empty((len(u), len(v)))
    for i in range(len(u)):
        out[i, :] = np.interp(v, V, tmp[i, :])
    return out, u, v


def _face_quads(A, U, V, place, k):
    F, u, v = _refine2d(A, U, V, k)
    quads, vals = [], []
    for i in range(len(u) - 1):
        for j in range(len(v) - 1):
            quads.append([place(u[i], v[j]), place(u[i + 1], v[j]),
                          place(u[i + 1], v[j + 1]), place(u[i], v[j + 1])])
            vals.append(0.25 * (F[i, j] + F[i + 1, j] + F[i + 1, j + 1] + F[i, j + 1]))
    return quads, vals


def draw_solid_block(ax, field, X, Y, Z, elev=24, azim=-62, focal=2.5, k=6, pad=0.10):
    """Solid block in axonometric view, outer faces coloured in bands on the field.

    The bottom is not drawn: it is not visible from this view and is worth a fifth of the polygons.

    `pad` widens the axis limits around the centre of the model, i.e. MOVES the
    camera AWAY: the block stays identical, it shrinks inside the frame. This is needed because
    mplot3d **clips to its own frame, which is a SQUARE**: `ax.get_window_extent()`
    is not the rect passed to `add_axes` -- mplot3d takes its shorter side and centres it.
    Our block, wide and low, came out projected **2.9% wider than the square**
    and the two ends were cut OFF THERE, halfway across the canvas: invisible to a check
    on the ink at the figure border, which indeed said "clean" for two rounds while
    the corners were really disappearing (the user's remark, 2026-07-29, three times before
    we looked in the right place). With `pad=0.10` the block occupies 93.5% of the side and
    leaves 3.2% of room on each side. The corresponding gate is in `fig3_candidate.py`: it draws
    with and without `set_clip_on`, and the two inks must coincide EXACTLY.
    The modal views do not have the problem (a flat surface fits inside): verified
    with the same comparison, zero pixels of difference.
    """
    nx, ny, nz = len(X) - 1, len(Y) - 1, len(Z) - 1
    quads, vals = [], []
    for A, U, V, place in (
            (field[:, :, nz], X, Y, lambda a, b: (a, b, Z[-1])),        # outer surface
            (field[:, 0, :], X, Z, lambda a, b: (a, Y[0], b)),          # side y=0
            (field[:, ny, :], X, Z, lambda a, b: (a, Y[-1], b)),        # side y=LY
            (field[nx, :, :], Y, Z, lambda a, b: (X[-1], a, b)),        # loaded end
            (field[0, :, :], Y, Z, lambda a, b: (X[0], a, b))):         # clamped end
        q, v = _face_quads(A, U, V, place, k)
        quads += q
        vals += v
    vmin, vmax = float(field.min()), float(field.max())
    cols, bounds = band_colors(vals, vmin, vmax)
    ax.add_collection3d(Poly3DCollection(quads, facecolors=cols, edgecolors=cols,
                                         linewidths=0.1, shade=False, antialiased=False,
                                         zsort='average'))
    # limits widened by `pad` around the centre: proportions intact (the three intervals
    # grow by the same factor, so `set_box_aspect` stays the true one), object
    # smaller inside the square of the frame
    for lim, hi in ((ax.set_xlim, X[-1]), (ax.set_ylim, Y[-1]), (ax.set_zlim, Z[-1])):
        lim(hi / 2 - hi * (1 + pad) / 2, hi / 2 + hi * (1 + pad) / 2)
    ax.set_box_aspect((X[-1], Y[-1], Z[-1]))
    ax.set_proj_type('persp', focal_length=focal)   # like the modal views, and like Abaqus
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    # Transparent background: the two panels of the stress figure have OVERLAPPING axes
    # (this makes them large without moving them apart), and the opaque frame of the second cut
    # the block of the first horizontally.
    ax.patch.set_visible(False)
    return bounds
