"""Panel (C) of the pitfall figure: the free-edge peel is SINGULAR.

Rebuilds the data of panel (C), which had never been saved in the repo. The two curves of the panel are TWO DIFFERENT
EVALUATORS, not two post-processings of the same field:

  red    "naive point-max"  -> pointwise maximum of |SZZ| from the S8R SHELL
                               EXPANSION, i.e. `peel_max` of
                               `optimisers.constrained_search.static_metrics`.
                               This is the quantity that the docstring of that module
                               explicitly calls "an ESTIMATE ... junk".
  green  "averaged"         -> Whitney-Nuismer criterion averaged over the 3D SOLID,
                               i.e. `Q`/`peel` of `fe.interlaminar.interlaminar`.

The point of the figure: the red one does NOT converge under refinement (Pipes-Pagano
singularity), the green one does.

STATUS (2026-07-20): this script does the SOLID side. The SHELL side (red curve,
`peel_max` of static_metrics) is now in exp10b_shell_peel_mesh_sweep.py: the freeze
of the mesh in `constrained_search` -- module-constant NX,NY, a static deck that
died with "division by zero" beyond 20x10 -- has been lifted (make_ccx_deck accepts
mesh=(nx,ny), default byte-identical). The shell point-max diverges 4.5x
(10x6 .. 40x20), like the solid here.

Usage:  CCX_BIN=ccx_2.21 PYTHONPATH=$PWD python3 experiments/exp10_peel_mesh_sweep.py
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fe.interlaminar import interlaminar  # noqa: E402

SEQ = [0, 45, -45, 90] * 6          # 24 plies, the documented default of the module
MESHES = [(10, 6), (20, 10), (30, 16), (40, 20)]
OUT = Path(__file__).resolve().parents[1] / 'data' / 'exp10_peel_mesh_sweep.json'

# TWO load cases, and the reason why the first one is not enough (2026-08-26).
#
# `demo_compression` is the historical case of this module (the old 0.44 factor applied to the
# reference loads): it is in COMPRESSION. With the corrected .frd parser -- it used to silently
# discard every row with negative sigma_xx, i.e. almost all of them, under compression -- one finds
# that there the averaged peel is **identically zero at every mesh**: the band average of sigma_zz
# is taken as its positive part (<sigma_zz>+, by definition of the criterion) and under that load it is
# compressive everywhere. The peel term of the criterion switches off and Q is held up by the two
# interlaminar shear terms. The contrast "pointwise maximum that diverges versus average that does not" cannot
# be demonstrated there on the peel: the average is not bounded, it is absent.
#
# `campaign_S1` is instead the load that the campaign actually uses (STATIC_LOAD of the
# search module, in tension), and there the contrast exists and is measured on the peel, which is what the paper
# states. Both are swept: the first because it is the history of this experiment and must be kept,
# the second because it is what supports the paragraph of the manuscript.
from optimisers.constrained_search import STATIC_LOAD  # noqa: E402

LOAD_CASES = {
    'demo_compression': {'axial': -20000 * 0.44, 'side': 5000 * 0.44},
    'campaign_S1': {'axial': STATIC_LOAD['axial'], 'side': STATIC_LOAD['side']},
}
#: The case on which panel (C) of the figure and the sentence of the manuscript rest.
FIGURE_CASE = 'campaign_S1'


def sweep(case_name: str, axial: float, side: float) -> list:
    """A mesh sweep on one load case. Returns the rows, not just prints them."""
    rows = []
    print(f"\n=== {case_name}: axial={axial:g}, side={side:g} ===")
    for nx, ny in MESHES:
        r = interlaminar(SEQ, axial=axial, side=side, nx=nx, ny=ny)
        if 'error' in r:
            sys.exit(f'exp10: ccx failed on {case_name} {nx}x{ny}: {r}')
        rows.append({'nx': nx, 'ny': ny, 'nz': r['nz'],
                     'peel_point': r['peel_point'], 'peel_avg': r['peel'],
                     'Q': r['Q'], 'bc_resid': r['bc_resid']})
        print(f"{nx:3d} x{ny:3d}  point={r['peel_point']:9.4g}  avg={r['peel']:9.4g}  "
              f"Q={r['Q']:9.3g}  bc_resid={r['bc_resid']:7.3g}")
    return rows


def _factor(vals) -> float:
    """max/min, which is the convention with which the manuscript reports the sweep factors."""
    lo = min(vals)
    return float('inf') if lo == 0 else max(vals) / lo


def main() -> None:
    cases = {}
    for name, ld in LOAD_CASES.items():
        rows = sweep(name, ld['axial'], ld['side'])
        point_f = _factor([r['peel_point'] for r in rows])
        avg_f = _factor([r['peel_avg'] for r in rows])
        q_f = _factor([r['Q'] for r in rows])
        print(f"  factors (max/min): point {point_f:.1f}x | "
              f"mean peel {'absent (identically 0)' if avg_f == float('inf') else f'{avg_f:.1f}x'}"
              f" | Q {q_f:.2f}x {'increasing' if rows[-1]['Q'] > rows[0]['Q'] else 'decreasing'}")
        bc = [r['bc_resid'] for r in rows]
        if bc[-1] > bc[0]:
            # The residual of the free-surface condition on the recovered tau should be
            # ~0 and DECREASE with refinement. It rises: the equilibrium recovery degrades
            # on the fine meshes. It is not an effect of the parser correction -- it is a problem
            # of the recovery that the correction has stopped masking, because a field largely
            # zeroed satisfied a free-surface condition perfectly well.
            print(f"  WARNING: bc_resid grows with refinement ({bc[0]:.3g} -> {bc[-1]:.3g} "
                  f"MPa): the equilibrium recovery degrades on the fine meshes.")
        cases[name] = {'axial': ld['axial'], 'side': ld['side'], 'rows': rows,
                       'point_factor': point_f, 'peel_avg_factor': None if avg_f == float('inf') else avg_f,
                       'Q_factor': q_f, 'peel_avg_absent': avg_f == float('inf')}

    # CANARIES, on the case that supports the figure and the sentence of the manuscript.
    fig = cases[FIGURE_CASE]
    if fig['point_factor'] < 3.0:
        sys.exit(f"exp10: on {FIGURE_CASE} the point-max does NOT diverge "
                 f"({fig['point_factor']:.1f}x): panel (C) is no longer supported by the data")
    if fig['Q_factor'] > 3.0:
        sys.exit(f"exp10: on {FIGURE_CASE} the averaged criterion varies too much "
                 f"({fig['Q_factor']:.1f}x): the green half of panel (C) does not hold")
    if fig['peel_avg_absent']:
        sys.exit(f"exp10: on {FIGURE_CASE} the averaged peel is identically zero: the "
                 f"peel-versus-peel contrast cannot be demonstrated on this load case")

    OUT.write_text(json.dumps(
        {'sequence': SEQ, 'meshes': MESHES, 'figure_case': FIGURE_CASE,
         'ccx': __import__('fe.ccx_bin', fromlist=['resolved']).resolved(),
         'note': 'Two load cases since 26/08/2026: demo_compression is the historical one of '
                 'this module, campaign_S1 is the load of the campaign and the one on which '
                 'panel (C) and the sentence of the manuscript rest. Under compression the '
                 'averaged peel is identically zero (the band average is taken as its positive '
                 'part, and there the mean sigma_zz is compressive), so the '
                 'peel-versus-peel contrast cannot be demonstrated on that case.',
         # compatibility: the historical consumers read 'rows' and 'axial'/'side'
         'axial': cases[FIGURE_CASE]['axial'], 'side': cases[FIGURE_CASE]['side'],
         'rows': cases[FIGURE_CASE]['rows'],
         'cases': cases}, indent=1) + '\n')
    print(f'\nwritten {OUT} (figure and manuscript: case {FIGURE_CASE})')


if __name__ == '__main__':
    main()
