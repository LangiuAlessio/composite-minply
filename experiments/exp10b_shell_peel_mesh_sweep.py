"""Panel (C), SHELL side: the free-edge peel is SINGULAR on the S8R expansion too.

Companion of exp10_peel_mesh_sweep.py. That one does the curve on the 3D SOLID
(`fe.interlaminar`, already parametrised in nx,ny,nz). This one does the RED curve
of panel (C) as it really is in the published figure: the point-max of |SZZ|
from the S8R SHELL EXPANSION, i.e. `peel_max` of
`optimisers.constrained_search.static_metrics` -- the quantity that the docstring
of that module calls "an ESTIMATE ... junk", and which at 20x10 is 45.06 MPa
(inside the range of the published red points [9.8 .. 62]).

Why it exists (2026-07-20): as long as the shell mesh lived in the
module constants `NX, NY` (grid `_ID/_NODES/_ELEMS` frozen at import time
while clamp/tip recomputed from the runtime NX,NY), changing it made the deck die
with "division by zero" (empty `tip` -> `sum/len(tip)`). Now `make_ccx_deck`
accepts `mesh=(nx,ny[,lx,ly])` and rebuilds the WHOLE consistent grid; mesh=None
stays byte-identical to the published campaign. This script exploits the fix.

Two canaries:
  (1) REGRESSION: the default deck (mesh=None) must reproduce the hashes of the
      pre-refactor deck (buckling and static), otherwise the fix has changed the
      campaign and the numbers of the paper are no longer those.
  (2) FIGURE: the shell point-max must DIVERGE with refinement (>3x),
      otherwise panel (C) no longer says what the caption states.

Usage (on a compute node, not on a local machine):
  ./code/run_remote.sh experiments.exp10b_shell_peel_mesh_sweep
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimisers.constrained_search import (  # noqa: E402
    make_ccx_deck, make_ccx_static_deck, static_metrics, CASES)

# --- physical case: same as exp10, so shell (red) and solid (green) are the
#     SAME load evaluated in two ways, not two unrelated experiments.
SEQ = [0, 45, -45, 90] * 6            # 24 plies, the documented default of the module
AXIAL, SIDE = -20000 * 0.44, 5000 * 0.44
SLOAD = dict(axial=AXIAL, side=SIDE, torsion=0.)
MESHES = [(10, 6), (20, 10), (30, 16), (40, 20)]     # same meshes as exp10

# --- regression canary: hashes of the default deck captured BEFORE the refactor
#     (seq=[0,45,-45,90]*6, case=CASES['c3_combo'], mesh=None). 
BASELINE = dict(
    seq=[0, 45, -45, 90] * 6, case='c3_combo',
    buck_sha='c32ee0f15094426ed558f91f755902e2ad04757b399dfe075bd2d7140819018a',
    stat_sha='da92cec3b6216616c9989239a01f1cba8207d9045447174df1000439e289cfe8')

OUT = Path(__file__).resolve().parents[1] / 'experiments' / '_out' / 'exp10b_shell_peel_mesh_sweep.json'


def _regression_canary() -> None:
    """mesh=None must reproduce the pre-refactor decks byte-for-byte."""
    seq, case = BASELINE['seq'], CASES[BASELINE['case']]
    buck = hashlib.sha256(make_ccx_deck(seq, case).encode()).hexdigest()
    stat = hashlib.sha256(make_ccx_static_deck(seq, case).encode()).hexdigest()
    if buck != BASELINE['buck_sha']:
        sys.exit(f"exp10b REGRESSION: default buckling deck changed\n  got {buck}\n  exp {BASELINE['buck_sha']}\n"
                 "the mesh refactor altered the PUBLISHED campaign -- do not trust downstream numbers")
    if stat != BASELINE['stat_sha']:
        sys.exit(f"exp10b REGRESSION: default static deck changed\n  got {stat}\n  exp {BASELINE['stat_sha']}")
    print('regression canary OK: default (mesh=None) deck is byte-identical to the pre-refactor campaign')


def main() -> None:
    _regression_canary()
    rows = []
    for nx, ny in MESHES:
        m = static_metrics((SEQ, SLOAD, (nx, ny)))          # <-- the 3rd element is the mesh
        pm = m.get('peel_max', float('inf'))     # on error static_metrics returns inf WITHOUT the key
        if not (pm < float('inf')) or pm <= 0.0:
            sys.exit(f"exp10b: static_metrics failed or degenerate on {nx}x{ny}: {m}")
        rows.append({'nx': nx, 'ny': ny,
                     'peel_max': pm,                # point-max |SZZ| (red, singular)
                     'peel_p95': m['peel'],          # 95th percentile (robust averaged peak)
                     'sx': m['sx'], 'disp': m['disp']})
        print(f"{nx:3d} x{ny:3d}  peel_max(point)={m['peel_max']:9.4g}  peel_p95={m['peel']:9.4g}  "
              f"|U|max={m['disp']:8.4g}")

    point = [r['peel_max'] for r in rows]
    spread = max(point) / min(point)
    print(f"\nshell point-max: factor {spread:.1f}x between coarsest and finest mesh  -> does NOT converge")

    if spread < 3.0:
        sys.exit(f"exp10b: the point-max of the SHELL does NOT diverge ({spread:.1f}x): panel (C) "
                 "is not supported on the shell side, do not draw it this way")

    result = {'sequence': SEQ, 'axial': AXIAL, 'side': SIDE,
              'ccx': os.environ.get('CCX_BIN', 'ccx_2.21'),
              'evaluator': 'shell S8R expansion peel_max (optimisers.constrained_search.static_metrics)',
              'baseline_regression': BASELINE, 'spread_point_max': spread, 'rows': rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    print(f"\nwritten {OUT}")
    print("=== JSON-STDOUT-BEGIN ===")
    print(json.dumps(result))
    print("=== JSON-STDOUT-END ===")


if __name__ == '__main__':
    main()
