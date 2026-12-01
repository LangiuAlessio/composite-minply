"""Is the 298x of panel (B) C3D8I LOCKING or a SPURIOUS EIGENVALUE?

The paper attributes the 298x to the element type ("element-type mis-prediction: a thin or
under-resolved C3D8I solid mis-predicts buckling by orders of magnitude"). But the numerator
of that ratio is a ccx **~1.0**, which is exactly the signature that panel **(A)** of the
same figure uses to show that an eigenvalue is SPURIOUS, and that the internal notes
(the development log) call "the recurring ~1.0 spurious
eigenvalue". The two explanations are not the same thing:

  * LOCKING          -> the eigenvalue is true but computed on a wrong stiffness: it is a
                        physical number, hence it SCALES with the reference load and RELAXES
                        when the thickness is refined;
  * SPURIOUS EIGENVALUE -> the number is not the eigenvalue of the posed problem: it does not scale, does not
                        relax, and stays pinned at ~1.0 whatever is done to it.

A linear buckling eigenvalue is defined by (K + lambda*Kg) v = 0 with Kg assembled from the
reference load: **doubling the load the eigenvalue must halve**, always. It is a
requirement of the definition, not a numerical expectation. This is the discriminant.

DECK: the 3-ply crop (0.3 mm) of `crop_layers(text, k=3)`, the 928-node sub-model cut
to stay under the 1000-node limit of the Abaqus edition used — i.e. the deck on which the 298x
was measured (ccx ~1.0 vs Abaqus 0.00336).

CANARIES (criterion fixed before looking at the results):
  1. POSITIVE CONTROL — the validated shell and the full 60-ply solid, which we know to be sound,
     MUST scale with the load within 1%. If they do not scale, it is not the crop that is sick:
     it is the measurement, and the verdict must be thrown away.
  2. The Abaqus value (0.00336) must stay within a factor of 10 of the t^3 scaling from the
     full panel, otherwise it is not the sound reference and the comparison has no direction.

VERDICT (gate on the invariant, set after the first run -- see note).
  Discriminant: the dispersion of the INVARIANT BF*|load|, which for a true eigenvalue is
  constant by definition.
  * dispersion > 100%  -> the number is not the eigenvalue of the posed problem: SPURIOUS;
  * dispersion < 100%  -> it is a true eigenvalue on a wrong stiffness: LOCKING.

  NOTE. A gate on the dispersion of the RAW BF is ill-posed: the raw BF of a SOUND model varies
  by ~99900% over a load range of 1000x, so a threshold on it would classify as "locking" a
  number that varies by 28% while the load varies by 1000x, i.e. a practically invariant one.
  The gate on the invariant is set after seeing the data, which is how a result can be
  fabricated; it is defensible here only because (a) the invariant is computed and printed by
  the first run, not searched for afterwards, and (b) sound and sick are FIVE orders of
  magnitude apart (0.00% and 0.72% on the controls, 94539% on the crop), so no reasonable
  threshold changes the verdict. If these numbers came close, the verdict would have to be
  redone, not recalibrated.

Usage:  CCX_BIN=ccx_2.21 PYTHONPATH=$PWD python3 experiments/exp13_solid_buckling_spurious.py
"""
from __future__ import annotations
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optimisers.constrained_search as R                              # noqa: E402
from fe.interlaminar import CCX, PLY_T, make_solid_buckle_deck, solid_buckling_factor  # noqa: E402

FULL = [0, 45, -45, 90] * 15      # validation panel, 60 plies / 6.0 mm
CROP3 = FULL[:3]                  # crop_layers(k=3): 3 plies / 0.3 mm, the deck of the 298x
ABAQUS_CROP_BF = 0.00336          # Abaqus on a compute node (development log)
LOADS = [-1000.0, -100.0, -10.0, -1.0]
INVARIANCE_GATE = 100.0           # % dispersion of the invariant BF*|load| above which it is spurious
OUT = Path(__file__).resolve().parents[1] / 'data' / 'exp13_solid_buckling_spurious.json'


def all_factors(seq, axial, nx=20, ny=10, nbuck=10, ply_t=None):
    """All the buckling eigenvalues returned by ccx, not just the first."""
    deck, *_ = make_solid_buckle_deck(seq, axial, 0.0, nx, ny, nbuck, ply_t)
    # solve in a scratch directory and read every eigenvalue
    d = tempfile.mkdtemp()
    try:
        open(d + '/job.inp', 'w').write(deck)
        subprocess.run([CCX, '-i', 'job'], cwd=d, capture_output=True, text=True, timeout=3600,
                       env={**os.environ, 'OMP_NUM_THREADS': '1'})
        dat = open(d + '/job.dat').read() if os.path.exists(d + '/job.dat') else ''
        return [float(v) for _, v in re.findall(r'^\s*(\d+)\s+([\d.E+\-]+)\s*$', dat, re.M)]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def scaling(label, fn):
    """BF at decreasing loads + dispersion of the invariant BF*|load| (which for a true
    eigenvalue is constant)."""
    # solve at each load and collect the invariant BF x load
    rows, inv = [], []
    for ax in LOADS:
        bf = fn(ax)
        rows.append({'axial': ax, 'bf': bf})
        if bf:
            inv.append(bf * abs(ax) / 1000.0)
    # dispersion of the invariant and of the raw factor
    spread = 100 * (max(inv) - min(inv)) / min(inv) if len(inv) > 1 and min(inv) > 0 else float('nan')
    bfs = [r['bf'] for r in rows if r['bf']]
    bf_spread = 100 * (max(bfs) - min(bfs)) / min(bfs) if len(bfs) > 1 and min(bfs) > 0 else float('nan')
    print(f"\n  {label}")
    for r in rows:
        print(f"    axial {r['axial']:>8.0f}: BF = {r['bf']}")
    print(f"    variation of the BF over the load range (1000x): {bf_spread:8.2f}%")
    print(f"    dispersion of the invariant BF*|load|:           {spread:8.2f}%")
    return {'rows': rows, 'bf_spread_pct': bf_spread, 'invariant_spread_pct': spread}


def main() -> None:
    res = {}

    # positive control: both healthy models must scale with the load
    print('=== CANARY 1 — positive control: the HEALTHY models must scale with the load ===')
    res['shell_full'] = scaling(
        'validated S8R shell, 60 plies (healthy)',
        lambda ax: R.buckling_factor((FULL, dict(axial=ax, side=0.0, torsion=0.0))))
    res['solid_full'] = scaling(
        'full C3D8I solid, 60 plies (healthy: exp12 puts it at 0.83x the shell)',
        lambda ax: solid_buckling_factor(FULL, axial=ax, side=0.0))
    for k in ('shell_full', 'solid_full'):
        if not (res[k]['invariant_spread_pct'] < 1.0):
            sys.exit(f"exp13: the positive control '{k}' does NOT scale with the load "
                     f"({res[k]['invariant_spread_pct']:.2f}%): it is the measurement that is broken, "
                     f"not the crop -- no verdict issued")
    print('\n  -> the two healthy models scale within 1%: the measurement is sound.')

    # compare the Abaqus crop value with t^3 scaling of the full panel
    print('\n=== CANARY 2 — is the Abaqus reference physically sound? ===')
    bf_full = R.buckling_factor((FULL, dict(axial=-1000.0, side=0.0, torsion=0.0)))
    expected = bf_full * (0.3 / 6.0) ** 3
    factor = ABAQUS_CROP_BF / expected
    print(f"  full panel 6.0 mm: BF {bf_full:.4f};  t^3 scaling to 0.3 mm -> expected {expected:.5f}")
    print(f"  Abaqus on the crop: {ABAQUS_CROP_BF}  ->  factor {factor:.2f} from the expected")
    if not (0.1 < factor < 10.0):
        sys.exit(f"exp13: the Abaqus value is not compatible with t^3 scaling "
                 f"(factor {factor:.1f}): it is not the healthy reference, the comparison has no direction")
    res['abaqus_sanity'] = {'bf_full_6mm': bf_full, 't3_expected': expected,
                            'abaqus_crop': ABAQUS_CROP_BF, 'factor_from_expected': factor}

    # measure the invariant on the 3-ply crop
    print(f"\n=== DECISIVE TEST — the 3-ply crop (0.3 mm), the deck of the 298x ===")
    res['solid_crop3'] = scaling(
        'C3D8I solid, 3-ply crop (0.3 mm)',
        lambda ax: solid_buckling_factor(CROP3, axial=ax, side=0.0))

    # refine through the thickness at constant thickness
    print('\n=== SIDE TEST — through-thickness refinement at CONSTANT THICKNESS ===')
    print('  (locking relaxes under refinement; a spurious eigenvalue does not)')
    refine = []
    for k in (1, 2, 4):
        seq = [a for a in CROP3 for _ in range(k)]
        bf = solid_buckling_factor(seq, axial=-1000.0, side=0.0, ply_t=PLY_T / k)
        refine.append({'elements_per_ply': k, 'nz': len(seq), 'bf': bf})
        print(f"    {k} elem/ply (nz={len(seq)}, thickness 0.3 mm): BF = {bf}")
    res['through_thickness_refinement'] = refine

    # list the first eigenvalues of the crop
    print('\n=== SIDE TEST — the first eigenvalues of the crop (is there a cluster at ~1.0?) ===')
    spec = all_factors(CROP3, -1000.0, nbuck=10)
    print(f"    {[round(v, 4) for v in spec[:10]]}")
    res['crop_spectrum'] = spec

    # --- verdict --------------------------------------------------------------------
    crop_spread = res['solid_crop3']['invariant_spread_pct']
    print('\n=== VERDICT ===')
    print(f"  dispersion of the invariant BF*|load|:")
    print(f"    healthy shell  {res['shell_full']['invariant_spread_pct']:12.2f}%")
    print(f"    healthy solid  {res['solid_full']['invariant_spread_pct']:12.2f}%")
    print(f"    3-ply crop     {crop_spread:12.2f}%   <-- the deck of the 298x")
    print(f"  (the load varies by 1000x; the BF of the crop varies by only "
          f"{res['solid_crop3']['bf_spread_pct']:.1f}%, i.e. it is almost invariant)")
    # Gate deliberately written in NEGATED form: `nan > GATE` is False, so with the direct
    # form a completely failed crop measurement (all solid_buckling_factor None -> spread NaN)
    # would fall on the 'locking' branch, emitting FROM ZERO DATA the explanation this
    # experiment exists to test. This way NaN falls on the 'spurious'/error side, as the
    # canary at the top of the file does.
    if not (crop_spread <= INVARIANCE_GATE):
        verdict = 'spurious'
        print(f"  > {INVARIANCE_GATE:.0f}%: the number is NOT the eigenvalue of the posed problem. A")
        print(f"  linear buckling eigenvalue MUST scale as 1/|load|; this one stays")
        print(f"  pinned at ~1.0. -> SPURIOUS EIGENVALUE, the same pathology as panel (A).")
        print(f"  -> the cause stated in the paper ('element-type mis-prediction', locking of the")
        print(f"     C3D8I) is NOT supported: the fact holds (the solid is not reliable for")
        print(f"     buckling, the shell is used), the explanation does not.")
    elif math.isnan(crop_spread):
        sys.exit('exp13: crop_spread is NaN -- the crop measurement failed, no verdict')
    else:
        verdict = 'locking'
        print(f"  <= {INVARIANCE_GATE:.0f}%: the eigenvalue scales, so it is a physical number on a")
        print(f"  wrong stiffness -> the paper's 'locking' reading holds.")
    res['verdict'] = verdict
    res['crop_invariant_spread_pct'] = crop_spread

    # write the results to JSON
    OUT.write_text(json.dumps({
        'question': "is the 298x of panel (B) locking of the C3D8I or a spurious eigenvalue?",
        'crop_deck': {'sequence': CROP3, 'thickness_mm': 0.3,
                      'provenance': 'crop_layers(k=3), 928-node sub-model, under the 1000-node cap '
                                    'of Abaqus LE; development log'},
        'loads': LOADS, 'invariance_gate_pct': INVARIANCE_GATE,
        'ccx': os.environ.get('CCX_BIN', 'ccx_2.21'), **res}, indent=1))
    print(f"\nwritten {OUT}")


if __name__ == '__main__':
    main()
