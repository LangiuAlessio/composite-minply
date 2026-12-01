"""Panel (B) of the pitfall figure: is the 298x ccx/Abaqus or ccx/validated-shell?

The body of the paper and the caption of Fig. 9 say that the C3D8I solid gets the
buckling wrong "relative to the validated shell"; the axis of panel (B) says instead
"| ccx / Abaqus |". These are two different denominators and only one can be the right one.
The difference is operational, not stylistic:

  * denominator = VALIDATED SHELL -> the 298x is our own material, it is regenerated in-house;
  * denominator = ABAQUS-SOLID    -> the co-author's number is needed (G. Canale).

This script settles the question by measuring the solid/shell ratio with ccx alone.
If the solid really were wrong by ~300x against the validated shell, the ratio
would show up here.

VALIDATION DECK, identified on 2026-07-20. Table 7 of the paper does not state
the sequence used and the deck ("shell_composite.py" in VALIDATION.md) never
existed in this bundle. It was found by direct search on the 661-node mesh
of `constrained_search`: it is the 60-ply quasi-isotropic [0/45/-45/90]x15 (6.0 mm, the
same thickness that VALIDATION.md attributes to the reference laminate), which reproduces
BOTH buckling rows of the table (canary 1 below).

CANARIES (criterion fixed before looking at the results):
  1. the validation deck reproduces the CalculiX column of Table 7 within 0.5%
     (axial 10.84, combined 3.985), otherwise we are not measuring that panel;
  2. the eigenvalue scales linearly with the reference load within 0.1%
     (BF x |axial| invariant), otherwise we are in the FOURTH failure mode of the paper --
     reference load beyond the critical one, eigenvalue simply returned
     wrong -- and every ratio computed here is noise;
  3. every reported row has BF > 1 on BOTH models, for the same reason: the
     reference load is chosen small on purpose. The rows that do not meet it
     are discarded, not averaged.

VERDICT (pre-registered threshold): the denominator is the validated shell ONLY if some
configuration exceeds a ratio of 100x. The 298 is a factor of 300: if the maximum
measured stays of order 1, the "shell" hypothesis is falsified and the Abaqus number
is really needed.

Usage:  CCX_BIN=ccx_2.21 PYTHONPATH=$PWD python3 experiments/exp12_solid_shell_buckling.py
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optimisers.constrained_search as R          # noqa: E402  validated S8R shell
from fe.interlaminar import solid_buckling_factor  # noqa: E402  C3D8I solid

# The validation deck of Table 7 (see docstring).
SEQ_REF = [0, 45, -45, 90] * 15
PAPER_TABLE7 = {'axial': 10.84, 'combined': 3.985}

# Reference load of the sweep: 10x below the validation one, to keep BF > 1
# everywhere and stay out of the pathological regime (canary 3).
AXIAL = -100.0

# axis 1: thickness. axis 2: in-plane resolution. The paper blames "thin OR under-resolved".
PLY_COUNTS = [4, 8, 12, 16, 20, 24, 32, 40, 60]
MESHES = [(2, 1), (4, 2), (5, 3), (10, 5), (20, 10)]

RATIO_GATE = 100.0   # below this, "denominator = validated shell" is falsified
OUT = Path(__file__).resolve().parents[1] / 'data' / 'exp12_solid_shell_buckling.json'


def shell_bf(seq, axial, side=0.0):
    return R.buckling_factor((seq, dict(axial=axial, side=side, torsion=0.0)))


def quasi_iso(n):
    """The first n plies of the reference quasi-isotropic sequence."""
    return ([0, 45, -45, 90] * (n // 4 + 1))[:n]


def main() -> None:
    # --- canary 1: the validation deck really is that of Table 7 ----------------------
    got = {'axial': shell_bf(SEQ_REF, -1000.0),
           'combined': shell_bf(SEQ_REF, -1000.0, side=5000.0)}
    print('=== CANARINO 1 — il deck di validazione riproduce la Tabella 7 ===')
    for k, paper in PAPER_TABLE7.items():
        dev = 100 * abs(got[k] - paper) / paper
        print(f"  {k:9s}: ccx {got[k]:8.4f}   paper {paper:7.3f}   scarto {dev:.3f}%")
        if dev > 0.5:
            sys.exit(f"exp12: il deck NON riproduce la riga '{k}' della Tabella 7 "
                     f"({got[k]:.4f} vs {paper}): non stiamo misurando il pannello (B)")

    # --- canary 2: the eigenvalue scales with the load (fourth failure mode) -----------
    print('\n=== CANARINO 2 — linearita\' dell\'autovalore nel carico di riferimento ===')
    scaled = []
    for ax in (-1000.0, -100.0, -10.0):
        bf = shell_bf(SEQ_REF, ax)
        inv = bf * abs(ax) / 1000.0
        scaled.append(inv)
        print(f"  axial {ax:>8.0f}: BF {bf:10.4f}   BF*|axial|/1000 = {inv:8.4f}")
    spread = 100 * (max(scaled) - min(scaled)) / min(scaled)
    print(f"  dispersione: {spread:.4f}%")
    if spread > 0.1:
        sys.exit(f"exp12: l'autovalore NON scala col carico ({spread:.3f}%): siamo nella "
                 f"quarta failure mode, i rapporti sotto sarebbero rumore")

    # --- measurement: C3D8I solid vs validated shell ----------------------------------
    rows, skipped = [], []
    print(f"\n=== SWEEP SPESSORE (un elemento per ply, mesh 20x10, axial {AXIAL:.0f}) ===")
    print(f"{'ply':>4} {'t[mm]':>6} {'guscio':>10} {'solido':>10} {'solido/guscio':>14}")
    for n in PLY_COUNTS:
        seq = quasi_iso(n)
        sh = shell_bf(seq, AXIAL)
        so = solid_buckling_factor(seq, axial=AXIAL, side=0.0, nx=20, ny=10)
        row = {'axis': 'thickness', 'plies': n, 'thickness_mm': round(n * 0.1, 3),
               'nx': 20, 'ny': 10, 'shell_bf': sh, 'solid_bf': so}
        # canary 3: below BF=1 the reference load exceeds the critical one -> null row
        if so is None or sh is None or sh <= 1.0 or so <= 1.0:
            row['skipped'] = 'BF <= 1 (carico oltre il critico) o ccx senza autovalore'
            skipped.append(row)
            print(f"{n:>4} {n*0.1:>6.1f} {sh:>10.4f} "
                  f"{(so if so else float('nan')):>10.4f} {'SCARTATA (BF<=1)':>14}")
            continue
        row['ratio'] = so / sh
        rows.append(row)
        print(f"{n:>4} {n*0.1:>6.1f} {sh:>10.4f} {so:>10.4f} {row['ratio']:>14.3f}")

    print(f"\n=== SWEEP RISOLUZIONE NEL PIANO (60 ply / 6.0 mm, axial {AXIAL:.0f}) ===")
    sh_ref = shell_bf(SEQ_REF, AXIAL)
    print(f"  guscio di riferimento: BF = {sh_ref:.4f}")
    for nx, ny in MESHES:
        so = solid_buckling_factor(SEQ_REF, axial=AXIAL, side=0.0, nx=nx, ny=ny)
        row = {'axis': 'in_plane_mesh', 'plies': 60, 'thickness_mm': 6.0,
               'nx': nx, 'ny': ny, 'shell_bf': sh_ref, 'solid_bf': so}
        if so is None or so <= 1.0:
            row['skipped'] = 'ccx senza autovalore o BF <= 1'
            skipped.append(row)
            continue
        row['ratio'] = so / sh_ref
        rows.append(row)
        print(f"  solido {nx:>2}x{ny:<2}: BF {so:>10.4f}   solido/guscio = {row['ratio']:>7.3f}")

    # --- verdict ----------------------------------------------------------------------
    worst = max(rows, key=lambda r: max(r['ratio'], 1.0 / r['ratio']))
    worst_ratio = max(worst['ratio'], 1.0 / worst['ratio'])
    print(f"\n=== VERDETTO ===")
    print(f"  configurazioni valide: {len(rows)}  (scartate {len(skipped)})")
    print(f"  scostamento massimo solido-vs-guscio: {worst_ratio:.3f}x "
          f"({worst['plies']} ply, mesh {worst['nx']}x{worst['ny']})")
    if worst_ratio >= RATIO_GATE:
        verdict = 'shell'
        print(f"  >= {RATIO_GATE:.0f}x: il denominatore del 298x PUO' essere il guscio "
              f"validato -> il pannello (B) si rigenera in casa.")
    else:
        verdict = 'abaqus'
        print(f"  << {RATIO_GATE:.0f}x: con ccx da solo il solido C3D8I NON sbaglia di "
              f"ordini di grandezza contro il guscio validato.")
        print(f"  -> l'ipotesi 'denominatore = guscio validato' e' FALSIFICATA: il 298x "
              f"e' un rapporto ccx/Abaqus sul SOLIDO e il numero di Abaqus manca.")
        print(f"  -> di conseguenza l'asse del pannello (B) e' corretto e sono il corpo "
              f"del paper e la didascalia della Fig. 9 a dover essere corretti.")

    OUT.write_text(json.dumps({
        'question': "pannello (B): il 298x e' ccx/Abaqus o ccx/guscio-validato?",
        'validation_deck': {'sequence': SEQ_REF, 'n_plies': len(SEQ_REF),
                            'thickness_mm': round(len(SEQ_REF) * 0.1, 3),
                            'paper_table7': PAPER_TABLE7, 'reproduced': got},
        'axial_ref': AXIAL, 'ratio_gate': RATIO_GATE,
        'ccx': __import__('fe.ccx_bin', fromlist=['resolved']).resolved(),
        'rows': rows, 'skipped': skipped,
        'worst_ratio': worst_ratio, 'verdict': verdict,
    }, indent=1))
    print(f"\nscritto {OUT}")


if __name__ == '__main__':
    main()
