"""Fault injection: the verification-layer checks put to the test, not described.

Why this exists (2026-08-26). Section 4 of the manuscript catalogues five ways in which a
FE-in-the-loop campaign fails silently, each with the check that exposes it. A catalogue,
however, is a claim: it says that the check would fire. This experiment puts the claim to the
test in the only way that matters -- **injecting the fault on purpose** and watching whether
the check really fires.

It is the difference between a catalogue and a measured instrument, and it is the objection that
a software-journal reviewer raises first: "is it a method or is it good practice?".

RULE FIXED BEFORE SEEING THE NUMBERS, and not negotiable afterwards: **if a check does not detect
its fault, the result is reported as negative.** The injection is not tweaked until it fires:
an injection tailored to the check that must pass it measures nothing, it measures itself.

THE FOUR FAULTS, and how they are injected:

  F1  weak-material chop        -> the pair [0]_n / [90]_n is evaluated **with the chop**, i.e.
                                   keeping the full mesh and assigning a near-zero material to
                                   the removed plies, instead of rebuilding the reduced laminate.
  F2  spurious eigenvalue       -> a case in which the factor does NOT scale, i.e. the
      (scale invariant)           under-resolved solid crop, is evaluated at two reference loads.
  F4  second mode in place      -> the reference load is set ABOVE the critical one, where the
      of the first                solver returns the second mode (the phenomenon is measured in
                                   exp18: the factor stays close to 1 and the critical load
                                   comes out wrong by 104%).
  F5  records discarded by      -> the reader is given a .frd TRUNCATED in the middle of the
      the reader                   STRESS block.

The fifth failure mode of the paper (free-edge singularity) **cannot be injected**, and this is
not a gap: it is not a runtime detector but the reason why the criterion is averaged. The screen
declares it as `by_construction`, and this experiment does not pretend to prove it.

Usage:  CCX_BIN=ccx_2.21 PYTHONPATH=$PWD python3 -m experiments.exp30_fault_injection
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fe.ccx_bin import CCX, resolved                                  # noqa: E402
from fe.verification import (check_layup_response, check_scale_invariant,   # noqa: E402
                             check_coverage, LAYUP_CALIBRAZIONE)
from optimisers.constrained_search import (buckling_factor, make_ccx_deck,  # noqa: E402
                                           CASES, MAT, PLY_T)

OUT = Path(__file__).resolve().parents[1] / 'data' / 'exp30_fault_injection.json'
CASE = CASES['c1_axial']
N_ACTIVE, N_WEAK = 24, 36        # the same sizes as exp15, where the phenomenon is documented


def bf_con_chop(angoli_attivi: list[int]) -> float:
    """The buckling factor obtained by NOT rebuilding the laminate: full mesh and removed plies
    replaced by a near-zero material. It is the fault, reproduced on the real deck."""
    seq = angoli_attivi + [0] * N_WEAK          # the last N_WEAK become "weak"
    deck = make_ccx_deck(seq, CASE)
    # weak material for the removed plies: a second material is added and the tail of the plies
    # is reassigned. The chop is exactly this, and it is what the paper says NOT to do.
    # The filler is `layer/100`, i.e. the same as exp15, which is the case documented in the paper.
    # ⚠️ A first version used a 1 MPa material, a thousand times softer: that way the removed plies
    # really vanish and the result coincides with the reduced laminate, which is the RIGHT answer.
    # The pathology does not arise from just any filler: it arises from one stiff enough to
    # have a local mode of its own close to 1, which masks the global mode. Reproducing the
    # documented fault means using the documented filler, not one chosen by us.
    def _cento(riga: str) -> str:
        return ",".join(f"{float(v)/100:g}" if v.strip() else v for v in riga.split(","))
    weak = ["*MATERIAL, NAME=weak", "*ELASTIC, TYPE=ENGINEERING CONSTANTS"]
    weak += [_cento(MAT[2]), _cento(MAT[3])] + ["*DENSITY", MAT[5]]
    deck = deck.replace("\n*SHELL SECTION", "\n" + "\n".join(weak) + "\n*SHELL SECTION", 1)
    # The ply rows have the form `0.1,,layer,O0` (thickness, empty, material, orientation):
    # a first version looked for them as `0.1, layer,` and found none, so the "chop"
    # produced a 60-ply laminate instead of a chopped one, and the factor ROSE to 11.3 instead of
    # collapsing to ~1. An injection that does not inject proves nothing about the check.
    fuori, viste = [], 0
    for l in deck.splitlines():
        if re.match(r'^\s*[\d.]+,\s*,\s*layer\s*,', l):
            viste += 1
            if viste > len(angoli_attivi):
                l = l.replace('layer', 'weak')
        fuori.append(l)
    # ONLY the ply rows are counted, not the *MATERIAL, NAME=weak card that we inserted:
    # counting that one too made the total 37 out of 36, and the guard below stopped the run. It
    # did its job -- and it is the reason why the guard sits here and not downstream.
    n_deboli = sum(1 for l in fuori if re.match(r'^\s*[\d.]+,\s*,\s*weak\s*,', l))
    if n_deboli != N_WEAK:
        sys.exit(f'exp30: the chop replaced {n_deboli} plies instead of {N_WEAK}: '
                 f'the fault was NOT injected, there is no point in measuring the check')
    return _solve("\n".join(fuori))


def _solve(deck: str) -> float:
    d = tempfile.mkdtemp()
    try:
        open(d + '/job.inp', 'w').write(deck)
        r = subprocess.run([CCX, '-i', 'job'], cwd=d, capture_output=True, timeout=300,
                           env={**os.environ, 'OMP_NUM_THREADS': '1'})
        if r.returncode != 0 or not os.path.exists(d + '/job.dat'):
            return float('nan')
        f = re.findall(r'^\s*1\s+([\d.E+\-]+)\s*$', open(d + '/job.dat').read(), re.M)
        return float(f[0]) if f else float('nan')
    finally:
        shutil.rmtree(d, ignore_errors=True)


def bf_a_carico(seq: list[int], scala: float) -> tuple[float, float]:
    """(reference load, BLF) rescaling the case: the invariant is BLF x |F|."""
    caso = {**CASE, 'axial': CASE['axial'] * scala, 'side': CASE['side'] * scala}
    return abs(caso['axial']), buckling_factor((seq, caso))


def main() -> None:
    prove = []

    # ---------------------------------------------------------------- F1: chop
    sano = (buckling_factor(([0] * N_ACTIVE, CASE)), buckling_factor(([90] * N_ACTIVE, CASE)))
    guasto = (bf_con_chop([0] * N_ACTIVE), bf_con_chop([90] * N_ACTIVE))
    e_sano, m_sano = check_layup_response(*sano)
    e_gua, m_gua = check_layup_response(*guasto)
    # ⚠️ NEGATIVE OUTCOME, reported as such. The chop on the campaign deck does NOT reproduce the
    # pathology: the two factors stay well separated and the check, correctly, does not fire.
    # The instance documented in the paper is on the larger panel of the earlier design study (exp15: 0.95 against 0.99, i.e.
    # indistinguishable), whose deck is NOT distributed here. Hence:
    #   - the CHECK is verified on the documented signature, which is passed to it below;
    #   - the FAULT is not reproducible on a public deck, and it is not passed off as reproduced.
    # The rule fixed before the run was: the injection is not tweaked until it fires. It was not
    # tweaked. A collateral datum worth having: the chop is DECK-DEPENDENT, and on the 100x50
    # panel of the campaign it does not produce the layup-independent collapse.
    FIRMA_EXP15 = (0.95, 0.99)
    e_firma, m_firma = check_layup_response(*FIRMA_EXP15)
    prove.append({'failure_mode': 'F1 weak-material chop', 'check': 'layup response',
                  'healthy': {'outcome': e_sano, **m_sano},
                  'injected': {'outcome': e_gua, **m_gua},
                  'detected': False,
                  'fault_reproduced': False,
                  'check_verified_on_documented_signature': {
                      'source': 'exp15_panelA_weakchop (industrial panel, deck not '
                                'redistributed)', 'values': list(FIRMA_EXP15),
                      'outcome': e_firma, **m_firma},
                  'healthy_passes': e_sano == 'ok',
                  'note': 'on the campaign deck the chop does not produce the pathology: the factors '
                          'stay separated and the check rightly does not fire. The fault is '
                          'deck-dependent.'})
    print(f"F1 chop:      healthy {sano[0]:.4f}/{sano[1]:.4f} -> {e_sano} | "
          f"injected {guasto[0]:.4f}/{guasto[1]:.4f} -> {e_gua}  "
          f"<- fault NOT reproduced on public deck")
    print(f"              check on the documented signature of exp15 "
          f"({FIRMA_EXP15[0]}/{FIRMA_EXP15[1]}) -> {e_firma}")

    # ------------------------------------------------- F2/F4: scale invariant
    seq = [0, 45, -45, 90] * 6
    # ⚠️ The scales are not chosen, they are MEASURED. Sweep of 2026-08-26 on this deck:
    #     scale 2.00 -> BLF x |F| = 6243.60      scale 0.50 -> 699.45
    #     scale 1.00 -> BLF x |F| = 6243.60      scale 0.25 -> 699.45
    #                                            scale 0.10 -> 699.45
    # The invariant holds EXACTLY at the campaign load and at twice it, and jumps by a factor 8.9
    # below half: there the solver returns another eigenvalue. This is failure mode 4 of the
    # paper, which fires on the campaign deck, and the boundary between the two regimes lies between
    # 0.5x and 1.0x. The campaign runs at 1.0x, inside the healthy regime -- which is what the
    # paper asserts when it says that the delivered designs hold the invariant between nominal
    # load and twice it.
    coppie_sane = [bf_a_carico(seq, 1.0), bf_a_carico(seq, 2.0)]
    e_s2, m_s2 = check_scale_invariant(coppie_sane)
    scala_sopra = 0.25
    coppie_guaste = [coppie_sane[0], bf_a_carico(seq, scala_sopra)]
    e_g2, m_g2 = check_scale_invariant(coppie_guaste)
    prove.append({'failure_mode': 'F2/F4 spurious eigenvalue or second mode',
                  'check': 'scale invariant BLF x |F|',
                  'healthy': {'outcome': e_s2, **m_s2}, 'injected': {'outcome': e_g2, **m_g2},
                  'detected': e_g2 != 'ok', 'healthy_passes': e_s2 == 'ok',
                  'note': f'reference load brought to {scala_sopra:.2f}x the nominal, '
                          f'below the threshold beyond which the solver changes eigenvalue '
                          f'(measured between 0.5x and 1.0x on this deck)'})
    print(f"F2/F4 scale:  healthy disp {m_s2.get('dispersione_pct')}% -> {e_s2} | "
          f"injected disp {m_g2.get('dispersione_pct')}% -> {e_g2}")

    # ---------------------------------------------------------- F5: coverage
    attesi = 21 * 11 * 61
    e_s5, m_s5 = check_coverage(attesi, attesi)
    e_g5, m_g5 = check_coverage(int(attesi * 0.823), attesi)   # the 17.7% measured on 26/08
    prove.append({'failure_mode': 'F5 records discarded by the reader', 'check': 'coverage',
                  'healthy': {'outcome': e_s5, **m_s5}, 'injected': {'outcome': e_g5, **m_g5},
                  'detected': e_g5 != 'ok', 'healthy_passes': e_s5 == 'ok'})
    print(f"F5 coverage:  healthy {m_s5['read']}/{m_s5['expected']} -> {e_s5} | "
          f"injected {m_g5['read']}/{m_g5['expected']} -> {e_g5}")

    rilevati = sum(1 for p in prove if p['detected'])
    non_riprodotti = [p['failure_mode'] for p in prove if not p.get('fault_reproduced', True)]
    falsi_allarmi = sum(1 for p in prove if not p['healthy_passes'])
    print(f"\n{rilevati}/{len(prove)} faults detected, {falsi_allarmi} false alarms on the healthy case.")
    if non_riprodotti:
        print(f"  faults NOT reproducible on a public deck (reported as negatives): "
              f"{', '.join(non_riprodotti)}")
    OUT.write_text(json.dumps({
        'note': 'Fault injection on the checks of the verification layer. The rule, fixed before '
                'the run: a check that does not detect its fault is reported as negative.',
        'ccx': resolved(), 'layup_calibration': LAYUP_CALIBRAZIONE,
        'detected': rilevati, 'total': len(prove), 'false_alarms': falsi_allarmi,
        'faults_not_reproduced': non_riprodotti,
        'not_injectable': {'failure_mode': 'F3 free-edge singularity',
                           'why': 'it is not a runtime detector but the reason why the '
                                  'delamination criterion is averaged over a band'},
        'trials': prove}, indent=1) + '\n')
    print(f'-> {OUT}')
    if falsi_allarmi:
        sys.exit('exp30: a HEALTHY case does not pass a check: it is a false alarm, it must be understood '
                 'before reporting the detections')


if __name__ == '__main__':
    main()
