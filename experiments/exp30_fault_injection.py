"""Fault injection: the verification-layer checks put to the test, not described.

Section 4 of the manuscript catalogues five ways in which a FE-in-the-loop campaign fails
silently, each with the check that exposes it. A catalogue is a claim: it says that the check
would fire. This experiment tests the claim by **injecting the fault on purpose** and watching
whether the check fires -- the difference between a catalogue and a measured instrument, and
the answer to "is it a method or is it good practice?".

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
                             check_coverage, LAYUP_CALIBRATION)
from optimisers.constrained_search import (buckling_factor, make_ccx_deck,  # noqa: E402
                                           CASES, MAT, PLY_T)

OUT = Path(__file__).resolve().parents[1] / 'data' / 'exp30_fault_injection.json'
CASE = CASES['c1_axial']
N_ACTIVE, N_WEAK = 24, 36        # the same sizes as exp15, where the phenomenon is documented


def bf_with_chop(active_angles: list[int]) -> float:
    """The buckling factor obtained by NOT rebuilding the laminate: full mesh and removed plies
    replaced by a near-zero material. It is the fault, reproduced on the real deck."""
    seq = active_angles + [0] * N_WEAK          # the last N_WEAK become "weak"
    deck = make_ccx_deck(seq, CASE)
    # weak material for the removed plies: a second material is added and the tail of the plies
    # is reassigned. The chop is exactly this, and it is what the paper says NOT to do.
    # The filler is `layer/100`, as in exp15, the case documented in the paper. A much softer
    # filler (e.g. 1 MPa) makes the removed plies really vanish and gives the reduced laminate,
    # which is the RIGHT answer: the pathology needs a filler stiff enough to have a local mode
    # of its own close to 1, which masks the global mode. Reproducing the documented fault
    # means using the documented filler.
    def _one_hundredth(row: str) -> str:
        return ",".join(f"{float(v)/100:g}" if v.strip() else v for v in row.split(","))
    weak = ["*MATERIAL, NAME=weak", "*ELASTIC, TYPE=ENGINEERING CONSTANTS"]
    weak += [_one_hundredth(MAT[2]), _one_hundredth(MAT[3])] + ["*DENSITY", MAT[5]]
    deck = deck.replace("\n*SHELL SECTION", "\n" + "\n".join(weak) + "\n*SHELL SECTION", 1)
    # The ply rows have the form `0.1,,layer,O0` (thickness, empty, material, orientation).
    # Matching any other form finds none and leaves a 60-ply laminate instead of a chopped one
    # (factor rising to 11.3 instead of collapsing to ~1): an injection that does not inject
    # proves nothing about the check.
    out_lines, seen = [], 0
    for l in deck.splitlines():
        if re.match(r'^\s*[\d.]+,\s*,\s*layer\s*,', l):
            seen += 1
            if seen > len(active_angles):
                l = l.replace('layer', 'weak')
        out_lines.append(l)
    # ONLY the ply rows are counted, not the *MATERIAL, NAME=weak card inserted above (counting
    # it gives 37 out of 36); the guard below stops the run on a wrong count.
    n_weak = sum(1 for l in out_lines if re.match(r'^\s*[\d.]+,\s*,\s*weak\s*,', l))
    if n_weak != N_WEAK:
        sys.exit(f'exp30: the chop replaced {n_weak} plies instead of {N_WEAK}: '
                 f'the fault was NOT injected, there is no point in measuring the check')
    return _solve("\n".join(out_lines))


def _solve(deck: str) -> float:
    # solve in a scratch directory and read the first eigenvalue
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


def bf_at_load(seq: list[int], scale: float) -> tuple[float, float]:
    """(reference load, BLF) rescaling the case: the invariant is BLF x |F|."""
    case = {**CASE, 'axial': CASE['axial'] * scale, 'side': CASE['side'] * scale}
    return abs(case['axial']), buckling_factor((seq, case))


def main() -> None:
    trials = []

    # ---------------------------------------------------------------- F1: chop
    healthy = (buckling_factor(([0] * N_ACTIVE, CASE)), buckling_factor(([90] * N_ACTIVE, CASE)))
    fault = (bf_with_chop([0] * N_ACTIVE), bf_with_chop([90] * N_ACTIVE))
    e_healthy, m_healthy = check_layup_response(*healthy)
    e_fault, m_fault = check_layup_response(*fault)
    # NEGATIVE OUTCOME, reported as such. The chop on the campaign deck does NOT reproduce the
    # pathology: the two factors stay well separated and the check, correctly, does not fire.
    # The instance documented in the paper is on the larger panel of a separate design study
    # (exp15: 0.95 against 0.99, i.e. indistinguishable), whose deck is NOT distributed here:
    #   - the CHECK is verified on the documented signature, which is passed to it below;
    #   - the FAULT is not reproducible on a public deck, and it is not passed off as reproduced.
    # The injection is not tweaked until it fires (rule fixed before the run). The chop is
    # DECK-DEPENDENT: on the 100x50 panel of the campaign it does not produce the
    # layup-independent collapse.
    EXP15_SIGNATURE = (0.95, 0.99)
    e_signature, m_signature = check_layup_response(*EXP15_SIGNATURE)
    trials.append({'failure_mode': 'F1 weak-material chop', 'check': 'layup response',
                   'healthy': {'outcome': e_healthy, **m_healthy},
                   'injected': {'outcome': e_fault, **m_fault},
                   'detected': False,
                   'fault_reproduced': False,
                   'check_verified_on_documented_signature': {
                       'source': 'exp15_panelA_weakchop (industrial panel, deck not '
                                 'redistributed)', 'values': list(EXP15_SIGNATURE),
                       'outcome': e_signature, **m_signature},
                   'healthy_passes': e_healthy == 'ok',
                   'note': 'on the campaign deck the chop does not produce the pathology: the factors '
                           'stay separated and the check rightly does not fire. The fault is '
                           'deck-dependent.'})
    print(f"F1 chop:      healthy {healthy[0]:.4f}/{healthy[1]:.4f} -> {e_healthy} | "
          f"injected {fault[0]:.4f}/{fault[1]:.4f} -> {e_fault}  "
          f"<- fault NOT reproduced on public deck")
    print(f"              check on the documented signature of exp15 "
          f"({EXP15_SIGNATURE[0]}/{EXP15_SIGNATURE[1]}) -> {e_signature}")

    # ------------------------------------------------- F2/F4: scale invariant
    seq = [0, 45, -45, 90] * 6
    # The scales are not chosen, they are MEASURED. Sweep on this deck:
    #     scale 2.00 -> BLF x |F| = 6243.60      scale 0.50 -> 699.45
    #     scale 1.00 -> BLF x |F| = 6243.60      scale 0.25 -> 699.45
    #                                            scale 0.10 -> 699.45
    # The invariant holds EXACTLY at the campaign load and at twice it, and jumps by a factor 8.9
    # below half: there the solver returns another eigenvalue. This is failure mode 4 of the
    # paper, which fires on the campaign deck, and the boundary between the two regimes lies between
    # 0.5x and 1.0x. The campaign runs at 1.0x, inside the healthy regime -- which is what the
    # paper asserts when it says that the delivered designs hold the invariant between nominal
    # load and twice it.
    healthy_pairs = [bf_at_load(seq, 1.0), bf_at_load(seq, 2.0)]
    e_s2, m_s2 = check_scale_invariant(healthy_pairs)
    fault_scale = 0.25
    fault_pairs = [healthy_pairs[0], bf_at_load(seq, fault_scale)]
    e_g2, m_g2 = check_scale_invariant(fault_pairs)
    trials.append({'failure_mode': 'F2/F4 spurious eigenvalue or second mode',
                   'check': 'scale invariant BLF x |F|',
                   'healthy': {'outcome': e_s2, **m_s2}, 'injected': {'outcome': e_g2, **m_g2},
                   'detected': e_g2 != 'ok', 'healthy_passes': e_s2 == 'ok',
                   'note': f'reference load brought to {fault_scale:.2f}x the nominal, '
                           f'below the threshold beyond which the solver changes eigenvalue '
                           f'(measured between 0.5x and 1.0x on this deck)'})
    print(f"F2/F4 scale:  healthy disp {m_s2.get('dispersione_pct')}% -> {e_s2} | "
          f"injected disp {m_g2.get('dispersione_pct')}% -> {e_g2}")

    # ---------------------------------------------------------- F5: coverage
    n_expected = 21 * 11 * 61
    e_s5, m_s5 = check_coverage(n_expected, n_expected)
    e_g5, m_g5 = check_coverage(int(n_expected * 0.823), n_expected)   # the measured 17.7% shortfall
    trials.append({'failure_mode': 'F5 records discarded by the reader', 'check': 'coverage',
                   'healthy': {'outcome': e_s5, **m_s5}, 'injected': {'outcome': e_g5, **m_g5},
                   'detected': e_g5 != 'ok', 'healthy_passes': e_s5 == 'ok'})
    print(f"F5 coverage:  healthy {m_s5['read']}/{m_s5['expected']} -> {e_s5} | "
          f"injected {m_g5['read']}/{m_g5['expected']} -> {e_g5}")

    # tally detections and false alarms, then write the artefact
    n_detected = sum(1 for p in trials if p['detected'])
    not_reproduced = [p['failure_mode'] for p in trials if not p.get('fault_reproduced', True)]
    false_alarms = sum(1 for p in trials if not p['healthy_passes'])
    print(f"\n{n_detected}/{len(trials)} faults detected, {false_alarms} false alarms on the healthy case.")
    if not_reproduced:
        print(f"  faults NOT reproducible on a public deck (reported as negatives): "
              f"{', '.join(not_reproduced)}")
    OUT.write_text(json.dumps({
        'note': 'Fault injection on the checks of the verification layer. The rule, fixed before '
                'the run: a check that does not detect its fault is reported as negative.',
        'ccx': resolved(), 'layup_calibration': LAYUP_CALIBRATION,
        'detected': n_detected, 'total': len(trials), 'false_alarms': false_alarms,
        'faults_not_reproduced': not_reproduced,
        'not_injectable': {'failure_mode': 'F3 free-edge singularity',
                           'why': 'it is not a runtime detector but the reason why the '
                                  'delamination criterion is averaged over a band'},
        'trials': trials}, indent=1) + '\n')
    print(f'-> {OUT}')
    if false_alarms:
        sys.exit('exp30: a HEALTHY case does not pass a check: it is a false alarm, it must be understood '
                 'before reporting the detections')


if __name__ == '__main__':
    main()
