"""exp1_abaqus_validation.py -- CalculiX-vs-Abaqus validation of the FE evaluator.

The open-source CalculiX evaluator against Abaqus 2026 LE on the same 661-node S8R deck that
this bundle generates (60-ply quasi-isotropic panel, reference thickness):

    axial buckling           ccx 10.8395 vs  Abaqus 10.819   (0.19%)
    combined buckling        ccx  3.9924 vs  Abaqus  3.9208   (1.83%)
    first natural frequency  ccx 532.91  vs  Abaqus 531.69 Hz (0.23%)

Both solvers read the same input, which is what makes the comparison checkable. The deck
generator matters at this level: a different generator, with the same solver and version,
moves the combined case by 0.15%. The Abaqus results files are versioned in data/
(`exp1_abaqus_axial661.dat`, `exp1_abaqus_combined661.dat`, and `exp29_abaqus_freq661.dat` for
the modal row), so the commercial side can be re-read without a licence. The modal row is
measured by exp29_modal_cross_solver.py (first five modes within 1.9%). The reproducible
CalculiX side of the cross-solver check -- the 60-ply cross-ply baseline against the authors'
Abaqus reference -- is exp2_crossply_baseline.py. This file prints the validation table.

Run:  python experiments/exp1_abaqus_validation.py
"""

ABAQUS = {
    "axial buckling":        (10.8395, 10.819),
    "combined buckling":     (3.9924, 3.9208),
    "first frequency [Hz]":  (532.91, 531.69),
}


def main():
    print("CalculiX 2.21 vs Abaqus 2026 LE, same 661-node deck, reference thickness:")
    # print each quantity with its relative difference
    for quantity, (ccx, abq) in ABAQUS.items():
        print(f"  {quantity:24s}: ccx {ccx:>8}  vs  Abaqus {abq:>8}   ({100 * abs(ccx - abq) / abq:.2f}%)")
    print("\nBoth sides re-run on the deck this bundle generates; the Abaqus result files are in data/.")


if __name__ == "__main__":
    main()
