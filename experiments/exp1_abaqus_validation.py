"""exp1_abaqus_validation.py -- CalculiX-vs-Abaqus validation of the FE evaluator.

The open-source CalculiX evaluator was validated against Abaqus 2020 on identical decks at a
reference thickness:

    axial buckling           ccx 10.8395 vs  Abaqus 10.819   (0.19%)
    combined buckling        ccx  3.9924 vs  Abaqus  3.9208   (1.83%)
    first natural frequency  ccx 532.91  vs  Abaqus 531.69 Hz (0.23%)

CORRECTED 2026-07-25. This file used to print 3.985 for the combined case and "<= 1.8%" for the
spread, both of which the manuscript had already left behind: finding A2 of the 2026-07-20 audit
re-ran the combined case and got 3.9924, so Table 7 carries 3.992 and the spread is 2.0%, not
1.8%. The inherited 3.985 predates this bundle (git log -S"3.985") and was never recomputed. A
referee opening the bundle would have found the script contradicting the table it documents.

MODAL ROW REPLACED, 2026-08-26. It used to say ccx 41.96 vs Abaqus 41.91 Hz, and those numbers did
NOT come from a deck of this bundle: they were measured on a 928-node crop of the co-author's
original Abaqus model, which is not included here. It was therefore a row that no reader could
recompute, in a validation table -- finding A3 of the 2026-07-20 audit. The row is now the modal
comparison on the 661-node S8R panel that the bundle generates by itself:
ccx 532.91 vs Abaqus 2026 531.69 Hz, with the first five modes within 1.9%. It is measured by
exp29_modal_cross_solver.py, which carries the complete Abaqus results file with it, so that the
commercial side can be re-read without a licence. The number is no longer 41.96 and must not be:
that was a different, larger panel.

UPDATED 2026-08-26 also on the TWO BUCKLING ROWS. They were transcribed from the co-author's
reference (Abaqus 2020), and the combined case was 3.915. Both were re-run on Abaqus 2026
, on the SAME 661-node deck that this bundle generates: axial 10.819, identical to the
figure in the paper; combined **3.9208**, not 3.9152.
⚠️ CORRECTED on 26/08 itself: the 3.9152 was NOT the co-author's Abaqus 2020 reference, as this
note said in a first draft. It was already a re-run on Abaqus 2026, done on 04/07 with a
different deck generator (`shell_composite`, abq variant, no longer in the bundle), which
reproduced the inherited 3.915 to the printed digit. The 0.15% difference is therefore between TWO DECK
GENERATORS with the same solver and the same version, not between two versions -- which is why the deck
the bundle generates must be used, and why our pair is now reported: the paper states that the two solvers see the
same input, and only this way can the statement be checked. The two
Abaqus results files are versioned alongside (`data/exp1_abaqus_axial661.dat`,
`data/exp1_abaqus_combined661.dat`), as already done for the modal row: the commercial side can be
re-read without a licence. With our pair the spread on the combined case is 1.83%, not 1.98%. The reproducible CalculiX side of the cross-solver check -- the 60-ply cross-ply
baseline against the reference case's Abaqus reference -- is in exp2_crossply_baseline.py. This file simply
documents the validation table.

Run:  python experiments/exp1_abaqus_validation.py
"""

ABAQUS = {
    "axial buckling":        (10.8395, 10.819),
    "combined buckling":     (3.9924, 3.9208),
    "first frequency [Hz]":  (532.91, 531.69),
}


def main():
    print("CalculiX 2.21 vs Abaqus 2026 LE, same 661-node deck, reference thickness:")
    for quantity, (ccx, abq) in ABAQUS.items():
        print(f"  {quantity:24s}: ccx {ccx:>8}  vs  Abaqus {abq:>8}   ({100 * abs(ccx - abq) / abq:.2f}%)")
    print("\nBoth sides re-run on the deck this bundle generates; the Abaqus result files are in data/.")


if __name__ == "__main__":
    main()
