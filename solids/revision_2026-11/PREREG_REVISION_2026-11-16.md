# PREREG — revision campaign of the Solids paper (16/11/2026)

*English translation of the pre-registration; the Italian text is in version 1.2.0 of this archive. No number, hypothesis, threshold, arm or test is changed.*

Written BEFORE launching. Driver: `run_revision.py`.

## W1 — B, D, E redone with the verification INSIDE the loop (R1.2, R1.3, R1.4, R3.6)

**Only change with respect to run_b/run_d/run_e:** the objective. Each evaluation solves the buckling at the nominal load and at
double the load and applies `check_scale_invariant` (BLF·|F| constant within 1 %); a laminate that fails scores −1.0 (like a failed
solve) and consumes its evaluation. Identical: arms (8), seeds (0..19), budget (688), set-up files (b/d/e_setup.json,
read and not rewritten), generators, mu, beta. In addition, for each run the 10 best distinct admissible laminates
(verified) and the rejected evaluations are recorded.

Runs: B 960 (Σ4/Σ8 × 3 cases × 8 arms × 20 seeds, 48/50/54 plies), D 480 (Σ4, 100), E 480 (Σ8, 100, C++ table).

**Checks before the numbers (gates):**
- C-POS (done 16/11 locally, ccx 2.21): the laminate of the 9.974 of B (Σ8 shear) is rejected by the verified objective
  (9.974 → 2.216 at double load, instead of 4.987); the delivered design of the same block passes (4.2146). ✅
- C-RIPRO: a run without any rejected evaluation must give the SAME `best` as the original campaign (within 1e-6,
  tolerance between ccx 2.21 and 2.23 already measured on 03/10). It is checked on ALL runs with `rejected == 0`; a single
  discrepancy stops the analysis until it is explained.
- C-CONTEGGIO: 960 + 480 + 480 rows, no duplicate (alpha, case, arm, seed), none missing.

**Hypotheses and measures (the same as in PREREG B/D/E, redone on the verified data):** HB1-HB3/HD/HE with the same tests
(one-sided Mann-Whitney, p = max(asymptotic, permutation 20 000), Holm over the blocks). In addition, declared now:
- effect size: Cliff's delta with 95 % bootstrap CI (10 000 resamples, percentiles) for each guided/original comparison;
- **note for R3.6:** the seeds are shared only as an INDEX (`random.Random(104729*seed+7)` for all arms, streams that
  diverge immediately); the samples are treated as independent, as in the paper. The Wilcoxon test paired on the seed
  is also reported as a sensitivity analysis, not as the primary test;
- for each run: number of rejected evaluations; comparison of verified `best` against original `best`.

**A posteriori gate (B only; D/E have no static/frequency gate, as in the original PREREGs):** the 10 best laminates
of each run go through `full_screen` (shell stresses and displacement, f1 > 600 Hz, Q < 1) plus the scale invariant. Measures:
share of runs whose best is fully feasible; share of runs with at least one fully feasible laminate among the 10;
best fully feasible factor per run (R1.3, R1.4). Variability bands (IQR and 10-90 %) on the traces (R1.3).

### Amendment A1 (16/11, ~12:50, after 16 runs of B; no hypothesis looked at)
The first 16 runs with the rule "rejected = −1" gave 31 disagreements, all with factor ≈ 1 at nominal and ≈ 4.4 at
double load. Diagnosis run locally (ccx 2.21), product BLF·F at scales 0.25/0.5/1/2/4: laminate of evaluation 4 of ACO-U s5
(S4 axial) 0.97822 exact at 0.25-1, 8.67606 exact at 2-4 → the CHECK solve skips the lowest mode; laminate
of the 9.97 (S8 shear) 10.09/10.04/9.97 (drift, it is not an eigenvalue) and 4.43267 exact at 2-4 → the NOMINAL solve
skips it; delivered designs constant to the 5th digit. In both failures the solver skips the lowest mode and returns a
higher one, never a lower one. **New rule:** in case of disagreement the LOWER product (normalised to the
nominal) holds; −1 only if the nominal fails. Recorded: `rejected` (disagreements) and `corrected` (disagreements in which the
nominal was the higher one, i.e. the original campaign would have used a spurious value). **C-RIPRO becomes:** every run
with `corrected == 0` reproduces the original best (stronger rule: false alarms no longer change the trajectory).
Outputs of the −1 rule kept on the nodes as `regola-meno1_*` (16 runs of B, D partial), not used in the analyses.

## W2 — sensitivity of the delamination index Q (R1.5)
The six delivered designs: Q with a y mesh of 10, 25, 50 elements (Δy 5, 2, 1 mm) and a band of 1, 2, 3 rows where it lies
within 2-5 mm, plus the band equal to exactly d0 = 2 mm (Δy = 2 mm, one row). Outcome: whether Q < 1 holds for all.

### Amendment A2 (16/11, ~16:00; W2, no result of 40x25/20x50/40x50 seen)
First run of W2 lost: the 40x50 solid with SPOOLES needs ~12 GB and >900 s (cgroup OOM with 2 processes), and
SPOOLES segfaults (signal 11, ~3 GB, after ~60 s) already at 40x25 and 20x50, with ccx 2.23 on the nodes and 2.21 locally.
**W2 is done with `*STATIC,SOLVER=ITERATIVE CHOLESKY` on all five meshes** (consistent series). Equivalence check
at 20x10 and 20x25 (S4|c1_axial, S8|c3_combo, three D0): Q within 0.07 %, displacement within 0.005 % of
SPOOLES. One solve per (laminate, mesh), Q for each D0 from the same field (the band is post-processing). SPOOLES rows
20x10/20x25 kept as `spooles_w2_*`; laminates: the six delivered designs plus LP46 and LP52.

## W3 — frequency margin of the 46-ply laminate (R1.6)
The 46 (axial, Σ8, f1 = 603.7 Hz) and the six delivered designs: f1 on 5 meshes (10×5 … 80×40) and with E1, E2, G12, density and
ply thickness at ±5 % (one at a time). Outcome: does the mesh converge within 0.5 %? How much perturbation brings the 46 below 600?

## Host
cluster nodes (node02-node08, nodeR2-nodeR4); an external HPC system only if the nodes are not enough. Estimate (to be measured over the
first hour): ~1 070 core-h for W1 (2 solves per evaluation: ~1 s at 48 plies, ~1.7 s at 100), W2-W3 < 20 core-h.
