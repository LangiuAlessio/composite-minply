# Validation: bundle results against the paper

Each toolchain result is compared with the number in the paper (CalculiX 2.21). The bundle is also re-run on
a 32-core compute node with CalculiX 2.23 (conda environment); where the two versions differ, the row says so.

| Exp | What is compared | Paper (ccx 2.21) | Bundle | Verdict |
|-----|------------------|------------------|--------|---------|
| exp1 | ccx against Abaqus 2026 Learning Edition on the 661-node S8R deck the bundle generates (`make_ccx_deck`), reference thickness | axial 10.84 / 10.819, combined 3.992 / 3.921, first frequency 532.91 / 531.69 Hz | axial 10.8395 vs 10.819 (0.19%); combined 3.9924 vs 3.9208 (1.83%); first frequency 532.91 vs 531.69 Hz (0.23%) | PASS. The Abaqus result files are versioned (`data/exp1_abaqus_axial661.dat`, `data/exp1_abaqus_combined661.dat`, `data/exp29_abaqus_freq661.dat`), so both solvers are seen to read the same input. The deck stays below the 1000-node cap of the Abaqus Learning Edition. |
| exp29 | first five modes of the same 661-node, 60-ply S8R panel, ccx against Abaqus | mode 1 532.91 / 531.69 Hz | 0.23 / 1.39 / 1.10 / 0.03 / 1.93%; worst 1.93% | PASS (`data/exp29_modal_cross_solver.json`). The Abaqus side is read back from the versioned `.dat`. |
| exp2 | 60-ply cross-ply `[0/90]_15s` against the Abaqus reference of the reference case (15.22 / 3.70 / 2.47 / 627 Hz) | C1 15.27, C2 3.71, C3 2.30, f1 628 Hz | identical on ccx 2.21 and 2.23: 15.2735 / 3.7068 / 2.3007 / 627.97 Hz | PASS. C1, C2 and f1 agree within about 0.3%; C3 differs by 6.9% (the torsion-dominated case, the hardest). `fe/reference_cases.py::validation_anchor` uses the same symmetric stack. The antisymmetric `[0,90]*30` gives C1 14.63 and f1 614.7 Hz, so the stacking convention matters at this level. The cross-ply is a validation anchor, not a design result. |
| exp3 | minimum-ply designs, both orientation sets, all constraints including f1 > 600 Hz | C1 48, C2 50, C3 54 plies | C1 48 plies (set1 BF 4.9136, f1 618.57 Hz; set2 BF 4.8955, f1 617.43 Hz, from `exp3b_c1_freq_constrained.py`); C2 50, C3 54 identical (f1 617 / 671 Hz) | PASS. At 46 plies the best C1 designs reach 590.8 Hz (set1) and 590.2 Hz (set2), below the frequency requirement, so C1 is governed by frequency. |
| exp3 | six explicit stacking sequences, both alphabets | `tab:explicitseq` | produced, all feasible, Q about 1.5e-3 | PASS |
| exp4 | 30-seed GA / ACO / PSO comparison, N = 40, both orientation sets (`data/exp4_optimiser_comparison.json`) | no universal winner | set2: Kruskal-Wallis p = 0.83 (C1), 7.6e-6 (C2), 2.1e-3 (C3); Holm-corrected Mann-Whitney: GA below PSO on C2 (2.0e-5) and C3 (2.4e-3), GA below ACO on C2 (3.5e-4). set1: no significant difference (KW p >= 0.13) | PASS. Differences are significant on shear and combined loading with the extended set, where GA is weakest; no optimiser wins every case. Being a stochastic campaign, a re-run reproduces the ranking and the significance pattern, not the digits. |
| exp4 | orientation-set contrast (set1 -> set2), same record | as the record | best: C1 4.6468 -> 4.7222, C2 2.2627 -> 2.5391, C3 2.1309 -> 2.2016; seed mean C1 3.3316 -> 4.0984 (+23.0%; GA +17.1%, ACO +18.8%, PSO +34.9%), C2 +10.2%, C3 +6.9% | PASS, matching the paper to the printed digit. The mechanism (connectivity of the search space under the 45-degree rule) is discussed in the paper. `data/exp4_optimiser_comparison_set2.json` and `data/exp5_alphabet_set1.json` are legacy one-set records, not the reference. |
| exp6 | Haftka-Walsh benchmark | 12/12 maximum-buckling optima within 0.01%, 8/8 minimum-thickness | worst 0.01%, 8/8 match | PASS (exact) |
| exp7 | FE certification, exhaustive enumeration at N = 8 | GA within 0.51% of the global optimum | gap 0.51-0.59% over three seeds | PASS (exact) |
| exp8 | robustness of the buckling evaluator | non-monotonic BF follows D(z); the lowest mode governs | reproduced | PASS (exact) |
| exp9 | measured buckling loads, NASA TP-3007 (Nemeth 1990): six graphite-epoxy laminates and one aluminium plate in compression | `tab:experimental` | mean 4.3%, worst 7.1% on seven measured critical loads; the source's own analysis of the same specimens gives mean 5.4%, worst 13.6% | PASS. Identical to the printed digit on two hosts (ccx 2.21). Run on a compute node with `CCX_REMOTE=<host> ./run_remote.sh experiments.exp9_experimental_validation`. |
| exp9, exp14 | closed-form canaries | as printed | simply supported orthotropic plate against CLPT -1.18%; simply supported isotropic plate against exact k = 4.0 -1.40%; clamped-loaded isotropic plate against Rayleigh-Ritz (k = 6.743) -0.70% | PASS. Both isotropic residuals are mostly transverse-shear softening of the S8R shell: with G13 = G23 scaled by 1000 (Kirchhoff limit) the k = 4 residual falls from 1.40% to 0.89%. |

## Notes on the experimental comparison

- The source's analytical value for the aluminium plate (1773 lb) is 9.2% below the exact one because it uses the
  nominal sheet thickness (0.0625 in) rather than the measured 0.0647 in that the source itself reports in its
  Table 8.
- Thickness dominates the experimental uncertainty (load scales with t^3). For B1 the source computes with
  H = 0.110 in but reports 0.107 in measured: 3 thousandths of an inch is 9% of load (the bundle's deviation is
  -0.9% with H and -8.7% with the measured thickness).

## Consistency checks

- The load cases of `tab:buckling` (-2400 / 4900 / -1500) are those of `optimisers/constrained_search.CASES`.
- The figure canary in `figures/fig_validation_parity.py` checks the printed percentages as well as the loads.
