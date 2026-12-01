# composite-minply: stacking-sequence design with guaranteed manufacturability

This bundle is the artefact of the paper

> A. Langiu, F. Rubino, G. Canale, *Stacking-sequence design of aero-engine laminates with guaranteed
> manufacturability*, accepted in *Solids* (MDPI), 2026.

It holds:

- the **validated CalculiX toolchain** (`fe/`, `optimisers/`, `experiments/`, `figures/`, `data/`): the
  finite-element evaluator, its validation against Abaqus and against measured buckling loads, the
  verification layer and the min-ply sweep, as released in v1.0.x;
- new in v1.1.0, **`solids/`**: the scripts and the records of the guided-heuristic campaigns of the paper
  (closed-form benchmark, pilot FE campaign, campaigns B to E, the lamination-parameter bound, the thick
  laminates), with their pre-registrations and the analysis scripts that write every table of the paper
  and of its Supplementary Materials from the records;
- new in v1.2.0, **`solids/revision_2026-11/`** and the scripts next to it: the runs repeated for the first round
  of review, with the verification layer inside the objective (campaigns B, D and E), the sensitivity of the
  delamination index to mesh and averaging band, and the frequency margin under mesh, material and ply-thickness
  changes (see *New in v1.2.0* below).
- new in v1.2.1: everything in English (comments, messages, notes and keys of the records, pre-registrations),
  neutral provenance notes, and the buckling view of the paper redrawn at the proof stage (see *New in v1.2.1* below).

The toolchain and its validation were first prepared for a separate manuscript, which was not published:
that material has been merged into the Solids paper, which is the reference for everything in this bundle.

**The industrial question the toolchain answers:** given *your* stacking rules and *your* load cases,
what is the minimum number of plies that meets the buckling (and frequency, stress, displacement,
delamination) requirements --- computed with an open-source solver, on your machine, with no
commercial licence anywhere in the loop?

The entry point is the **min-ply sweep** (`experiments/exp16_minply_sweep.py`, which also generates
`data/tab_minply_generated.tex`): it walks the ply count downwards, runs the constrained search at
each thickness, gates the best design against the full requirement set, and stops at the thinnest
laminate that passes. The three bundled load cases and the two bundled orientation sets are
examples, not limits.

Everything runs on the open-source solver **CalculiX (`ccx`)**: a candidate stacking sequence is turned
into a CalculiX deck, solved, and its buckling factor is the fitness the metaheuristic search (GA / ACO /
PSO) maximises. The other constraints --- first frequency, in-plane stresses, tip displacement and the
interlaminar/delamination index --- are a gate applied to the best design of each ply count, not penalty
terms inside the fitness, and the manufacturing rules are enforced by the generation and repair
operators rather than by penalties. No commercial solver is needed.

## Bring your own design manual (the plug-in point)

The only thing this repository cannot ship is *your company's* stacking rules --- and that is a
plug-in point, not a limitation. The rule set lives in exactly two functions in
`optimisers/constrained_search.py`:

- **`manufacturing_ok(seq)`** --- the hard constructability rules checked on the full laminate
  (bundled defaults: symmetry handled by construction, max 3 consecutive plies of one
  orientation, max 45-degree jump between adjacent plies, surface-ply rules);
- **`guidelines_ok(seq, alpha)`** --- the composition guidelines checked on the counts
  (bundled defaults: balance of the +/- pairs, the 10% rule per direction).

Replace their bodies with your design manual and every layer above them --- generation, repair,
search, min-ply sweep, reporting --- follows without modification, because nothing else encodes a
rule. The two functions are pure predicates on a Python list of ply angles; a rule set that fits
that signature is enough. If you do this for a real design manual, the authors would genuinely
like to hear about it (contact below).

Licence: **MIT** for the code (`LICENSE`), **CC BY 4.0** for the result artefacts under `data/` and for
the campaign records, verdicts, generated tables and pre-registrations under `solids/` (`LICENSE-DATA`).
CalculiX itself is GPL software distributed by its own authors and is neither included nor modified here.

## Install

```bash
conda env create -f environment.yml      # or: micromamba create -f environment.yml
conda activate composite-opt              # provides calculix (ccx), python, numpy, scipy
export CCX_BIN=ccx                        # the conda-forge calculix binary on PATH
ccx -v                                    # must print 2.21 -- see "Solver version" below
```

The scripts of `solids/` need, besides numpy and scipy, matplotlib for the convergence figure and a C++17
compiler for the C++ table of campaign E (`solids/lamtable/`, see "The Solids campaigns" below).

## New in v1.2.1: English throughout, proof-stage figure

No result changes: every number in the records and in the paper is the same as in v1.2.0.

- **English throughout.** Printed messages, exit messages and the notes stored in `data/*.json` are now in
  English. Italian keys of the records written by `fe/verification.py`, `exp30` and `exp31` are renamed in
  the code, in every reader and in the stored records together (for example `esito` -> `outcome`, `nota` ->
  `note`), so no rerun is needed; `prodotti` and `dispersione_pct` are kept because thousands of stored runs
  carry them. The pre-registrations in `solids/` are English translations of the text of v1.2.0 (see
  `solids/PREREG_ORIGINALS.md`).
- **Provenance notes.** Notes on where earlier figures, decks and reference values came from are worded
  neutrally: the Abaqus reference values are the authors', and the deck that is not distributed here
  belongs to the earlier design study.
- **Buckling view (Figure 3 of the paper).** `figures/fig_fe_views.py` draws it with a wider margin and the
  Z label next to its arrow (`z_label_r`, `crop_margin=14`); same model, same buckling factor (3.7068).

## New in v1.2.0: the revision runs

In round 1 of review the campaigns B, D and E were **repeated with the scale invariant inside the objective**:
every evaluation solves buckling at the nominal load and at twice it, and on a disagreement the lower product
counts (the spurious eigenvalue is never the lower one). Arms, seeds, budgets, set-up files and generators are
those of the original campaigns. A run in which no evaluation was corrected reproduces its original `best` to
within 1e-6; the others replace the after-the-fact correction of v1.1.0. The pre-registration of these runs, with
its two dated amendments, is `solids/revision_2026-11/PREREG_REVISION_2026-11-16.md` (in Italian, sanitised:
see `PREREG_ORIGINALS.md` next to it).

| What | Script (in `solids/`) | Records (in `solids/revision_2026-11/`) |
|---|---|---|
| W1 driver: campaigns B, D, E repeated; best laminates of each run | `run_revision.py run B\|D\|E K k NPROC` (needs CalculiX) | `repeated_runs/runs_B.jsonl`, `repeated_runs/runs_D.jsonl`, `repeated_runs/runs_E.jsonl` |
| W1 gate: the best admissible laminates of every run of B, up to ten, screened against every constraint | `run_revision.py gate NPROC FILE...` (needs CalculiX) | `repeated_runs/feasibility_B.jsonl` |
| W1 statistics on the repeated runs (Mann-Whitney + Holm, Wilcoxon paired on the seed, Cliff's delta) | `revision_analysis.py B\|D\|E FILE...` | `repeated_runs/OUTPUT_B.txt`, `_D`, `_E` |
| W1 checks (reproduction of the original runs, run counts) | `revision_checks.py B\|D\|E FILE...` | --- |
| W2: delamination index Q of the delivered designs on five solid meshes and bands of 2 to 6 mm | `revision_sensitivity.py w2 NPROC` (needs CalculiX) | `delamination_mesh.jsonl`; `delamination_mesh_spooles_check.jsonl` is the equivalence check of the solver |
| W3: first frequency under mesh refinement and ±5% on E1, E2, G12, density and ply thickness | `revision_sensitivity.py w3 NPROC` (needs CalculiX) | `frequency_margin.jsonl` |

Tables and figure of the paper written from these records (run from `solids/`):

| Result | Label | Script | Artefact |
|---|---|---|---|
| SM: campaign D, repeated runs | `tab:sm-d` | `revision_tables.py` (runs `d_analysis.py` with `REV_RUNS`) | `revision_2026-11/repeated_runs/runs_D.jsonl` → `tab_d.tex`, `OUTPUT_D_REV_2026-11-18.txt` |
| SM: campaign E, repeated runs | `tab:sm-e` | `revision_tables.py` (runs `e_analysis.py` with `REV_RUNS`) | `revision_2026-11/repeated_runs/runs_E.jsonl` → `tab_e.tex`, `OUTPUT_E_REV_2026-11-18.txt` |
| SM: Q on five solid meshes | `tab:sm-w2` | `make_tab_delamination_mesh.py` | `revision_2026-11/delamination_mesh.jsonl` → `tab_delamination_mesh.tex` |
| SM: feasibility of the runs of campaign B | `tab:sm-gate` | `make_tab_feasibility.py` | `revision_2026-11/repeated_runs/feasibility_B.jsonl` → `tab_feasibility_b.tex` |
| Campaign B, convergence with interquartile bands | `fig:convergence` | `make_fig_convergence.py` | `b_runs.jsonl` → `fig_convergence_b.png`, `.pdf` |

The table generators `b_analysis.py`, `cf_analysis.py`, `make_tab_hb4.py`, `make_tab_lp.py`, `make_tab_lp_sm.py` and
`make_tab_thick.py`, and `make_fig_convergence.py`, are updated for presentation only (bold headers, percent in the
header, stacking sequences in run notation, a colour-blind-safe palette with one marker per family): every number
of their artefacts is the same as in v1.1.0.

Comments and docstrings of every script are in English since v1.2.0; printed messages, the notes and keys of
the records and the pre-registrations are in English since v1.2.1 (see *New in v1.2.1*).

`d_analysis.py` and `e_analysis.py` run **without** `REV_RUNS` reproduce the analysis of v1.1.0 (with its
declared after-the-fact correction) into `tab_d_2026-10.tex`, `tab_e_2026-10.tex` and `OUTPUT_D_2026-10-03.txt`,
`OUTPUT_E_2026-10-03.txt`; they never overwrite the tables of the paper. `fe/interlaminar.py` gains two options
used by W2, the static solver (`ITERATIVE CHOLESKY`: SPOOLES fails on the finer solid meshes) and several
averaging bands from one solve; with the defaults its output is unchanged.

### Names in this bundle

The pre-registrations and the authors' repository use internal names; the bundle uses descriptive ones. W1, W2
and W3 are the work packages of `PREREG_REVISION_2026-11-16.md`: W1 the repeated campaigns, W2 the delamination
index on finer meshes, W3 the frequency margin.

| Internal name | In this bundle |
|---|---|
| `run_rev.py` | `run_revision.py` |
| `rev_analysis.py` | `revision_analysis.py` |
| `check_rev.py` | `revision_checks.py` |
| `rev_tables.py` | `revision_tables.py` |
| `w23_sensitivity.py` | `revision_sensitivity.py` |
| `make_tab_w2.py` | `make_tab_delamination_mesh.py` |
| `tab_w2.tex` | `tab_delamination_mesh.tex` |
| `make_tab_gate.py` | `make_tab_feasibility.py` |
| `tab_gate_b.tex` | `tab_feasibility_b.tex` |
| `e4_benchmark.py` | `closed_form_benchmark.py` |
| `w1/rev_B.jsonl` | `revision_2026-11/repeated_runs/runs_B.jsonl` |
| `w1/rev_D.jsonl` | `revision_2026-11/repeated_runs/runs_D.jsonl` |
| `w1/rev_E.jsonl` | `revision_2026-11/repeated_runs/runs_E.jsonl` |
| `w1/rev_gate_B.jsonl` | `revision_2026-11/repeated_runs/feasibility_B.jsonl` |
| `w1/OUTPUT_REV_B.txt` | `revision_2026-11/repeated_runs/OUTPUT_B.txt` |
| `w1/OUTPUT_REV_D.txt` | `revision_2026-11/repeated_runs/OUTPUT_D.txt` |
| `w1/OUTPUT_REV_E.txt` | `revision_2026-11/repeated_runs/OUTPUT_E.txt` |
| `w2_iterative.jsonl` | `revision_2026-11/delamination_mesh.jsonl` |
| `w2_spooles_20x10_20x25.jsonl` | `revision_2026-11/delamination_mesh_spooles_check.jsonl` |
| `w3.jsonl` | `revision_2026-11/frequency_margin.jsonl` |
| `PREREG_REVISIONE_2026-11-16.md` | `revision_2026-11/PREREG_REVISION_2026-11-16.md` |
| `exp10_peel_mesh_sweep_PUBBLICATO_2026-07.json` | `data/exp10_peel_mesh_sweep_published_2026-07.json` |
| `PREREG_FUSIONE_B_2026-09-30.md` | `PREREG_B_2026-09-30.md` |
| `PREREG_FUSIONE_C_2026-10-01.md` | `PREREG_C_2026-10-01.md` |
| `PREREG_FUSIONE_CF_2026-09-28.md` | `PREREG_CF_2026-09-28.md` |
| `PREREG_FUSIONE_D_2026-10-02.md` | `PREREG_D_2026-10-02.md` |
| `PREREG_FUSIONE_E_2026-10-03.md` | `PREREG_E_2026-10-03.md` |
| `PREREG_FUSIONE_FE_2026-09-28.md` | `PREREG_FE_2026-09-28.md` |
| `rev_runs/` (output folder of the drivers) | `revision_runs/` |

## Solids paper: result → script map

Every table of the Solids paper and of its Supplementary Materials that is computed from data is written by
a script of `solids/` from the records next to it; no number in those tables is hand-copied. The left column
names the result by its `\label` in the manuscript (table numbers change with the journal's format, labels do
not). Run from `solids/` (`cd solids && python3 <script>`): the scripts find `fe/`, `optimisers/` and
`experiments/` one level up.

| Result | Label | Script | Artefact (reads → writes) |
|---|---|---|---|
| Closed-form benchmark | `tab:cf` | `cf_analysis.py` | `cf_runs.json` → `tab_cf.tex`, `OUTPUT_CF_2026-09-28.txt` |
| Campaign B, four orientations | `tab:b4` | `b_analysis.py` | `b_runs.jsonl` → `tab_b_S4.tex`, `OUTPUT_B_2026-10-01.txt` |
| Campaign B, eight orientations | `tab:b8` | `b_analysis.py` | `b_runs.jsonl` → `tab_b_S8.tex` |
| Campaign B, convergence (with interquartile bands since v1.2.0) | `fig:convergence` | `make_fig_convergence.py` | `b_runs.jsonl` → `fig_convergence_b.png`, `.pdf` [^png] |
| Best laminates of campaign B against the delivered designs | `tab:hb4` | `make_tab_hb4.py` | `recover_b.json`, `recover_b_s8c2_top8.json` → `tab_hb4.tex` |
| Lamination-parameter bound on the FE panel | `tab:lp` | `make_tab_lp.py` | `lp_bound_fe*_*.json`, `screen_lpv.json`, `recover_b*.json`, `b_runs.jsonl`, `c_runs.jsonl` → `tab_lp.tex` |
| Thick laminates (counts, table time) | `tab:thick` | `make_tab_thick.py` | `thick_counts.jsonl` → `tab_thick.tex` |
| The DFA of the restricted set | `fig:dfa` | `fig_dfa.py` | the live automaton of `optimisers/laminate_language.py` → `fig_dfa.tex` |
| The designer's loop | `fig:loop` | --- (TikZ drawn by hand) | `fig_loop.tex`; its numbers are those of the text |
| SM: LP bound, closed form | `tab:sm-lpcf` | `make_tab_lp_sm.py` | `lp_bound_cf.json`, `lp_retrieval_cf.json` → `tab_lp_cf.tex` |
| SM: mesh study, six delivered laminates | `tab:sm-mesh-delivered` | `make_tab_mesh.py` | `mesh_study_paper.json` → `tab_mesh_delivered.tex` |
| SM: pilot FE campaign | `tab:fe` | `fe_analysis.py` | `fe_runs.jsonl` → `tab_fe.tex`, `OUTPUT_FE_2026-09-28.txt` |
| SM: campaign B, secondary measure | `tab:sm-m2` | `b_analysis.py` | `b_runs.jsonl` → `tab_b_m2.tex` |
| SM: all LP bounds on the FE panel | `tab:sm-lpfull` | `make_tab_lp_sm.py` | `lp_bound_fe*_*.json`, `concavity_check.json` → `tab_lp_full.tex` |
| SM: rounded laminates two plies below | `tab:sm-lpv` | `make_tab_lp_sm.py` | `screen_lpv.json` → `tab_lp_lpv.tex` |
| SM: campaign C | `tab:c` | `c_analysis.py` | `c_runs.jsonl`, `c_setup.json`, `c_screen.json`, `screen_lpv.json` → `tab_c.tex`, `OUTPUT_C_2026-10-01.txt` [^screen] |
| SM: campaign D | `tab:sm-d` | `revision_tables.py` (v1.2.0, above) | `revision_2026-11/repeated_runs/runs_D.jsonl`, `d_setup.json`, `lp_bound_fe_S4_N100_*` → `tab_d.tex` |
| SM: mesh study at 100-104 plies | `tab:sm-mesh-thick` | `make_tab_mesh.py` | `mesh_study_thick.json`, `mesh_study_A2.json`, `mesh_study_A2b.json` → `tab_mesh_thick.tex` [^a2] |
| SM: campaign E | `tab:sm-e` | `revision_tables.py` (v1.2.0, above) | `revision_2026-11/repeated_runs/runs_E.jsonl`, `e_setup.json`, `lp_bound_fe*_S8_N100_*` → `tab_e.tex` |

[^png]: The PNG is bit-stable across runs; the PDF written by matplotlib carries a time stamp, so compare the PNG.
[^screen]: The full FE screen of campaign C (the pre-registered HC1) runs on a cluster with
    `python3 c_analysis.py --screen` and writes `c_screen.json`; without `--screen` the script reads it.
[^a2]: `mesh_study_A2.json` and `mesh_study_A2b.json` (the combined case at 100-104 plies) are records of a
    mesh study run with the same deck (`fe_panels.py`); their generators belong to a separate line of work and
    are not part of this bundle. `mesh_study_paper.py` and `mesh_study_thick.py`, which write the other two
    files, are.

Numbers quoted in the text, and the records they come from:

| Result | Script | Record |
|---|---|---|
| Lamination-parameter bounds (FE panel), with and without cuts | `lp_bound_fe.py`, `lp_bound_fe2.py` (adaptive margin on an active frequency constraint), driven by `run_lp_bounds.sh`; `lp_bound_d.py`, `lp_bound_e.py`, `lp_bound_e2.py` at 100 plies | `lp_bound_fe_*.json`, `lp_bound_fe2_*.json` |
| Concavity (chord test), gradient sensitivity, canary of the relaxed model, cost of the bound | `concavity_check.py`, `certificate_sensitivity.py`, `canary_relaxed.py`, `lp_bound_cost.py` | `concavity_check.json`, `certificate_sensitivity_*.json`, `canary_relaxed.json`, `lp_bound_cost.json` |
| LP bound on the closed form and the two-level LP route | `lp_bound_cf.py`, `lp_retrieval_cf.py` | `lp_bound_cf.json`, `lp_retrieval_cf.json` |
| Enumeration threshold | `enum_threshold.py` (cost model from `time_solve_vs_plies.py`) | `enum_threshold.json`, `time_solve_vs_plies.json` |
| Break-even of the table at 48 plies (a time measurement, not deterministic) | `measure_breakeven.py` | `breakeven_48.json` |
| Recovery of the laminates behind the best values | `recover_best.py`, `recover_b.py`, `recover_top8.py`, `recover_one.py`, `recover_d.py`, `recover_e.py` | `recover_*.json`, `top8.json` |
| Post-hoc screen of campaign C | `c_posthoc_screen.py` | `c_posthoc_screen.json` |

### The Solids campaigns

The campaign drivers are `run_cf.py` (closed form), `run_fe.py` (pilot FE campaign), `run_b.py`, `run_c.py`,
`run_d.py` and `run_e.py` (campaigns B to E; D and E are dealt over several nodes and merged by `merge_d.py`
and `merge_e.py`). The heuristics are in `heuristics.py`, `heuristics_b.py` (the guided operators) and
`heuristics_c.py`, tested by `test_heuristics_b.py` and `test_heuristics_c.py`. Each campaign was
pre-registered before its first evaluation: `PREREG_*.md` (in Italian), sanitised for host names,
session tags, the site and the companion's venue, with no number, hypothesis, threshold, arm or test changed;
the commits and md5 of the originals are in `PREREG_ORIGINALS.md`. Two of them carry an amendment appended after their campaign and dated in the text (CF,
2026-10-02; FE, 2026-09-30: the R-GA arm is not the design-campaign GA, which is compared in campaign B); the
body above each amendment is the text committed before the campaign. The FE campaigns take hours to days on many cores and need CalculiX;
the analysis scripts of the map above need neither.

Campaign E uses the table of admissible laminates in C++ (`lamtable/`), identical to `lang.py` draw for draw
(`lamtable/test_lamtable.py`). No binary is shipped; build it next to the sources:

```bash
cd solids/lamtable
clang++ -O2 -std=c++17 -o lamtable lamtable.cpp                                # count tool
clang++ -O2 -std=c++17 -shared -fPIC -o liblamtable.dylib liblamtable.cpp      # macOS
g++     -O2 -std=c++17 -shared -fPIC -o liblamtable.so    liblamtable.cpp      # Linux
python3 test_lamtable.py
```

Labels in the paper and in the records:

| paper | records |
|---|---|
| R-GA, ACO, G-ACO, L-GA (closed form, pilot) | P1GA, P1ACO, GACO, GGA |
| GA, ACO, PSO (unguided, campaign B) | GA-U, ACO-U, PSO-U |
| G-GA, G-ACO, G-PSO | GA-G, ACO-G, PSO-G |
| DGA, DGA+Draw | DGA-F, DGA-D |
| LP-draw, LP-GA | LP-D, LP-GA |

Machines. The `host`/`machine` fields of the records carry neutral labels: `node01`-`node08` and
`nodeR1`-`nodeR4` are compute nodes (CalculiX 2.23 on Linux); `wsM` and `laptop` are two local machines (CalculiX
2.21 on macOS). One run of the revision computed on both a node and `wsM` gave identical records.

### The language module

`solids/lang.py` is the **research version** of the language of admissible stacking sequences (the table F
with the four operations Test, Complete, Draw and Count) on which every campaign of the paper ran; it is
shipped as it was when the numbers were produced. `solids/closed_form_benchmark.py` is the closed-form benchmark that
the heuristics import from the same research code.

The maintained library is *Counting and Sampling Manufacturable Stacking Sequences: code*, Zenodo,
<https://doi.org/10.5281/zenodo.23391634> (concept DOI), which accompanies the article arXiv:2610.23146. The
equivalence of the two was checked by a canary kept in the authors' repository (it needs both modules side by
side, so it is not part of this bundle): 8000 checks on the orientation sets Sigma4, Sigma8 and Sigma12 at
16 to 48 plies, with identical counts, identical draws for the same seed and identical completability of
prefixes. For new work, use the library.

## Toolchain and validation: result → script map

The scripts below are the toolchain released in v1.0.x. Its validation is now part of the Solids paper; where
a result is in that paper the second column gives its `\label`, otherwise the row documents a result of the
toolchain that the Solids paper does not carry ("toolchain").

### Solver version

All published numbers were produced with **CalculiX 2.21** (`CCX_BIN`); `environment.yml` does not pin
the version, so check `ccx -v` before comparing digits. `VALIDATION.md` records an independent re-run on
2.23: the core results reproduce, and the two cases where a number moved are documented there, with the
cause, rather than silently averaged away. Buckling and interlaminar solves are run with
`OMP_NUM_THREADS=1` on purpose (threaded buckling is unreliable below ccx 2.21); parallelism comes from
evaluating independent candidates concurrently, which does not change the search.

### Replication of results

One command regenerates the toolchain results, in two tiers:

```bash
./reproduce.sh quick     # minutes: validation, benchmark, experiment comparison, canaries, figures
./reproduce.sh full      # hours:   the optimisation campaigns (30-seed comparison, min-ply sweeps)
./reproduce.sh all       # both
```

Every script writes a JSON artefact under `data/` and prints what it regenerates.

| Item | Label | Script | Artefact |
|---|---|---|---|
| FE reference view (buckling) | `fig:buck` | `figures/fig_fe_views.py` [^onescript] | `figures/_out/fig_ref_*.pdf` [^prov] |
| Validation, quasi-isotropic block | `tab:validation` | `experiments/exp1_abaqus_validation.py` | printed; see `VALIDATION.md` |
| Validation, modal row | `tab:validation` | `experiments/exp29_modal_cross_solver.py` | `data/exp29_modal_cross_solver.json` [^modal] |
| Validation, cross-ply block | `tab:validation` | `experiments/exp2_crossply_baseline.py` (all four comparisons, including the 6.9% torsion case) | printed; see `VALIDATION.md` |
| Validation against measured plates | `tab:experimental` (SM) | `experiments/exp9_experimental_validation.py` → `figures/fig_validation_parity.py` | `experiments/_out/exp9/` |
| Delivered designs | `tab:feasible`, `tab:explicitseq` | `experiments/exp3_minply_sequences.py` (+ `exp3b` for the C1 row) | `data/exp3_minply_sequences.json`, `data/exp3b_c1_freq_constrained.json` |
| Axial ply-count sweep | `tab:axialsweep` (SM) | `experiments/exp3_minply_sequences.py` (`sweeps.set2.c1_axial`) | `data/exp3_minply_sequences.json` |
| Minimum-ply sweep | `tab:minply` (SM) | `experiments/exp16_minply_sweep.py` | `data/exp16_minply_sweep.json`, `data/tab_minply_generated.tex` [^generated] |
| Verification layer: failure modes and controls | `tab:failures` | `fe/verification.py`; `experiments/exp30_fault_injection.py`, `exp31_screen_delivered.py`, `exp13_solid_buckling_spurious.py`, `exp18_reference_load_screen.py`, `exp10_peel_mesh_sweep.py` | `data/exp30_*.json`, `data/exp31_*.json`, `data/exp13_*.json`, `data/exp18_*.json`, `data/exp10_*.json` |
| Optimiser comparison, 30 seeds, two orientation sets | toolchain | `experiments/exp4_optimiser_comparison.py` | `data/exp4_optimiser_comparison.json` [^exp4] |
| Haftka-Walsh benchmark | toolchain | `experiments/exp6_haftka_walsh.py` → `figures/fig_benchmark_haftka_walsh.py` | `data/exp6_haftka_walsh.json` |
| Pitfalls, panel A (weak-material chop) | toolchain | `experiments/exp15_panelA_weakchop.py` → `figures/fig_pitfalls.py` | `data/exp15_panelA_weakchop.json` |
| Pitfalls, panel B (spurious solid buckling) | toolchain | `experiments/exp13_solid_buckling_spurious.py` → `figures/fig_pitfalls.py` | `data/exp13_solid_buckling_spurious.json` |
| FE certification and robustness | toolchain | `experiments/exp7_fe_certification.py`, `exp8_robustness.py` | printed |
| Isotropic canaries | toolchain | `experiments/exp14_isotropic_canaries.py` | printed |
| Budget convergence at N=48 | toolchain | `experiments/exp19_budget_convergence.py` | `data/exp19_budget_convergence.json` |

Two results of the Supplementary Materials are not regenerated by this bundle: the change of the buckling
factor under a superposed torque (`tab:sm-torsion`) and the comparison of exact against rejection-based
restart (`tab:sm-restart`), whose records are kept by the authors.

[^onescript]: One script produces three views: two eigenvalue solves on the S8R shell plus a static
    solve on the C3D8I solid; the Solids paper uses the buckling one.
[^prov]: Provenance in `data/fig_fe_views_provenance.json`; a 1% canary on the buckling factor and
    on the first frequency, against the validation table, refuses to write the figure if it drifts.
[^generated]: **Both files are written by the run.** The sweep is the generator: the table is
    regenerated from it, never transcribed.
[^modal]: The Abaqus side cannot be re-run without a commercial licence, so the Abaqus result
    file itself is distributed as `data/exp29_abaqus_freq661.dat`: its eigenvalues can be read
    back by anyone. The CalculiX side regenerates. Five modes are compared, not one.
[^exp4]: Keys `set1`/`set2`, with `per_seed`, median/IQR and the Holm-corrected tests.
    **`data/exp4_optimiser_comparison_set2.json` is SUPERSEDED**: it predates the deterministic-seed
    fix and its C1 omnibus (p=0.0398) contradicts the current one (p=0.83). It is kept only as a
    record of the earlier revision --- do not verify against it.

> **Artefact-name drift in exp4, and which file is current.** Two files in `data/` were
> written by an earlier revision of the script that ran one alphabet at a time:
> `exp4_optimiser_comparison_set2.json` and `exp5_alphabet_set1.json`. **Both are SUPERSEDED.** The script
> in this bundle runs both alphabets in one pass and writes a single `exp4_optimiser_comparison.json` with
> `set1`/`set2` keys, and that is the current file: it gives best $4.6468 \to 4.7222$ on C1,
> $2.2627 \to 2.5391$ on C2 and $2.1309 \to 2.2016$ on C3 (set1 → set2); the C1
> seed-means give $3.3316 \to 4.0984$, i.e. $+23.0\%$, with $+17.1\%$ / $+18.8\%$ / $+34.9\%$ per
> optimiser and $+10.2\%$ / $+6.9\%$ on C2 / C3. The legacy `exp5_alphabet_set1.json` gives 4.6439 on
> C1 and 2.1147 on C3 instead. Verified 2026-07-25 by recomputing every figure from both files. Do not
> verify against either legacy file; they are kept as a record of the earlier revision. Being a 30-seed
> stochastic campaign, a re-run reproduces the ranking and the significance pattern, not the digits
> (`VALIDATION.md`).

> **Re-deriving the statistics without re-running the campaign.**
> `python experiments/exp4_optimiser_comparison.py --restat` recomputes every summary statistic and
> every test in `data/exp4_optimiser_comparison.json` from the `per_seed` records the file already
> holds: no FE solve, no search, seconds instead of 540 `ccx` runs. The 30 per-seed buckling factors
> are the raw data of this experiment; mean, standard deviation, median, IQR, Kruskal--Wallis,
> Mann--Whitney and Holm are functions of them alone. Added for audit finding C2 (2026-07-22): the Holm
> correction had been applied to p-values already rounded to four decimals, which gave
> $4\times10^{-4}$ where the raw value gives $3.46\times10^{-4}$ on the GA-ACO shear comparison. The
> verdict was unchanged, but the defect was in the generator, so the fix belongs there and the numbers
> had to be regenerated from the raw record. All p-values are now stored to four *significant figures*:
> on a log scale, four decimals turns $6.5\times10^{-6}$ into `0.0`.

The tables not listed above are inputs, not results: they state the load cases, the constraints, the
material data and the optimiser settings, and are read from the manuscript, not generated.

Both modal rows of the validation table are reproducible from this bundle: the quasi-isotropic one by
`exp29_modal_cross_solver.py` (ccx re-run here, Abaqus result file distributed as
`data/exp29_abaqus_freq661.dat`) and the cross-ply anchor by `exp2`. Until 2026-08-26 the table carried
a third row, 41.96/41.91 Hz, measured on a 928-node crop of an Abaqus model of the earlier design study that is not part
of this bundle: it was the one row no reader could recompute, and it has been replaced rather than kept.

Run any script of the toolchain from the repository root so the `fe` and `optimisers` packages are
importable (`PYTHONPATH=$PWD`).

## Layout

```
fe/                       finite-element evaluators (all CalculiX-based)
  plate_model.py          2D S8R composite-shell deck + buckling/frequency eval
  interlaminar.py         3D solid peel/delamination index Q (free-edge recovery)
  ccx_runner.py           run a ccx deck and parse its .dat/.frd results
  materials.py            orthotropic lamina registry
  frd_parse.py            CalculiX .frd result parser
  verification.py         the verification layer (ok / suspect / rejected)
optimisers/
  metaheuristics.py       GA / ACO / PSO over the (symmetric) ply sequence
  constrained_search.py   constrained min-ply search, load cases, fitness
  laminate_language.py    the automaton of the manufacturing rules, exact counting and sampling
experiments/              one script per toolchain experiment (see below)
figures/                  figure generators of the toolchain
data/                     regenerated result JSON of the toolchain (committed)
solids/                   the campaigns of the Solids paper: drivers, heuristics, LP bound, records,
                          analysis scripts, generated tables, pre-registrations
  lamtable/               the table of admissible laminates in C++ (campaign E)
```

The laminates are **mid-plane symmetric**: the optimisers search the half-stack and the full
laminate is the half followed by its mirror.

## Toolchain experiments

| Script | Reproduces | Needs ccx |
|--------|------------|-----------|
| `experiments/exp1_abaqus_validation.py` | ccx-vs-Abaqus validation deck (Abaqus side is the authors' reference) | yes |
| `experiments/exp2_crossply_baseline.py` | 60-ply cross-ply baseline vs the Abaqus reference | yes |
| `experiments/exp3_minply_sequences.py`  | the six delivered minimum-ply stacking sequences (the delivered-designs table) | yes |
| `experiments/exp4_optimiser_comparison.py` | 30-seed GA/ACO/PSO comparison + restricted-vs-extended alphabet | yes |
| `experiments/exp6_haftka_walsh.py`      | Haftka-Walsh benchmark: recover 12/12 + 8/8 global optima | no (closed-form) |
| `experiments/exp7_fe_certification.py`  | exhaustive N=8 certification: GA within 0.51-0.59% over three seeds of the FE global optimum | yes |
| `experiments/exp8_robustness.py`        | buckling-evaluator robustness (the governing mode is the lowest eigenvalue) | yes |

Run, e.g.:

```bash
PYTHONPATH=$PWD NPROC=8 python experiments/exp3_minply_sequences.py
```

The heavier experiments (exp3, exp4) are embarrassingly parallel over candidates/seeds and were
run on a multi-core node; set `NPROC` to the number of cores. `run_remote.sh` runs one of them on an ssh
host with CalculiX installed (`CCX_REMOTE=<host>`).

## Validation

`VALIDATION.md` records the result-vs-paper comparison from an independent re-run on a different
CalculiX version (2.23 vs 2.21); the core results reproduce exactly.

### What cannot run from a clean clone

One step needs `decks/Composite_buckling_3.inp`, the Abaqus deck of the earlier design study, which
is not versioned in this repository: `exp15_panelA_weakchop`, panel (A) of
the pitfalls figure. `reproduce.sh` reports it as SKIPPED and carries on with the rest; set `REF_DECK` to
point at your own copy to run it. Panel (B), `exp13_solid_buckling_spurious`, builds its own deck and
runs from a clean clone. Everything else in `quick` runs from what is in this repository.

The Abaqus side of any cross-solver comparison is likewise not reproducible here: Abaqus is commercial,
and its numbers are the authors' reference runs, quoted in `VALIDATION.md` with their provenance.

## Provenance of artefacts that are NOT regenerated by this bundle

Declared here so that no gap is silent (audit 2026-07-20, section E):

- The FE reference views are generated in-bundle by `figures/fig_fe_views.py`.

- **The seven "Source's own" values of NASA TP-3007 are verified against the source** (checked
  2026-08-26 on the public NTRS scan, <https://ntrs.nasa.gov/api/citations/19900016761/downloads/19900016761.pdf>).
  They are printed in **Table 8, "Analytic Buckling Loads, Critical End-Shortenings, and Nominal
  Thicknesses for Plates Without Cutouts"**, page 17, and every one matches the value used here:
  aluminium 1773, [0_10]s 9272, [90_10]s 2473, [(0/90)_5]s 6544, [(+-30)_6]s 9898, [(+-45)_6]s
  10962, [(+-60)_6]s 5944 lb. The nominal thicknesses in the same table (0.0647, 0.1100, 0.1100,
  0.1100, 0.1176, 0.1300, 0.1176 in.) match the ply thicknesses used here as well. The measured
  loads of Tables 2-7 and the three rows of TP-2528 were already verified.
  NOTE: the audit of 2026-07-20 recorded these seven as "not printed in any table, plausibly
  digitised from figures, NOT VERIFIED". That was wrong, and the entry is withdrawn: they are
  tabulated. The mistake is instructive -- the report is a 1990 scan whose OCR renders the values
  with a thousands space ("9 272") and one measured load with a capital O for the final zero
  ("579O"), so a plain text search for the digits finds nothing and reads as absence.

## The verification layer, as a component

`fe/verification.py` is the deterministic screen of the verification layer of the Solids paper
(`sec:disc-tool`, `tab:failures`): it takes a design together with the evidence gathered about it and
returns `ok`, `suspect` or `rejected` with the reasons attached. A control that did not run leaves the
verdict at `suspect` rather than at `ok`, so a design nothing was checked on cannot pass.

Two experiments exercise it, and both ship their artefacts:

- `experiments/exp30_fault_injection.py` injects, on purpose, the fault each control is meant to
  catch, and records whether the control fires. **One result is negative and reported as such:** the
  weak-material chop does not reproduce on the panel of this study, so its control is verified on the
  documented signature rather than end to end.
- `experiments/exp31_screen_delivered.py` runs the screen on the six delivered designs.

The screen costs two buckling solves per design, for the load-scaling invariant, so it screens
delivered designs rather than every candidate the search evaluates.

## Contact

Alessio Langiu --- CNR-ISMAR, Institute of Marine Sciences, Italy --- <alessio.langiu@cnr.it>. This is the
address to write to about the plug-in point above, about running the tool on a different design manual, or
about anything else in this bundle: a question reaches a person, not a repository.

## Citing

Archived release: **DOI [10.5281/zenodo.22109868](https://doi.org/10.5281/zenodo.22109868)** (concept
DOI --- it always resolves to the latest version; cite this one). `CITATION.cff` carries the same data.

If you use this bundle, please cite the paper:

> A. Langiu, F. Rubino, G. Canale, *Stacking-sequence design of aero-engine laminates with guaranteed
> manufacturability*, accepted in *Solids* (MDPI), 2026.

If you use the exact operations on the language of admissible laminates, please cite also the article
arXiv:2610.23146 (*Counting and Sampling Manufacturable Stacking Sequences*) and its code,
<https://doi.org/10.5281/zenodo.23391634>. Load cases and the structural-integrity model follow the
reference cases of Canale et al., *The Open Mechanical Engineering Journal* 12 (2018).
