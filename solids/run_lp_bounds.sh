#!/bin/bash
# LP bounds on the FE panel (lp_bound_fe.py): classic (rules relaxed) and with valid cuts, at the delivered
# thickness and two plies below. Sequential, 16 workers, nice 19 (node02 hosts services). Log per run.
cd "$(dirname "$0")"
export CCX_BIN=${CCX_BIN:-ccx}
PY=${PY:-python3}
# every mode, alphabet and (case, N), one log per run
for mode in "" "--cuts"; do
  for a in S4 S8; do
    for cn in "c1_axial 48" "c1_axial 46" "c2_side 50" "c2_side 48" "c3_combo 54" "c3_combo 52"; do
      set -- $cn
      tag=${a}_N$2_$1${mode:+_cuts}
      nice -n 19 $PY lp_bound_fe.py $a $2 $1 16 $mode > lpfe_$tag.log 2>&1
      tail -1 lpfe_$tag.log
    done
  done
done
echo ALL DONE
