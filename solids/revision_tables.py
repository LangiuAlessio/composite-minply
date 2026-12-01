"""Tables D and E: runs d_analysis.py and e_analysis.py on the runs with the scale invariant inside the
objective (REV_RUNS). Without REV_RUNS the two scripts analyse d/e_runs.jsonl into tab_d_2026-10.tex /
tab_e_2026-10.tex and never touch the tables of the paper.
Writes tab_d.tex, tab_e.tex, OUTPUT_D_REV_2026-11-18.txt, OUTPUT_E_REV_2026-11-18.txt."""
import os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
W1 = HERE / 'revision_2026-11' / 'repeated_runs'
# re-run the D and E analyses on the repeated runs
for s, f in (('d_analysis.py', 'runs_D.jsonl'), ('e_analysis.py', 'runs_E.jsonl')):
    subprocess.run([sys.executable, str(HERE / s)], cwd=HERE, check=True, stdout=subprocess.DEVNULL,
                   env={**os.environ, 'REV_RUNS': str(W1 / f)})
