# lamtable — the table F in C++

`lamtable.cpp` builds the table of admissible symmetric laminates cell for cell as `lang.py` (Spec + Language.build),
with completion counts in double (for drawing) and modulo 2^61−1 (to compare exactly with Python).

    clang++ -O2 -std=c++17 -o lamtable lamtable.cpp
    ./lamtable count 8 100

Validation (03/10/2026): 38 of 38 known counts identical modulo 2^61−1 (S4 and S8 at 16–48 plies, S4 at 100,
S12 at 20 and 48); S8 at 100 plies identical too (5.408·10^29), built in 108 s with 3.5 GB peak, 161.5 M cells
(Python: 55 min and one copy per process). Next: shared library with Complete and weighted Draw for the heuristics.
