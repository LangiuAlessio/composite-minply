# Source Abaqus decks (input data)

One experiment reads an Abaqus deck of the earlier design study that is **not distributed
here**, because it belongs to that study rather than to this work:

    Composite_buckling_3.inp    (60-ply C3D8I solid, ~14k nodes, load case 3 / axial)

It is `experiments/exp15_panelA_weakchop.py`, which produces panel (A) of the pitfalls figure.
`reproduce.sh` reports it as SKIPPED and carries on with everything else; that panel is the only
result in the paper that a clean clone cannot regenerate, and the paper says so. Panel (B) does not
need it: `experiments/exp13_solid_buckling_spurious.py` builds its own deck.

Nothing in this study is covered by copyright or by any proprietary restriction: the deck is simply
not part of this archive. To reproduce that panel, put your own deck in this directory, or
point `REF_DECK` at it, and run it on a machine with CalculiX:

    CCX_REMOTE=<host> ./run_remote.sh experiments.exp15_panelA_weakchop
