#!/usr/bin/env python3
"""Generates the DFA figure (restricted alphabet, 12 states) for the companion paper, IN TIKZ.

The figure is NOT drawn by hand: the states and transitions come from `build_dfa`
in `optimisers/laminate_language.py`, i.e. from the same automaton that
`algo_dfa/parikh_dp.py --check` verifies by brute force against the live functions
`manufacturing_ok`/`guidelines_ok`. If the rules ever change, the figure changes.

The drawing shows 8 cross arcs instead of 24 because the DFA FACTORISES them:
for every angle b different from the last one, delta((a,r), b) = (b,1) INDEPENDENTLY of r.
This is not a graphical simplification taken on trust: `check_factorisation` verifies it
on the transition table and raises if it does not hold, so the grouping into
boxes (one per angle, three states inside) is a proven property of the automaton.

Usage:
    python3 fig_dfa.py                 # writes fig_dfa.tex (fragment) + fig_dfa_standalone.tex
    python3 fig_dfa.py --pdf           # and compiles the preview with pdflatex
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from optimisers.laminate_language import MAXRUN, build_dfa  # noqa: E402

# Cyclic order of the angles: consecutive in this list = 45 degrees of misorientation,
# opposite = 90 degrees (forbidden). The adjacency graph of the restricted alphabet IS this
# four-cycle; the order of the rows of the figure makes it visible.
CYCLE = (0, 45, 90, -45)
DX, DY = 2.7, -2.15                      # horizontal step (run) and vertical step (angle)

# Lanes of the orthogonal routing. Each cross arc has ITS OWN lane: two arcs never
# share a vertical stretch, so every arc can be followed by eye. The descents are on
# the left, the ascents on the right, and the pair that closes the cycle (0 <-> -45) runs outside
# all the others.
LANE_DOWN = {0: -1.15, 1: -1.75, 2: -2.35}      # key: starting row
LANE_UP = {1: 6.55, 2: 7.15, 3: 7.75}
LANE_WRAP_L, LANE_WRAP_R = -2.95, 8.35


def label(a):
    return r"$0^\circ$" if a == 0 else rf"${a}^\circ$".replace("-", "-")


def check_factorisation(S, idx, trans):
    """Check that delta((a,r), b) = (b,1) for every r, when b != a.

    This is what authorises the figure to draw ONE arc per pair of angles instead of
    three. Verified, not assumed: if it fails, the figure would be a lie and the script dies.
    """
    for i, (a, r) in enumerate(S):
        for j, sym in trans[i]:
            if sym != a:
                assert S[j] == (sym, 1), (
                    f"FALSE factorisation: delta(({a},{r}), {sym}) = {S[j]}, not ({sym},1). "
                    "The box figure is no longer legitimate: redraw it arc by arc."
                )
    return True


def adjacency(S, trans):
    """Ordered pairs of angles (a -> b), b != a, admitted by the automaton."""
    pairs = set()
    for i, (a, _r) in enumerate(S):
        for j, sym in trans[i]:
            if sym != a:
                pairs.add((a, sym))
    return sorted(pairs, key=lambda p: (CYCLE.index(p[0]), CYCLE.index(p[1])))


def emit_tikz(alpha):
    # automaton and its verified factorisation
    S, idx, trans = build_dfa(alpha)
    check_factorisation(S, idx, trans)
    pairs = adjacency(S, trans)

    rows = {a: i for i, a in enumerate(CYCLE)}
    out = []
    w = out.append

    # TikZ preamble and styles
    w(r"\begin{tikzpicture}[")
    w(r"    >=Latex, node distance=0pt,")
    w(r"    st/.style={circle, draw, minimum size=9.5mm, inner sep=0pt, font=\small},")
    w(r"    acc/.style={st, double, double distance=1pt},")
    w(r"    grp/.style={rounded corners=3pt, draw=black!35, dashed, inner sep=4.5pt},")
    w(r"    cross/.style={->, thick, black!70, rounded corners=4pt},")
    w(r"    run/.style={->, thick},")
    w(r"    lbl/.style={font=\footnotesize, inner sep=1.5pt, fill=white},")
    w(r"  ]")
    w("")
    w(r"  %% --- states: (angle, run length). Row = angle, column = run. ---")
    w(r"  %% The states at run 1 (double circle) are ALL AND ONLY the initial and accepting")
    w(r"  %% states: initial because the first ply always opens a run, accepting")
    w(r"  %% because the mirror duplicates the last ply and an admissible half-stack must")
    w(r"  %% therefore end with run 1. There are four of them, and the caption says so: that is why")
    w(r"  %% there is no entry arrow, which here would just be one more arc on top of")
    w(r"  %% the cross ones.")
    # one node per state
    for a in CYCLE:
        for r in range(1, MAXRUN + 1):
            x, y = (r - 1) * DX, rows[a] * DY
            style = "acc" if r == 1 else "st"
            w(rf"  \node[{style}] (s{rows[a]}{r}) at ({x:.2f},{y:.2f}) {{{label(a)}$_{{{r}}}$}};")
    w("")
    w(r"  %% --- run arcs: same ply repeated, the counter advances. ---")
    w(r"  %% The run stops at 3: the quadruple aaaa is the forbidden factor.")
    # run arcs
    for a in CYCLE:
        for r in range(1, MAXRUN):
            w(
                rf"  \draw[run] (s{rows[a]}{r}) -- node[lbl, above] {{{label(a)}}} "
                rf"(s{rows[a]}{r + 1});"
            )
    w("")
    w(r"  %% --- boxes per angle: the three run lengths of one same angle. ---")
    w(r"  %% Groupable because delta((a,r), b) = (b,1) for EVERY r (verified in")
    w(r"  %% fig_dfa.py::check_factorisation): one arc leaving the box stands for three.")
    # one box per angle
    for a in CYCLE:
        i = rows[a]
        # No label on the box: the angle is already written inside every state, and
        # a label on the right ends up under the arcs that leave from right there.
        w(rf"  \node[grp, fit=(s{i}1)(s{i}{MAXRUN})] (box{i}) {{}};")
    w("")
    w(r"  %% --- cross arcs: change of angle, the run restarts from 1. ---")
    w(r"  %% The arcs between angles 90 degrees apart (0-90 and 45--45) are missing: they are the forbidden")
    w(r"  %% factors of length 2, i.e. the disorientation rule.")
    # cross arcs, each on its own lane
    n = len(CYCLE)
    for a, b in pairs:
        ia, ib = rows[a], rows[b]
        assert (ib - ia) % n in (1, n - 1), f"unexpected arc {a}->{b}: not adjacent in the cycle"
        ya, yb = ia * DY, ib * DY
        lb = label(b)

        if ib == ia + 1:                                  # short descent, lane on the left
            x = LANE_DOWN[ia]
            w(
                rf"  \draw[cross] (box{ia}.west) -- ({x:.2f},{ya:.2f}) -- "
                rf"node[lbl, pos=0.5] {{{lb}}} ({x:.2f},{yb:.2f}) -- (s{ib}1.west);"
            )
        elif ib == ia - 1:                                # short ascent, lane on the right
            x, ym = LANE_UP[ia], (ya + yb) / 2
            w(
                rf"  \draw[cross] (box{ia}.east) -- ({x:.2f},{ya:.2f}) -- "
                rf"node[lbl, pos=0.5] {{{lb}}} ({x:.2f},{ym:.2f}) -- (0,{ym:.2f}) -- "
                rf"(s{ib}1.south);"
            )
        elif ia == n - 1 and ib == 0:                     # cycle closure, above on the left
            x, ym = LANE_WRAP_L, -DY * 0.5
            w(
                rf"  \draw[cross] (box{ia}.west) -- ({x:.2f},{ya:.2f}) -- "
                rf"node[lbl, pos=0.5] {{{lb}}} ({x:.2f},{ym:.2f}) -- (0,{ym:.2f}) -- "
                rf"(s{ib}1.north);"
            )
        else:                                             # cycle closure, below on the right
            x, ym = LANE_WRAP_R, yb + DY * 0.5
            w(
                rf"  \draw[cross] (box{ia}.east) -- ({x:.2f},{ya:.2f}) -- "
                rf"node[lbl, pos=0.5] {{{lb}}} ({x:.2f},{ym:.2f}) -- (0,{ym:.2f}) -- "
                rf"(s{ib}1.south);"
            )
    w("")
    w(r"\end{tikzpicture}")
    return "\n".join(out), S, pairs


STANDALONE = r"""\documentclass[border=6pt]{standalone}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,fit}
\begin{document}
\input{fig_dfa.tex}
\end{document}
"""


def main():
    # parse arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="compile the preview with pdflatex")
    args = ap.parse_args()

    alpha = (0, 45, -45, 90)                     # RESTRICTED alphabet: 12 states
    tikz, S, pairs = emit_tikz(alpha)

    # write the fragment and the standalone wrapper
    (HERE / "fig_dfa.tex").write_text(tikz + "\n", encoding="utf-8")
    (HERE / "fig_dfa_standalone.tex").write_text(STANDALONE, encoding="utf-8")

    # print a summary
    print(f"states           : {len(S)}  {S}")
    print(f"cross arcs       : {len(pairs)}  {pairs}")
    print(f"run arcs         : {len(alpha) * (MAXRUN - 1)}")
    print("written          : fig_dfa.tex, fig_dfa_standalone.tex")

    # compile the optional preview
    if args.pdf:
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_dfa_standalone.tex"],
            cwd=HERE, capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(r.stdout[-3000:], file=sys.stderr)
            sys.exit("pdflatex failed")
        print("compiled         : fig_dfa_standalone.pdf")


if __name__ == "__main__":
    main()
