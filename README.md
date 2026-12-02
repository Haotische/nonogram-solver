# Nonogram solver — entry v2 for make.fun `nonogram-solver-01-run-20261202`

One program, `main.ts` (Node 22, no dependencies), answers every instance of a
set: it reads `<id>/puzzle.txt` under `MAKEFUN_INPUT_DIR` (default `/input`) —
`"<width> <height>"`, then the row clues top to bottom, then the column clues
left to right, an empty line's clue written `0` — and writes
`<id>/solution.txt` under `MAKEFUN_OUTPUT_DIR` (default `/output`): one line
per row of `#` (filled) and `.` (empty), creating each instance directory
itself.

## Approach

Puzzles are processed smallest first, each inside a wall slice proportional
to its area so no single puzzle can starve the rest. Per puzzle:

1. **Row-sequential search.** Rows are generated top to bottom under their
   own clue automata. Every column carries an automaton state (blocks closed,
   open run length) plus a precomputed table of whether that state can still
   complete its clue in the rows remaining, so a cell that would strand a
   column is never placed. Tried on the puzzle and on its vertical flip,
   which walks a genuinely different tree.
2. **Probing depth-first search.** An exact per-line placement DP
   (forward/backward automaton over the clue blocks) yields every cell a line
   can still take; row/column propagation runs it to a fixed point. Probing
   then tries every unknown cell both ways: a value whose trial contradicts
   is ruled out, and cells both trials settle alike are set by consensus.
   Whatever remains is settled by depth-first search with probing at every
   node, branching on a cell of the most constrained line.

Big puzzles (area ≥ 3000, the 60–70 tier) take a different pipeline: a quick
row-sequential dive (800k counted steps), then **line-snap local search** —
two seeded chains that minimize the sum over all lines of the exact DP
distance (minimum flips to make that line satisfy its clue), moving by
resampling a violated line's pattern from its automaton distribution
weighted toward the current bits and accepting by the exact energy delta —
then the probing search with whatever counted budget remains.

All work limits are counted (generation steps, line solves, snap moves),
never read from the clock; the wall clock is consulted only as a brake
(52 s of the 60 s set budget) so a slow machine still finishes in time. Two
executions write the same bytes (verified locally and by the kit's L1
regrade). An instance the searches cannot finish is answered with an
all-empty grid — a valid-format answer worth no points, the same fallback
the house baseline uses.

## Measured results (kit's official scorer, practice set)

| | score |
| --- | --- |
| This entry | **600,000** |
| House baseline (line-guess 1.0.0) | 200,000 |

Per instance: i001–i006 solved (the 15–25, 20–30 and 40–50 tiers, 22×17 up
to 49×40); i007–i010 (the 60–70 tier at ~0.5 density) not solved. Their line
clues are so loose that propagation fixes almost nothing, and every attack
tried across two optimization rounds — row generation, probing DFS,
component decomposition (the constraint graph is one giant component),
belief propagation with decimation, greedy/beam construction, cell
annealing, consensus of independent local-search chains, k-nearest-pattern
candidate families with masked DFS, and memetic recombination — failed to
produce a valid grid; the best partial progress is the snap search's
~130 total DP distance after 150 s on i007 (in-budget runs reach ~160–200).
Full set runtime at the shipped budgets: 27.9 s / 27.7 s for the official
scorer's two executions (46% of the 60 s wall budget), inside the
60 s / 1 CPU / 512 MB limits.
