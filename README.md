# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/joylouise/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/joylouise/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun bounty "Build the best nonogram solver, 2 December 2026". `main.ts` reads the ten puzzles in `/input` (`i001`…`i010`, each a `puzzle.txt` with row and column clues) and writes a `solution.txt` grid of `#`/`.` per puzzle to `/output`.

The solver is exact-first: block-DP line solving with queue-driven constraint propagation, then probing with consensus (try each unknown cell both ways; fix what both branches force), then depth-first search with probing at every node — all budgeted in line-solve counts, never wall-clock, so runs are byte-for-byte deterministic. Puzzles that resist exact search fall back to a line-sweep descent plus simulated annealing over an exact min-flip cost, so every puzzle always gets a well-formed answer.

## Run it

```sh
node main.ts   # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the paths
```

Node 22, standard library only.

---

<sub>Entered on [make.fun](https://make.fun/?ref=fvtffejh&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
