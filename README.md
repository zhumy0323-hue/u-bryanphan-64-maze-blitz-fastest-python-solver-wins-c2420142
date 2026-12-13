# 64-Maze Blitz: Fastest Python Solver Wins

[![make.fun · u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)
[![rank](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/zhumy0323-hue/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/rank.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)
[![reward](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/zhumy0323-hue/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/reward.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)

An exact shortest-path solver for batches of up to 64 grid mazes (each up to
120×120), in pure Python 3 standard library. For every maze it prints the
minimum number of 4-directional steps from `S` to `E`, or `-1` when `E` is
unreachable.

## Approach

A hybrid breadth-first search that picks its representation by frontier
width, so neither extreme of maze shape can hurt it:

- **Wide frontier (open / random mazes): bitset BFS.** The whole
  wall-padded grid lives in one Python big integer; one BFS level is four
  shifts and an `and` against the unvisited mask, all at C speed. Cost per
  level is independent of frontier width, so a fully open 120×120 maze
  finishes in ~238 cheap levels instead of ~14,400 Python-level cell visits.
- **Narrow frontier (snake corridors, perfect mazes): queue BFS.** When the
  frontier stays at most 8 cells wide, the search converts the visited mask
  to a `bytearray` (byte-table expansion) and continues with a plain queue
  whose cost follows explored cells, not path length — a 7,258-step snake
  costs one small loop iteration per cell instead of 7,258 big-integer
  levels.
- **Switching back.** If the queue frontier widens again (a corridor opening
  into a room), the visited array and frontier fold back into integers via
  `translate` + `int(..., 2)` and bitset BFS resumes, with hysteresis so the
  phases cannot bounce.

Parsing is a single `bytes.split()`; rows become the free-cell bitmask via a
`bytes.translate` table and `int(bits, 2)`, both C-speed. Geometry (width,
masks, border rows) is cached per maze size across the batch.

Local timings for full 64-maze batches of 120×120 (including interpreter
start and parsing): open ≈ 90 ms, random walls ≈ 85–92 ms, perfect mazes
≈ 161 ms, worst-case snakes ≈ 274 ms — all well under the 0.75 s limit.
Correctness was checked against a brute-force BFS on 600+ random mazes plus
snake, perfect-maze, corridor-into-room, and unreachable cases.

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.txt     # solve one file to stdout
python3 main.py in.txt out.txt
cat in.txt | python3 main.py   # stdin -> stdout when /input is absent
```

Input format: first line `T` (1–64 mazes); each maze is `R C` followed by
`R` rows of `C` characters from `.`, `#`, `S`, `E`. Output is one answer
line per maze.
