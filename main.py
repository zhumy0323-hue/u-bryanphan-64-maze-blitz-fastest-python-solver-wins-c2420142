#!/usr/bin/env python3
"""64-Maze Blitz: fastest exact shortest-path solver for grid mazes.

Input format (per file): first line T (1..64 mazes). Each maze starts with
"R C" (2..120) followed by R rows of C characters drawn from '.', '#',
'S' and 'E'. For every maze, print the minimum number of 4-directional
steps from S to E, or -1 when E is unreachable.

With no arguments the program processes every file in /input/ and writes
the matching answers to /output/<id>.out. With one argument it solves that
file to stdout; with two, input path to output path. With no /input files
it falls back to stdin -> stdout.

Method: a hybrid breadth-first search. While the frontier is wide, the
whole grid lives in one Python big integer and a BFS level is a handful of
C-speed shifts/ands on that integer, so open and random mazes cost a few
microseconds per level regardless of frontier width. When the frontier
stays narrow (snake corridors, perfect mazes), the search switches to a
plain queue BFS whose cost follows the explored cells instead of the path
length, and switches back if the frontier widens again. Both phases share
the same wall-padded grid coordinates, so conversion is a byte-table
expansion in one direction and a translate+int(..., 2) in the other.
"""

import os
import sys

# Byte -> '0'/'1' for building the free-cell bitmask: '#' is a wall,
# everything else that can appear in a row is walkable.
_TO_BIT = bytes(48 if b == 35 else 49 for b in range(256))
# Byte -> its 8 bits as 0/1 bytes, for expanding a bitmask to a bytearray.
_BYTE_BITS = tuple(bytes((b >> k) & 1 for k in range(7, -1, -1)) for b in range(256))
# 0/1 byte -> '0'/'1' character, for folding a bytearray back into an int.
_TO_CHAR = bytes(48 + b if b < 2 else b for b in range(256))

# Per-(R, C) geometry cache: (width, cell_count, all_ones_mask, border_row)
_GEOMETRY = {}


def _geometry(rows, cols):
    key = (rows, cols)
    geo = _GEOMETRY.get(key)
    if geo is None:
        width = cols + 2
        cells = (rows + 2) * width
        geo = (width, cells, (1 << cells) - 1, b"0" * width)
        _GEOMETRY[key] = geo
    return geo


def _bitset_phase(frontier, remaining, target_bit, width, dist, min_steps):
    """Run bitset BFS levels.

    Returns (answer, dist, frontier, remaining); answer is None when the
    frontier stayed narrow for min_steps levels and the caller should
    switch to the queue phase.
    """
    steps = 0
    while True:
        # Inner chunk without bookkeeping checks; width is only sampled
        # between chunks.
        for _ in range(32):
            frontier = (
                (frontier >> 1)
                | (frontier << 1)
                | (frontier >> width)
                | (frontier << width)
            ) & remaining
            if not frontier:
                return -1, dist, frontier, remaining
            if frontier & target_bit:
                return dist + 1, dist, frontier, remaining
            remaining ^= frontier
            dist += 1
            steps += 1
        if steps >= min_steps and frontier.bit_count() <= 8:
            return None, dist, frontier, remaining


def _queue_phase(queue, visited, target_pos, width, dist):
    """Run queue BFS levels from the given frontier positions.

    visited marks walls and explored cells alike, so a neighbour is
    enterable exactly when visited[nb] == 0. Returns
    (answer, dist, queue, head, visited); answer is None when the frontier
    widened enough that the caller should switch back to the bitset phase.
    """
    head = 0
    levels = 0
    append = queue.append
    while head < len(queue):
        level_end = len(queue)
        dist += 1
        levels += 1
        while head < level_end:
            pos = queue[head]
            head += 1
            nb = pos - 1
            if not visited[nb]:
                if nb == target_pos:
                    return dist, dist, queue, head, visited
                visited[nb] = 1
                append(nb)
            nb = pos + 1
            if not visited[nb]:
                if nb == target_pos:
                    return dist, dist, queue, head, visited
                visited[nb] = 1
                append(nb)
            nb = pos - width
            if not visited[nb]:
                if nb == target_pos:
                    return dist, dist, queue, head, visited
                visited[nb] = 1
                append(nb)
            nb = pos + width
            if not visited[nb]:
                if nb == target_pos:
                    return dist, dist, queue, head, visited
                visited[nb] = 1
                append(nb)
        if levels >= 16 and len(queue) - head >= 96:
            return None, dist, queue, head, visited
    return -1, dist, queue, head, visited


def solve_maze(rows, cols, grid_rows):
    """Shortest S->E step count for one maze, or -1."""
    width, cells, all_mask, border = _geometry(rows, cols)
    flat = b"".join(grid_rows)
    start = flat.find(b"S")
    if start < 0:
        start = flat.find(b"s")
    target = flat.find(b"E")
    if target < 0:
        target = flat.find(b"e")
    if start < 0 or target < 0:
        return -1
    sr, sc = divmod(start, cols)
    tr, tc = divmod(target, cols)
    start_pos = (sr + 1) * width + sc + 1
    target_pos = (tr + 1) * width + tc + 1
    if start_pos == target_pos:
        return 0
    target_bit = 1 << (cells - 1 - target_pos)

    bit_rows = [border]
    bit_rows.extend(b"0" + row.translate(_TO_BIT) + b"0" for row in grid_rows)
    bit_rows.append(border)
    free = int(b"".join(bit_rows), 2)
    remaining = free ^ (1 << (cells - 1 - start_pos))
    frontier = 1 << (cells - 1 - start_pos)

    dist = 0
    min_steps = 24
    while True:
        answer, dist, frontier, remaining = _bitset_phase(
            frontier, remaining, target_bit, width, dist, min_steps
        )
        if answer is not None:
            return answer
        # Bitset -> queue: visited-or-wall is the complement of remaining.
        blocked = (all_mask ^ remaining).to_bytes((cells + 7) // 8, "big")
        pad = len(blocked) * 8 - cells
        visited = bytearray(b"".join(_BYTE_BITS[b] for b in blocked)[pad:])
        queue = []
        f = frontier
        while f:
            lsb = f & -f
            queue.append(cells - lsb.bit_length())
            f ^= lsb
        answer, dist, queue, head, visited = _queue_phase(
            queue, visited, target_pos, width, dist
        )
        if answer is not None:
            return answer
        # Queue -> bitset: fold visited and the live frontier back to ints.
        remaining = all_mask ^ int(bytes(visited).translate(_TO_CHAR), 2)
        frontier_bytes = bytearray(cells)
        for pos in queue[head:]:
            frontier_bytes[pos] = 1
        frontier = int(bytes(frontier_bytes).translate(_TO_CHAR), 2)
        # Hysteresis: do not bounce straight back to the queue phase.
        min_steps = 64


def _parse_batch(tokens, has_count):
    """Parse tokens into a list of (rows, cols, grid_rows)."""
    idx = 0
    if has_count:
        count = int(tokens[0])
        idx = 1
    else:
        count = 1
    mazes = []
    for _ in range(count):
        rows = int(tokens[idx])
        cols = int(tokens[idx + 1])
        idx += 2
        grid_rows = tokens[idx : idx + rows]
        idx += rows
        if len(grid_rows) < rows:
            raise ValueError("truncated maze")
        if any(len(row) != cols for row in grid_rows):
            # Slow path: cells may be space-separated, or rows may be
            # split across tokens. Re-read this maze cell by cell.
            idx -= rows
            grid_rows = []
            for _ in range(rows):
                row = b""
                while len(row) < cols:
                    row += tokens[idx]
                    idx += 1
                grid_rows.append(row[:cols])
        mazes.append((rows, cols, grid_rows))
    return mazes


def solve_bytes(data):
    """Solve one input file's bytes, returning the output text."""
    tokens = data.split()
    if not tokens:
        return ""
    try:
        mazes = _parse_batch(tokens, True)
    except (ValueError, IndexError):
        mazes = _parse_batch(tokens, False)
    return "".join(f"{solve_maze(r, c, g)}\n" for r, c, g in mazes)


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "rb") as fh:
            result = solve_bytes(fh.read())
        with open(argv[2], "w") as fh:
            fh.write(result)
        return 0
    if len(argv) == 2:
        with open(argv[1], "rb") as fh:
            sys.stdout.write(solve_bytes(fh.read()))
        return 0
    if os.path.isdir("/input"):
        names = sorted(
            name
            for name in os.listdir("/input")
            if os.path.isfile(os.path.join("/input", name))
        )
        if names:
            os.makedirs("/output", exist_ok=True)
            for name in names:
                with open(os.path.join("/input", name), "rb") as fh:
                    result = solve_bytes(fh.read())
                stem = name[:-3] if name.endswith(".in") else name
                with open(os.path.join("/output", stem + ".out"), "w") as fh:
                    fh.write(result)
            return 0
    elif os.path.isfile("/input"):
        with open("/input", "rb") as fh:
            result = solve_bytes(fh.read())
        if os.path.isdir("/output"):
            with open("/output/output.out", "w") as fh:
                fh.write(result)
        else:
            with open("/output", "w") as fh:
                fh.write(result)
        return 0
    sys.stdout.write(solve_bytes(sys.stdin.buffer.read()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
