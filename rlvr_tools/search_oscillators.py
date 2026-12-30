"""Search for small Game of Life oscillators with our own simulator.

Method (no pattern from any wiki or list is used as input):
  1. Fill a small square with random cells (density drawn per soup) in the middle of a larger
     empty board, evolve it under the standard rules (B3/S23, dead outside the board).
  2. After the soup has settled, split what is left into groups of cells that are close to each
     other (cells at most g apart in both directions, tried for g = 1 .. `--gap`).
  3. Put each group alone on an empty board and simulate it. It counts as an oscillator only if
     it returns exactly to its starting cells, in the same place, after p steps (p <= --max-period),
     never dies and never leaves a bounding box of --max-box cells. The smallest such p is its period.
     Still lifes (p = 1) and anything that moves are dropped.
  4. Each oscillator is saved once, in the symmetry/phase with the smallest cell list. Its box is the
     union of the cells alive in any phase, so the saved grid always contains every phase.
  5. Every saved pattern is checked again from the saved cells alone (period and box).

Writes reasoning_gym/data/oscillators.json (or --out) and prints a summary and the SHA-256 of the
file content. Same --seed, same arguments, same file.

Usage (from the repo root):
  python rlvr_tools/search_oscillators.py --seed 42 [--soups 40000] [--out PATH]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

BOARD = 44  # side of the board a soup is evolved on
SETTLE_STEPS = 200
ISO_BOARD = 56  # board for the isolated check


def step(b: np.ndarray) -> np.ndarray:
    """One Life step, dead outside the array. b has shape (..., H, W) with 0/1 values (uint8)."""
    p = np.pad(b, [(0, 0)] * (b.ndim - 2) + [(1, 1), (1, 1)])
    h, w = b.shape[-2:]
    n = np.zeros_like(b)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            n += p[..., dy : dy + h, dx : dx + w]
    return ((n == 3) | ((b == 1) & (n == 2))).astype(np.uint8)


def groups(board: np.ndarray, gap: int):
    """Connected groups of live cells; two cells are linked when both coordinates differ by <= gap."""
    cells = [(int(y), int(x)) for y, x in np.argwhere(board)]
    seen = set()
    out = []
    cellset = set(cells)
    for c in cells:
        if c in seen:
            continue
        stack = [c]
        seen.add(c)
        comp = []
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for dy in range(-gap, gap + 1):
                for dx in range(-gap, gap + 1):
                    q = (y + dy, x + dx)
                    if q in cellset and q not in seen:
                        seen.add(q)
                        stack.append(q)
        out.append(comp)
    return out


def orbit(cells, max_period, max_box, check_composite=True):
    """Simulate cells alone. Return (period, [phase cell sets]) or None if not a fixed-place oscillator."""
    b = np.zeros((ISO_BOARD, ISO_BOARD), dtype=np.uint8)
    ys = [y for y, _ in cells]
    xs = [x for _, x in cells]
    oy = ISO_BOARD // 2 - (max(ys) + min(ys)) // 2
    ox = ISO_BOARD // 2 - (max(xs) + min(xs)) // 2
    for y, x in cells:
        b[y + oy, x + ox] = 1
    start = b.copy()
    phases = [frozenset((int(y), int(x)) for y, x in np.argwhere(b))]
    cur = b
    for t in range(1, max_period + 1):
        cur = step(cur)
        if not cur.any():
            return None
        phases.append(frozenset((int(y), int(x)) for y, x in np.argwhere(cur)))
        if np.array_equal(cur, start):
            allc = set().union(*phases[:-1])
            ay = [y for y, _ in allc]
            ax = [x for _, x in allc]
            if max(ay) - min(ay) + 1 > max_box or max(ax) - min(ax) + 1 > max_box:
                return None
            if ay and (min(ay) < 2 or max(ay) > ISO_BOARD - 3 or min(ax) < 2 or max(ax) > ISO_BOARD - 3):
                return None
            if check_composite and is_composite(allc, phases[0], max_period, max_box):
                return None
            return t, phases[:-1]
    return None


def components(cells):
    """8-connected pieces of a set of cells."""
    left = set(cells)
    out = []
    while left:
        start = next(iter(left))
        seen = {start}
        stack = [start]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (y + dy, x + dx)
                    if q in left and q not in seen:
                        seen.add(q)
                        stack.append(q)
        out.append(seen)
        left -= seen
    return out


def is_composite(union, phase0, max_period, max_box):
    """True when the cells ever alive split into separate pieces that each oscillate on their own."""
    comps = components(union)
    if len(comps) < 2:
        return False
    for comp in comps:
        mine = [c for c in phase0 if c in comp]
        if not mine or orbit(mine, max_period, max_box, check_composite=False) is None:
            return False
    return True


SYMS = [
    lambda y, x: (y, x),
    lambda y, x: (y, -x),
    lambda y, x: (-y, x),
    lambda y, x: (-y, -x),
    lambda y, x: (x, y),
    lambda y, x: (x, -y),
    lambda y, x: (-x, y),
    lambda y, x: (-x, -y),
]


def canonical(phases):
    """Smallest (box-normalised) cell list over all phases and the 8 symmetries; also the union box."""
    best = None
    for sym in SYMS:
        tp = [[sym(y, x) for y, x in ph] for ph in phases]
        allc = [c for ph in tp for c in ph]
        y0 = min(y for y, _ in allc)
        x0 = min(x for _, x in allc)
        h = max(y for y, _ in allc) - y0 + 1
        w = max(x for _, x in allc) - x0 + 1
        for ph in tp:
            key = tuple(sorted((y - y0, x - x0) for y, x in ph))
            cand = (key, h, w)
            if best is None or cand < best:
                best = cand
    return best


def grid_from(cells, h, w):
    g = [[0] * w for _ in range(h)]
    for y, x in cells:
        g[y][x] = 1
    return g


def verify(entry, max_period):
    """Re-check a saved pattern from its cells alone: exact period p in the saved box, no cell outside."""
    g = np.array(entry["cells"], dtype=np.uint8)
    h, w = g.shape
    pad = 3
    b = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    b[pad : pad + h, pad : pad + w] = g
    start = b.copy()
    cur = b
    union = b.copy()
    for t in range(1, max_period + 1):
        cur = step(cur)
        union |= cur
        if np.array_equal(cur, start):
            inside = union[pad : pad + h, pad : pad + w].sum() == union.sum()
            return t == entry["period"] and inside
    return False


def run_batch(task):
    """One batch of soups. Own RNG from (seed, batch index) so results do not depend on the worker count."""
    seed, index, nb, gap, max_period, max_box, board, smin, smax = task
    rng = np.random.default_rng([seed, index])
    side = int(rng.integers(smin, smax + 1))
    dens = rng.uniform(0.25, 0.55, size=(nb, 1, 1))
    soup = (rng.random((nb, side, side)) < dens).astype(np.uint8)
    b = np.zeros((nb, board, board), dtype=np.uint8)
    o = (board - side) // 2
    b[:, o : o + side, o : o + side] = soup
    for _ in range(SETTLE_STEPS):
        b = step(b)
    out = {}
    for k in range(nb):
        if not b[k].any():
            continue
        seen_groups = set()
        for g in range(1, gap + 1):
            for comp in groups(b[k], g):
                comp_key = frozenset(comp)
                if len(comp) < 3 or comp_key in seen_groups:
                    continue
                seen_groups.add(comp_key)
                res = orbit(comp, max_period, max_box)
                if res is None:
                    continue
                period, phases = res
                if period < 2:
                    continue
                key, h, w = canonical(phases)
                out[(period, h, w, key)] = True
    return list(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--soups", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--board", type=int, default=BOARD)
    ap.add_argument("--min-side", type=int, default=6)
    ap.add_argument("--max-side", type=int, default=16)
    ap.add_argument("--gap", type=int, default=3)
    ap.add_argument("--max-period", type=int, default=30)
    ap.add_argument("--max-box", type=int, default=22)
    ap.add_argument(
        "--out", default=str(Path(__file__).resolve().parent.parent / "reasoning_gym" / "data" / "oscillators.json")
    )
    args = ap.parse_args()

    tasks = []
    left = args.soups
    i = 0
    while left > 0:
        nb = min(args.batch, left)
        tasks.append(
            (args.seed, i, nb, args.gap, args.max_period, args.max_box, args.board, args.min_side, args.max_side)
        )
        left -= nb
        i += 1
    if args.workers > 1:
        import multiprocessing as mp

        with mp.Pool(args.workers) as pool:
            results = pool.map(run_batch, tasks, chunksize=1)
    else:
        results = [run_batch(t) for t in tasks]
    found = {}
    for r in results:
        for ident in r:
            found[ident] = True
    done = args.soups

    entries = []
    for period, h, w, key in sorted(found):
        entries.append({"period": period, "size_y": h, "size_x": w, "cells": grid_from(key, h, w)})
    # sort: period, area, cell count, then cells for a stable order
    entries.sort(key=lambda e: (e["period"], e["size_y"] * e["size_x"], sum(map(sum, e["cells"])), e["cells"]))
    bad = [e for e in entries if not verify(e, args.max_period)]
    if bad:
        print(f"VERIFY FAILED for {len(bad)} patterns", file=sys.stderr)
        sys.exit(1)
    for i, e in enumerate(entries):
        e["id"] = f"p{e['period']}-{e['size_y']}x{e['size_x']}-{i:03d}"
    payload = {
        "_meta": {
            "generator": "rlvr_tools/search_oscillators.py",
            "seed": args.seed,
            "soups": args.soups,
            "gap": args.gap,
            "board": args.board,
            "soup_side": [args.min_side, args.max_side],
            "max_period": args.max_period,
            "max_box": args.max_box,
            "rule": "B3/S23, dead outside the board",
        },
        "patterns": entries,
    }
    text = json.dumps(payload, indent=1, sort_keys=True) + "\n"
    Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    by_period = {}
    for e in entries:
        by_period.setdefault(e["period"], []).append(e)
    print(f"soups={done} patterns={len(entries)} all_verified=True")
    for p in sorted(by_period):
        sizes = sorted((e["size_y"], e["size_x"]) for e in by_period[p])
        print(f"period {p}: {len(by_period[p])} patterns, smallest box {sizes[0]}, largest box {sizes[-1]}")
    print(f"sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
