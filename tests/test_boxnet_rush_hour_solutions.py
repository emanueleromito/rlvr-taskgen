"""A correct answer scores 1.0 for `boxnet` and `rush_hour`, which keep no gold answer in metadata.

Each test builds a solution with a small solver written here (not the task's code) from what the
model sees: the board in the question for Rush Hour, the grid in the metadata for Boxnet.
"""

import json
import re
from collections import deque

import pytest

import reasoning_gym
from reasoning_gym.games.boxnet import BoxnetConfig, BoxnetDataset
from reasoning_gym.games.rush_hour import RushHourConfig, RushHourDataset

# ---- Rush Hour ----


def _board_from_question(question: str) -> list[str]:
    rows = [ln for ln in question.splitlines() if re.fullmatch(r"[A-Zx.]{6}", ln)]
    assert len(rows) == 6, question
    return rows


def _rush_hour_solve(rows: list[str]):
    """Fewest moves (a slide of any length is one move) as a list of (letter, signed steps), or None."""
    cells = {}  # letter -> list of (r, c)
    walls = set()
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch == "x":
                walls.add((r, c))
            elif ch != ".":
                cells.setdefault(ch, []).append((r, c))
    letters = sorted(cells)
    horizontal = {ch: cells[ch][0][0] == cells[ch][1][0] for ch in letters}
    # a piece is (fixed row or column, first cell index along its axis, length)
    start = tuple(
        (
            cells[ch][0][0] if horizontal[ch] else cells[ch][0][1],
            min(p[1] if horizontal[ch] else p[0] for p in cells[ch]),
        )
        for ch in letters
    )
    length = {ch: len(cells[ch]) for ch in letters}

    def occupied(state, skip):
        occ = set(walls)
        for k, ch in enumerate(letters):
            if k == skip:
                continue
            line, first = state[k]
            for d in range(length[ch]):
                occ.add((line, first + d) if horizontal[ch] else (first + d, line))
        return occ

    def goal(state):
        line, first = state[letters.index("A")]
        return horizontal["A"] and line == 2 and first == 4

    prev = {start: None}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        if goal(state):
            moves = []
            while prev[state] is not None:
                state, mv = prev[state][0], prev[state][1]
                moves.append(mv)
            return moves[::-1]
        for k, ch in enumerate(letters):
            line, first = state[k]
            occ = occupied(state, k)
            for sign in (1, -1):
                steps = 0
                pos = first
                while True:
                    nxt = pos + sign if sign == 1 else pos - 1
                    far = nxt + length[ch] - 1
                    if nxt < 0 or far > 5:
                        break
                    new_cells = [nxt + d for d in range(length[ch])]
                    if any(((line, x) if horizontal[ch] else (x, line)) in occ for x in new_cells):
                        break
                    pos = nxt
                    steps += 1
                    new_state = state[:k] + ((line, pos),) + state[k + 1 :]
                    if new_state not in prev:
                        prev[new_state] = (state, (ch, sign * steps))
                        queue.append(new_state)
    return None


def _fmt(moves) -> str:
    return " ".join(f"{ch}{'+' if n > 0 else '-'}{abs(n)}" for ch, n in moves)


@pytest.fixture(scope="module")
def rush_items():
    ds = RushHourDataset(RushHourConfig(min_moves=1, max_moves=6, size=25, seed=42))
    return ds, [ds[i] for i in range(25)]


def test_rush_hour_correct_solution_scores_one(rush_items):
    ds, items = rush_items
    for item in items:
        moves = _rush_hour_solve(_board_from_question(item["question"]))
        assert moves is not None
        # the solver's optimum agrees with the data file's minimum
        assert len(moves) == item["metadata"]["min_moves"]
        assert ds.score_answer(_fmt(moves), item) == 1.0


def test_rush_hour_wrong_or_incomplete_scores_low(rush_items):
    ds, items = rush_items
    checked = 0
    for item in items:
        moves = _rush_hour_solve(_board_from_question(item["question"]))
        if len(moves) < 2:
            continue
        checked += 1
        assert ds.score_answer(_fmt(moves[:-1]), item) < 1.0  # incomplete
        assert ds.score_answer(_fmt(moves[::-1]), item) < 1.0  # a legal-looking but wrong order
        ch, n = moves[0]
        assert ds.score_answer(_fmt([(ch, n * 7)] + moves[1:]), item) < 1.0  # first slide overshoots
        assert ds.score_answer("", item) == 0.0
        assert ds.score_answer(None, item) == 0.0
    assert checked >= 5


def test_rush_hour_longer_valid_solution_still_scores_one(rush_items):
    ds, items = rush_items
    item = items[0]
    moves = _rush_hour_solve(_board_from_question(item["question"]))
    ch, n = moves[0]
    # do the first slide in two parts: still a legal solution
    split = [(ch, n // abs(n))] * abs(n) + moves[1:]
    assert ds.score_answer(_fmt(split), item) == 1.0


# ---- Boxnet ----


def _boxnet_plan(state: dict) -> list[dict]:
    """One action per step: walk each box (row first, then column) to its target and match it."""
    pos = {k: list(v) for k, v in state.items()}
    steps = []
    for key in list(pos):
        for item in list(pos[key]):
            if not item.startswith("box_"):
                continue
            colour = item[4:]
            here = tuple(map(float, key.split("_")))
            there = next(tuple(map(float, k.split("_"))) for k, v in state.items() if f"target_{colour}" in v)
            while here != there:
                if here[0] != there[0]:
                    nxt = (here[0] + (1 if there[0] > here[0] else -1), here[1])
                else:
                    nxt = (here[0], here[1] + (1 if there[1] > here[1] else -1))
                steps.append({f"Agent[{here[0]}, {here[1]}]": f"move({item}, square[{nxt[0]}, {nxt[1]}])"})
                here = nxt
            steps.append({f"Agent[{here[0]}, {here[1]}]": f"move({item}, target_{colour})"})
    return steps


@pytest.fixture(scope="module")
def boxnet_items():
    ds = BoxnetDataset(BoxnetConfig(min_row_num=1, max_row_num=4, min_column_num=2, max_column_num=4, size=30, seed=42))
    return ds, [ds[i] for i in range(30)]


def test_boxnet_correct_plan_scores_one(boxnet_items):
    ds, items = boxnet_items
    for item in items:
        plan = _boxnet_plan(item["metadata"]["initial_state"])
        assert ds.score_answer(json.dumps(plan), item) == 1.0


def test_boxnet_wrong_or_incomplete_plan_scores_low(boxnet_items):
    ds, items = boxnet_items
    checked = 0
    for item in items:
        plan = _boxnet_plan(item["metadata"]["initial_state"])
        # the last step of the plan is the last box's match: dropping it leaves one box
        assert ds.score_answer(json.dumps(plan[:-1]), item) < 1.0
        assert ds.score_answer(json.dumps(plan[: len(plan) // 2]), item) < 1.0
        assert ds.score_answer("[]", item) == 0.05  # nothing done: the floor
        assert ds.score_answer("not json", item) == 0.0
        assert ds.score_answer(None, item) == 0.0
        # all the walking and none of the matching leaves every box in place
        walk = [s for s in plan if "target_" not in next(iter(s.values()))]
        assert ds.score_answer(json.dumps(walk), item) == 0.05
        checked += 1
    assert checked == 30


def test_boxnet_partial_credit_is_the_share_of_boxes_matched(boxnet_items):
    ds, items = boxnet_items
    item = next(i for i in items if len(_boxnet_plan(i["metadata"]["initial_state"])) >= 3)
    plan = _boxnet_plan(item["metadata"]["initial_state"])
    boxes = sum(1 for v in item["metadata"]["initial_state"].values() for x in v if x.startswith("box_"))
    first_match = next(i for i, s in enumerate(plan) if "target_" in next(iter(s.values())))
    score = ds.score_answer(json.dumps(plan[: first_match + 1]), item)
    assert score == pytest.approx(max(0.05, 1 / boxes))
    assert score < 1.0
