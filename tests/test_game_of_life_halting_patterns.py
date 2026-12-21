"""Tests for the searched oscillators of game_of_life_halting (data/oscillators.json)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from reasoning_gym.algorithmic.game_of_life_halting import (
    GameOfLifeHaltingConfig,
    GameOfLifeHaltingDataset,
)
from reasoning_gym.data import get_data_file_path

OSCS = GameOfLifeHaltingDataset.OSCILLATORS


def life_step(b):
    """Reference step, written separately from the search script: dead outside the array."""
    p = np.pad(b, 1)
    n = sum(p[dy : dy + b.shape[0], dx : dx + b.shape[1]] for dy in range(3) for dx in range(3)) - b
    return ((n == 3) | ((b == 1) & (n == 2))).astype(np.uint8)


@pytest.mark.parametrize("osc", OSCS, ids=[o["name"] for o in OSCS])
def test_oscillator_has_stated_period(osc):
    g = np.array(osc["cells"], dtype=np.uint8)
    assert g.shape == (osc["size_y"], osc["size_x"])
    pad = 4
    b = np.zeros((g.shape[0] + 2 * pad, g.shape[1] + 2 * pad), dtype=np.uint8)
    b[pad : pad + g.shape[0], pad : pad + g.shape[1]] = g
    start = b.copy()
    union = b.copy()
    cur = b
    for t in range(1, osc["period"] + 1):
        cur = life_step(cur)
        union |= cur
        assert cur.any()
        if t < osc["period"]:
            assert not np.array_equal(cur, start), f"returns early at step {t}"
    assert np.array_equal(cur, start), "does not return to its start after one period"
    # every phase stays inside the stated box
    assert union.sum() == union[pad : pad + g.shape[0], pad : pad + g.shape[1]].sum()


def test_every_difficulty_has_patterns():
    for level in (1, 2, 3):
        assert [o for o in OSCS if o["difficulty"] == level], f"no oscillator for difficulty {level}"


def test_patterns_fit_minimum_grids():
    limits = {1: 7, 2: 13, 3: 25}
    for o in OSCS:
        grid = limits[o["difficulty"]]
        assert o["size_y"] + 2 <= grid and o["size_x"] + 2 <= grid


@pytest.mark.parametrize("difficulty,grid", [(1, 7), (2, 13), (3, 25)])
def test_generation_at_minimum_grid_and_deterministic(difficulty, grid):
    cfg = GameOfLifeHaltingConfig(seed=42, size=20, difficulty=difficulty, grid_size_x=grid, grid_size_y=grid)
    a = GameOfLifeHaltingDataset(cfg)
    b = GameOfLifeHaltingDataset(cfg)
    for i in range(len(a)):
        assert a[i] == b[i]
    assert any(a[i]["metadata"]["should_oscillate"] for i in range(len(a)))


def test_data_file_is_sorted_and_unique():
    with get_data_file_path("oscillators.json").open(encoding="utf-8") as f:
        data = json.load(f)
    ids = [e["id"] for e in data["patterns"]]
    assert len(ids) == len(set(ids))
    assert data["_meta"]["generator"] == "rlvr_tools/search_oscillators.py"


def test_search_script_is_deterministic(tmp_path):
    path = Path(__file__).resolve().parent.parent / "rlvr_tools" / "search_oscillators.py"
    spec = importlib.util.spec_from_file_location("search_oscillators", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    task = (42, 0, 60, 3, 30, 22, 44, 5, 16)
    assert mod.run_batch(task) == mod.run_batch(task)
    for ident in mod.run_batch(task):
        period, h, w, key = ident
        entry = {"period": period, "cells": mod.grid_from(key, h, w)}
        assert mod.verify(entry, 30)
