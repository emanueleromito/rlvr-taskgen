#!/usr/bin/env python3
"""Dump generated items of registered tasks to JSONL, one line per item.

Imports `reasoning_gym` from whatever is on PYTHONPATH, so the same script can dump the
fork or the pinned upstream copy (check_english_identity.py does both).

Each task runs in a worker process with a timeout; a task that fails or times out gets one
line with an "error" field instead of items. Run with PYTHONHASHSEED=0 so set ordering in
metadata is stable.

Usage: <python> rlvr_tools/dump_items.py --out FILE [--tasks all|a,b] [--n 10] [--seed 42]
                                         [--language xx] [--config JSON]
                                         [--timeout 60] [--workers 4]
--config: extra config fields as a JSON object, e.g. '{"format_style": "natural"}'.
Prints the number of tasks, items, errors and the SHA-256 of the output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path


def to_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=repr)


def dump_task(name: str, n: int, seed: int, language: str | None, config: dict) -> list[str]:
    import reasoning_gym

    kwargs = {**config, "seed": seed, "size": n}
    if language is not None:
        kwargs["language"] = language
    ds = reasoning_gym.create_dataset(name, **kwargs)
    lines = []
    for i in range(n):
        item = ds[i]
        rec = {
            "task": name,
            "idx": i,
            "question": item["question"],
            "answer": item["answer"],
            "metadata": item.get("metadata"),
        }
        lines.append(to_json(rec))
    return lines


def task_names(spec: str) -> list[str]:
    if spec != "all":
        return [t.strip() for t in spec.split(",") if t.strip()]
    import reasoning_gym  # noqa: F401  (registers tasks)
    from reasoning_gym.factory import DATASETS

    return sorted(DATASETS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--language", default=None)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    names = task_names(a.tasks)
    out_lines: dict[str, list[str]] = {}
    with mp.Pool(a.workers) as pool:
        jobs = {t: pool.apply_async(dump_task, (t, a.n, a.seed, a.language, json.loads(a.config))) for t in names}
        for t, job in jobs.items():
            try:
                out_lines[t] = job.get(timeout=a.timeout)
            except mp.TimeoutError:
                out_lines[t] = [to_json({"task": t, "error": "timeout"})]
            except Exception as e:  # noqa: BLE001
                out_lines[t] = [to_json({"task": t, "error": f"{type(e).__name__}: {e}"})]
        pool.terminate()

    text = "".join(line + "\n" for t in sorted(out_lines) for line in out_lines[t])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8", newline="\n")
    errors = sum(1 for t in out_lines if '"error"' in out_lines[t][0][:200] and len(out_lines[t]) == 1)
    items = sum(len(v) for v in out_lines.values()) - errors
    import reasoning_gym

    print(f"tasks={len(names)} items={items} task_errors={errors} package={Path(reasoning_gym.__file__).parent}")
    print(f"sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}  {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
