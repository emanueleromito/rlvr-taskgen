#!/usr/bin/env python3
"""Run all multilingual checks in order and print one summary line each.

Usage: <python> rlvr_tools/run_checks.py [--tasks all|a,b] [--n 5] [--langs de,fr] [--pytest]
  --tasks / --n are passed to the English identity check (default: all tasks, 5 items each).
  --langs restricts the cross-language check to the given language codes (default: all).
  --pytest also runs the upstream test suite.
Exit 1 if any check fails.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "rlvr_tools"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--langs", default=None, help="comma-separated language codes for the cross-language check")
    ap.add_argument("--pytest", action="store_true")
    a = ap.parse_args()
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "_local" / "stubs")]),
        PYTHONHASHSEED="0",
        PYTHONIOENCODING="utf-8",
    )
    steps = [
        ("lint", [str(T / "lint_i18n.py")]),
        ("templates", [str(T / "check_templates.py")]),
        ("cross-language", [str(T / "check_cross_language.py")] + (["--langs", a.langs] if a.langs else [])),
        ("english-identity", [str(T / "check_english_identity.py"), "--tasks", a.tasks, "--n", str(a.n)]),
    ]
    if a.pytest:
        steps.append(("pytest", ["-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]))
    failed = []
    for name, args in steps:
        r = subprocess.run(
            [sys.executable, *args], env=env, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8"
        )
        out = (r.stdout or "").strip().splitlines()
        print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {name}: {out[0] if out else ''}")
        if r.returncode != 0:
            failed.append(name)
            print("\n".join("      " + l for l in out[1:40]))
            if r.stderr.strip():
                print("      stderr: " + r.stderr.strip().splitlines()[-1])
    print("ALL PASS" if not failed else f"FAILED: {', '.join(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
