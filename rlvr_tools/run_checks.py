#!/usr/bin/env python3
"""Run all multilingual checks in order and print one summary line each.

Usage: <python> rlvr_tools/run_checks.py [--tasks all|a,b] [--n 5] [--langs de,fr] [--pytest]
  --tasks / --n are passed to the English identity check (default: all tasks, 5 items each).
  --langs restricts the cross-language check to the given language codes (default: all).
    The value is forwarded as given, so an explicitly empty --langs "" is rejected by the
    cross-language check instead of silently running unfiltered. On a successful filtered
    run the coverage and MISSING lines of the cross-language report are shown as well.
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


def build_steps(a) -> list[tuple[str, list[str]]]:
    """The check steps for parsed args `a`. --langs is forwarded whenever it was given,
    including an explicitly empty value (the child rejects it); only an absent --langs
    (None) leaves the cross-language check unfiltered."""
    steps = [
        ("lint", [str(T / "lint_i18n.py")]),
        ("templates", [str(T / "check_templates.py")]),
        (
            "cross-language",
            [str(T / "check_cross_language.py")] + (["--langs", a.langs] if a.langs is not None else []),
        ),
        ("english-identity", [str(T / "check_english_identity.py"), "--tasks", a.tasks, "--n", str(a.n)]),
    ]
    if a.pytest:
        steps.append(("pytest", ["-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]))
    return steps


def show_full_report(name: str, returncode: int, langs: str | None) -> bool:
    """Whether to print the report lines beyond the one-line summary: on any failure, and
    on a successful filtered cross-language run (its coverage/MISSING lines). Successful
    unfiltered runs keep the one-line summary only."""
    return returncode != 0 or (name == "cross-language" and langs is not None)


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
    failed = []
    for name, args in build_steps(a):
        r = subprocess.run(
            [sys.executable, *args], env=env, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8"
        )
        out = (r.stdout or "").strip().splitlines()
        print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {name}: {out[0] if out else ''}")
        if r.returncode != 0:
            failed.append(name)
        if show_full_report(name, r.returncode, a.langs):
            print("\n".join("      " + l for l in out[1:40]))
        if r.returncode != 0 and r.stderr.strip():
            print("      stderr: " + r.stderr.strip().splitlines()[-1])
    print("ALL PASS" if not failed else f"FAILED: {', '.join(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
