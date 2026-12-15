#!/usr/bin/env python3
"""Contract 1: in English the fork produces exactly what pinned upstream produces.

Dumps items from the fork and from the pinned upstream copy (default
`_local/upstream/reasoning-gym`, must be at the fork's start commit) with the same seed,
then compares them line by line. Errors on both sides with the same message count as equal
(e.g. `zebra_puzzles` without pycosat). Upstream is dumped twice: tasks whose upstream
output differs between two runs of the same seed (e.g. `codeio`) are reported as UNSTABLE
and not counted as failures.

With --explicit-en the fork side is generated with language="en" passed explicitly, which
checks that converted tasks treat the explicit option like the default.

Usage: <python> rlvr_tools/check_english_identity.py [--tasks all|a,b] [--n 10] [--seed 42]
       [--upstream PATH] [--stubs _local/stubs] [--explicit-en] [--config JSON] [--out DIR]
--config: extra config fields (JSON object) passed to both sides, e.g. '{"format_style": "natural"}'.
Writes dumps and the report under --out (default _local/out/identity/; give each parallel run its own). Exit 1 on any difference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dump(pkg_root: Path, stubs: Path, out: Path, a, language: str | None) -> None:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(pkg_root), str(stubs)]),
               PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, str(ROOT / "rlvr_tools" / "dump_items.py"), "--out", str(out),
           "--tasks", a.tasks, "--n", str(a.n), "--seed", str(a.seed), "--timeout", str(a.timeout), "--config", a.config]
    if language:
        cmd += ["--language", language]
    # run from a neutral directory so the cwd can't shadow the package under test
    r = subprocess.run(cmd, env=env, cwd=str(out.parent), capture_output=True, text=True, encoding="utf-8")
    sys.stdout.write(f"[{pkg_root.name}] {r.stdout}")
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise SystemExit(f"dump failed for {pkg_root}")


def load(path: Path) -> dict[tuple, str]:
    recs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        recs[(d["task"], d.get("idx", -1))] = line
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--upstream", default=str(ROOT / "_local" / "upstream" / "reasoning-gym"))
    ap.add_argument("--stubs", default=str(ROOT / "_local" / "stubs"))
    ap.add_argument("--explicit-en", action="store_true")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--out", default=str(ROOT / "_local" / "out" / "identity"))
    a = ap.parse_args()

    outdir = Path(a.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    up_out, up2_out, fork_out = outdir / "upstream.jsonl", outdir / "upstream_2.jsonl", outdir / "fork.jsonl"
    dump(Path(a.upstream), Path(a.stubs), up_out, a, None)
    dump(Path(a.upstream), Path(a.stubs), up2_out, a, None)
    dump(ROOT, Path(a.stubs), fork_out, a, "en" if a.explicit_en else None)

    up, up2, fk = load(up_out), load(up2_out), load(fork_out)
    unstable = sorted({k[0] for k in set(up) | set(up2) if up.get(k) != up2.get(k)})
    diffs = []
    for key in sorted(set(up) | set(fk), key=lambda k: (k[0], k[1])):
        if key[0] not in unstable and up.get(key) != fk.get(key):
            diffs.append(key)
    tasks_diff = sorted({k[0] for k in diffs})
    report = [f"compared={len(set(up) | set(fk))} differing={len(diffs)} tasks_differing={len(tasks_diff)} "
              f"unstable_upstream={len(unstable)}"]
    report += [f"UNSTABLE {t} (upstream output changes between runs; not checked)" for t in unstable]
    for t in tasks_diff:
        ks = [k for k in diffs if k[0] == t]
        k = ks[0]
        report.append(f"DIFF {t}: {len(ks)} item(s); first idx={k[1]}")
        report.append(f"  upstream: {(up.get(k) or '<missing>')[:300]}")
        report.append(f"  fork:     {(fk.get(k) or '<missing>')[:300]}")
    text = "\n".join(report) + "\n"
    (outdir / "report.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    print(f"sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}  report.txt")
    print("PASS" if not diffs else "FAIL")
    return 0 if not diffs else 1


if __name__ == "__main__":
    raise SystemExit(main())
