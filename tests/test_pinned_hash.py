"""Tasks whose upstream code iterates over sets of strings give the same items under any PYTHONHASHSEED,
and the same as the plain upstream code gives under PYTHONHASHSEED=0 (see reasoning_gym/pinned_hash.py)."""

import json
import os
import subprocess
import sys

from reasoning_gym.pinned_hash import PinnedStr, seed0_hash, seed0_set_order

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_CODE = """
import json, sys
import reasoning_gym
out = {}
for task, lang in [("isomorphic_strings", "en"), ("ransom_note", "en"), ("knight_swap", "en"),
                   ("word_ladder", "en"), ("word_ladder", "de")]:
    ds = reasoning_gym.create_dataset(task, seed=42, size=6, language=lang)
    out[task + lang] = [[ds[i]["question"], ds[i]["answer"]] for i in range(6)]
print(json.dumps(out, sort_keys=True))
"""


def _run(code, hashseed):
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed), PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join([ROOT] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    r = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8", cwd=ROOT
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.strip().splitlines()[-1]


def test_seed0_hash_matches_python_under_seed_0():
    words = ["a", "z", "AB", "HELLO", "Ünï", "Š", "kolo", "日本語", "q" * 17, ""]
    code = "import json; print(json.dumps([hash(w) for w in %r]))" % (words,)
    assert json.loads(_run(code, 0)) == [seed0_hash(w) for w in words]


def test_pinned_str_is_a_str_with_pinned_hash():
    p = PinnedStr("abc")
    assert p == "abc" and isinstance(p, str)
    assert hash(p) == seed0_hash("abc")
    assert type(str(p)) is str
    assert seed0_set_order(["b", "a", "c"]) == [str(x) for x in {PinnedStr("b"), PinnedStr("a"), PinnedStr("c")}]


def test_tasks_do_not_depend_on_hash_seed():
    ref = _run(_CODE, 1)
    for seed in (2, 3):
        assert _run(_CODE, seed) == ref
