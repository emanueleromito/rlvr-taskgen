import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rlvr_tools"))
sys.path.insert(0, str(ROOT / "envs" / "rlvr_taskgen_env"))

import eval_lang_gap as ev  # noqa: E402


def rec(task, lang, score, lid=None, extracted="x"):
    return {"task": task, "lang": lang, "score": score, "extracted": extracted, "level": 3,
            "system_prompt_lang": lang, "lid": lid}


def test_gap_uses_only_tasks_both_languages_have():
    s = ev.summarize([rec("a", "en", 1.0), rec("b", "en", 0.0), rec("a", "it", 0.5)])
    assert s["accuracy_per_language"] == {"en": 0.5, "it": 0.5}
    assert s["gap_to_english"] == {"it": -0.5}


def test_language_groups():
    assert ev.same_language("nb", "nn") and ev.same_language("hr", "sr")
    assert not ev.same_language("it", "es")
    s = ev.summarize([rec("a", "it", 1.0, lid="it"), rec("a", "it", 1.0, lid="en", extracted=None)])
    assert s["answer_language_match"] == {"it": 0.5}
    assert s["answer_tag_rate"] == {"it": 0.5}


def test_gold_backend_scores_one(tmp_path):
    rc = ev.main(["--backend", "gold", "--tasks", "chain_sum,gcd", "--languages", "en,it",
                  "--n", "2", "--out", str(tmp_path)])
    assert rc == 0
    s = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert s["items"] == 8
    assert set(s["accuracy_per_language"].values()) == {1.0}


def test_lenient_falls_back_to_last_boxed():
    assert ev.last_boxed(r"a \boxed{1} b \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert ev.last_boxed("no box") is None and ev.last_boxed(r"\boxed{open") is None
    r = rec("a", "en", 0.0, extracted=None)
    r["score_lenient"] = 1.0
    s = ev.summarize([r])
    assert s["accuracy_per_language"] == {"en": 0.0}
    assert s["accuracy_per_language_lenient"] == {"en": 1.0}
