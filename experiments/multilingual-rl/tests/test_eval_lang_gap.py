import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
sys.path.insert(0, str(ROOT / "envs" / "rlvr_taskgen_env"))

import eval_lang_gap as ev  # noqa: E402


def rec(task, lang, score, lid=None, extracted="x"):
    return {
        "task": task,
        "lang": lang,
        "score": score,
        "extracted": extracted,
        "level": 3,
        "system_prompt_lang": lang,
        "lid": lid,
    }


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
    rc = ev.main(
        ["--backend", "gold", "--tasks", "chain_sum,gcd", "--languages", "en,it", "--n", "2", "--out", str(tmp_path)]
    )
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


def test_bare_answer_rate():
    assert ev.reasoning_chars("<answer>12</answer>", "12") == 0
    assert ev.reasoning_chars("8 + 4 = 12, so <answer>12</answer>", "12") == 9
    a, b = rec("a", "it", 1.0), rec("a", "it", 1.0)
    a["reasoning_chars"], b["reasoning_chars"] = 0, 100
    s = ev.summarize([a, b])
    assert s["bare_answer_rate"] == {"it": 0.5} and s["median_reasoning_chars"] == {"it": 50}


def test_thinking_fields(tmp_path):
    rc = ev.main(["--backend", "gold", "--tasks", "chain_sum", "--languages", "en", "--n", "2", "--out", str(tmp_path)])
    assert rc == 0
    recs = [json.loads(x) for x in (tmp_path / "completions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["truncated"] is False and r["think_lid"] is None for r in recs)
    s = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert s["truncated_rate"] == {"en": 0} and s["bare_answer_rate"] == {"en": 1}


def test_generation_resumes_per_task(tmp_path, monkeypatch):
    import types

    calls = []

    class FakeLLM:
        def __init__(self, **kw):
            pass

        def chat(self, prompts, sp, chat_template_kwargs=None):
            calls.append(len(prompts))
            out = types.SimpleNamespace(text="<answer>1</answer>", token_ids=[1, 2])
            return [types.SimpleNamespace(outputs=[out]) for _ in prompts]

    fake = types.ModuleType("vllm")
    fake.LLM, fake.SamplingParams = FakeLLM, lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", fake)
    a = types.SimpleNamespace(
        model="m@r", seed=42, thinking=True, temperature=0.6, top_p=0.95, top_k=20, max_tokens=64, max_model_len=128
    )
    rows = [
        {"prompt": [{"role": "user", "content": str(i)}], "info": {"task": t}} for i, t in enumerate(["a", "a", "b"])
    ]
    texts, toks = ev.generate_vllm(rows, a, tmp_path)
    assert calls == [2, 1] and toks == [2, 2, 2] and texts[2] == "<answer>1</answer>"
    (tmp_path / "generations" / "b.json").unlink()  # as if stopped before task b was saved
    ev.generate_vllm(rows, a, tmp_path)
    assert calls == [2, 1, 1]
    a.max_tokens = 32  # changed settings must not reuse old generations
    ev.generate_vllm(rows, a, tmp_path)
    assert calls == [2, 1, 1, 2, 1]


def test_placeholder_copy_and_compare(tmp_path, capsys):
    import compare_lang_gap
    import placeholder_copy as pc

    ph = pc.placeholders()
    assert ph["en"] == "answer here" and ph["fi"]
    assert pc.is_copy({"extracted": ph["fi"]}, ph["fi"])
    assert pc.is_copy({"extracted": None, "completion": "<think>x</think>\n" + ph["fi"] + " 5"}, ph["fi"])
    assert not pc.is_copy({"extracted": "-5"}, ph["fi"])
    assert (
        ev.main(
            ["--backend", "gold", "--tasks", "chain_sum", "--languages", "en,it", "--n", "2", "--out", str(tmp_path)]
        )
        == 0
    )
    assert compare_lang_gap.main([f"m={tmp_path}"]) == 0
    assert "| it | 1.00 | +0.00 |" in capsys.readouterr().out
