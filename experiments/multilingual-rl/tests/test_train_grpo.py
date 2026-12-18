import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from train_grpo import arm_rows, reward_for  # noqa: E402

TASKS = ["chain_sum", "gcd"]


def test_arms_share_problems_and_order():
    en = arm_rows("en", TASKS, 6, 42)
    multi = arm_rows("multi", TASKS, 6, 42)
    key = lambda rows: [(r["info"]["task"], r["info"]["idx"]) for r in rows]  # noqa: E731
    assert key(en) == key(multi) and len(en) == 12
    assert {r["info"]["lang"] for r in en} == {"en"}
    assert len({r["info"]["lang"] for r in multi}) > 6
    # same problem: same gold answer in both arms
    assert [r["answer"] for r in en] == [r["answer"] for r in multi]


def test_reward_needs_answer_tag():
    r = arm_rows("multi", TASKS, 2, 42)[0]
    assert reward_for(f"work... <answer>{r['answer']}</answer>", r["info"]) == 1.0
    assert reward_for(r["answer"], r["info"]) == 0.0
    assert reward_for("<answer>not it</answer>", r["info"]) == 0.0


def test_format_reward_and_log(tmp_path):
    import json

    from train_grpo import make_reward_func

    r = arm_rows("en", TASKS, 2, 42)[0]
    f = make_reward_func(tmp_path / "rw.jsonl", 0.1, max_len=10)
    good, wrong = f"<answer>{r['answer']}</answer>", "<answer>x</answer>"
    ij = json.dumps(r["info"])
    got = f(None, [good, wrong, "x", good], [ij] * 4, completion_ids=[[1], [1], [1], list(range(10))])
    assert got == [1.1, 0.1, 0.0, 1.0]  # last one hit the length limit: no format bonus
    lines = (tmp_path / "rw.jsonl").read_text().splitlines()
    assert [json.loads(x)["reward"] for x in lines] == [1.0, 0.0, 0.0, 1.0]


def test_half_arm_is_half_english_on_the_same_problems():
    en = arm_rows("en", TASKS, 8, 42)
    half = arm_rows("half", TASKS, 8, 42)
    assert [r["answer"] for r in en] == [r["answer"] for r in half]
    langs = [r["info"]["lang"] for r in half]
    assert langs[0::2] == ["en"] * 8 and "en" not in langs[1::2]
    assert len(set(langs[1::2])) > 3


def test_format_bonus_can_require_reasoning():
    from train_grpo import format_ok

    assert format_ok("<answer>4</answer>", None, 10)
    assert not format_ok("<answer>4</answer>", None, 10, min_reasoning_chars=20)
    assert not format_ok("   \n  <answer>4</answer>", None, 10, min_reasoning_chars=1)
    assert format_ok("2 plus 2 makes 4, so the sum is 4. <answer>4</answer>", None, 10, min_reasoning_chars=20)


def test_held_out_tasks_are_not_trained_on():
    from eval_lang_gap import DEFAULT_TASKS, HELD_OUT_TASKS

    assert not set(DEFAULT_TASKS) & set(HELD_OUT_TASKS) and len(set(HELD_OUT_TASKS)) == 10


def test_bare_answer_earns_nothing_when_reasoning_is_required(tmp_path):
    import json

    from train_grpo import make_reward_func, reasoning_stats

    r = arm_rows("en", TASKS, 2, 42)[0]
    info = json.dumps(r["info"])
    bare = f"<answer>{r['answer']}</answer>"
    worked = f"Step by step, adding the numbers one at a time gives the total. <answer>{r['answer']}</answer>"
    plain = make_reward_func(tmp_path / "a.jsonl", format_reward=0.1)
    gated = make_reward_func(tmp_path / "b.jsonl", format_reward=0.1, min_reasoning_chars=50)
    assert plain([""] * 2, [bare, worked], [info] * 2) == [1.1, 1.1]
    assert gated([""] * 2, [bare, worked], [info] * 2) == [0.0, 1.1]
    log = [json.loads(x) for x in (tmp_path / "b.jsonl").read_text(encoding="utf-8").splitlines()]
    # the ungated score stays in the log, next to what was paid
    assert [(x["reward"], x["paid"]) for x in log] == [(1.0, 0.0), (1.0, 1.1)]
    assert reasoning_stats("la la la la <answer>1</answer>") == (8, 0.25)
