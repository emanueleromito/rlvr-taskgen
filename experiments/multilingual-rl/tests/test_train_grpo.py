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
