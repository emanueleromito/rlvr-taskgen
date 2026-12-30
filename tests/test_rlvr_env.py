"""prime-rl environment (`envs/rlvr_taskgen_env`): prompt modes, answer extraction, licence scope,
exports and their manifest. Tests that build the env need `verifiers` and are skipped without it."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "envs" / "rlvr_taskgen_env"))

from rlvr_taskgen_env import export as ex  # noqa: E402
from rlvr_taskgen_env import final_answer  # noqa: E402
from rlvr_taskgen_env import rows as rows_module  # noqa: E402
from rlvr_taskgen_env.rows import (  # noqa: E402
    answer_instruction_for,
    build_rows,
    check_tasks,
    default_tasks,
    prompt_parts,
    resolve_prompt_args,
)

from reasoning_gym.utils import SYSTEM_PROMPTS  # noqa: E402

INSTR_EN = SYSTEM_PROMPTS["default"].strip()


# ---- prompt arguments ----


@pytest.mark.parametrize(
    "sp, ai, want",
    [
        (None, None, (None, "user", False)),
        ("", None, (None, "user", False)),
        ("", "system", (None, "system", False)),
        ("", "none", (None, "none", False)),
        ("auto", None, (None, "system", False)),
        ("en", None, (None, "system", True)),
        ("en", "system", (None, "system", True)),
        ("none", None, (None, "none", False)),
        ("none", "user", (None, "user", False)),
        ("Be brief.", None, ("Be brief.", "user", False)),
        ("Be brief.", "none", ("Be brief.", "none", False)),
    ],
)
def test_resolve_prompt_args(sp, ai, want):
    assert resolve_prompt_args(sp, ai) == want


@pytest.mark.parametrize(
    "sp, ai", [("auto", "user"), ("en", "none"), ("Be brief.", "system"), (None, "both"), (3, None)]
)
def test_resolve_prompt_args_rejects(sp, ai):
    with pytest.raises(ValueError):
        resolve_prompt_args(sp, ai)


def test_empty_system_prompt_gives_single_user_message():
    prompt, fields = prompt_parts("Q?", "en", system_prompt="")
    assert prompt == [{"role": "user", "content": "Q?\n\n" + INSTR_EN}]
    assert fields == {"answer_instruction": "user", "instruction_lang": "en", "system_prompt_lang": None}


def test_user_mode_uses_row_language():
    text, lang = answer_instruction_for("it", 2, english=False)
    assert lang == "it" and text.strip() != INSTR_EN
    prompt, fields = prompt_parts("Domanda?", "it")
    assert prompt == [{"role": "user", "content": "Domanda?\n\n" + text.strip()}]
    assert fields["instruction_lang"] == "it"


def test_custom_system_prompt_and_instruction_in_user():
    prompt, fields = prompt_parts("Q?", "en", system_prompt="Be brief.")
    assert prompt[0] == {"role": "system", "content": "Be brief."}
    assert prompt[1]["content"] == "Q?\n\n" + INSTR_EN
    assert fields["system_prompt_lang"] == "custom"


def test_system_mode():
    prompt, _ = prompt_parts("Q?", "en", answer_instruction="system")
    assert prompt == [{"role": "system", "content": SYSTEM_PROMPTS["default"]}, {"role": "user", "content": "Q?"}]


# ---- answer extraction (mirrors prime-rl's is_unterminated) ----


class Msg:
    def __init__(self, content, reasoning_content=None, role="assistant"):
        self.role, self.content, self.reasoning_content = role, content, reasoning_content


def test_final_answer_cases():
    think = [{"role": "assistant", "content": "a</think>b</think> <answer>4</answer> "}]
    assert final_answer(think) == "<answer>4</answer>"
    assert final_answer([Msg("<answer>4</answer>", reasoning_content="r")]) == "<answer>4</answer>"
    assert final_answer([Msg("<answer>4</answer>")]) is None  # reasoning never closed
    assert final_answer([Msg(" <answer>4</answer>")], reasoning_model=False) == "<answer>4</answer>"
    assert final_answer(think, state={"is_truncated": True}) is None
    assert final_answer([{"role": "user", "content": "x"}]) is None
    assert final_answer("x</think>y") == "y"
    parts = [{"role": "assistant", "content": [{"type": "text", "text": "r</think>"}, {"type": "text", "text": "z"}]}]
    assert final_answer(parts) == "z"


# ---- licence scope ----


def test_default_tasks_are_allowlisted_and_deterministic():
    d = default_tasks()
    assert "basic_arithmetic" in d
    for t in ("codeio", "word_ladder", "acre", "sentence_reordering"):
        assert t not in d
    assert {"ransom_note", "kakurasu", "survo", "polynomial_multiplication"} <= set(d)
    assert "arc_agi" not in default_tasks("all")  # loads the public evaluation tasks by default
    check_tasks(["arc_agi"])  # still usable on request
    assert "codeio" not in default_tasks("all")
    assert set(d) < set(default_tasks("all"))


def test_check_tasks():
    check_tasks(["basic_arithmetic"])
    check_tasks(["spell_backward"], "all")
    with pytest.raises(ValueError, match="licence_scope='all'"):
        check_tasks(["spell_backward"])
    with pytest.raises(ValueError):
        check_tasks(["codeio"], "all")
    with pytest.raises(ValueError):
        check_tasks(["no_such_task"], "all")
    with pytest.raises(ValueError):
        check_tasks(["basic_arithmetic"], "clean")


def test_rows_carry_licence():
    rows = build_rows(["basic_arithmetic", "knights_knaves", "spell_backward"], ["en"], n=1, licence_scope="all")
    assert {r["info"]["task"]: r["info"]["licence"] for r in rows} == {
        "basic_arithmetic": "Apache-2.0",
        "knights_knaves": "MIT",
        "spell_backward": "CC-BY-SA-4.0",
    }
    with pytest.raises(ValueError):
        build_rows(["spell_backward"], ["en"], n=1)


@pytest.mark.parametrize("value", [None, "", "random"])
def test_hash_seed_tasks_need_fixed_hash_seed(monkeypatch, value):
    monkeypatch.setattr(rows_module, "HASH_SEED_TASKS", frozenset({"basic_arithmetic"}))
    assert "basic_arithmetic" not in default_tasks()
    if value is None:
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    else:
        monkeypatch.setenv("PYTHONHASHSEED", value)
    with pytest.raises(ValueError, match="PYTHONHASHSEED"):
        check_tasks(["basic_arithmetic"])
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    check_tasks(["basic_arithmetic"])


def test_hash_seed_is_checked_on_read(tmp_path, monkeypatch):
    for module in (rows_module, ex):
        monkeypatch.setattr(module, "HASH_SEED_TASKS", frozenset({"basic_arithmetic"}))
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _export(tmp_path, langs=("en",), n=1)
    assert json.loads((tmp_path / ex.MANIFEST_NAME).read_text(encoding="utf-8"))["python_hash_seed"] == "0"
    monkeypatch.setenv("PYTHONHASHSEED", "1")
    with pytest.raises(ValueError, match="PYTHONHASHSEED"):
        ex.read_export(tmp_path, verify=True)


# ---- export + manifest ----


def _export(tmp_path, tasks=("basic_arithmetic",), langs=("en", "it"), n=3, scope="allowlisted"):
    rows = build_rows(list(tasks), list(langs), n=n, seed=42, licence_scope=scope)
    manifest = ex.write_export(rows, tmp_path, {"seed": 42, "n": n})
    return rows, manifest


def test_export_round_trip(tmp_path):
    rows, m = _export(tmp_path)
    assert ex.read_export(tmp_path) == rows
    assert ex.read_export(tmp_path / ex.ROWS_NAME) == rows
    assert m["rows"] == 6 and m["languages"] == ["en", "it"] and m["tasks"] == ["basic_arithmetic"]
    assert m["licences"]["basic_arithmetic"] == {"licence": "Apache-2.0", "sources": {"repo": "Apache-2.0"}}
    assert m["rows_per_pair"] == {"basic_arithmetic/en": 3, "basic_arithmetic/it": 3}
    assert m["package_version"] == ex.package_version()
    assert set(m["templates"]["basic_arithmetic/it"]) >= {"level", "sha256", "drafted_by", "judge", "reviewed_by"}


def test_export_alias_rows_verify(tmp_path):
    rows, m = _export(tmp_path, langs=("no", "it"))
    assert ex.read_export(tmp_path) == rows
    assert m["languages"] == ["it", "no"]
    assert m["templates"]["basic_arithmetic/no"]["wording_lang"] == "nb"
    assert {r["info"]["wording_lang"] for r in rows if r["info"]["lang"] == "no"} == {"nb"}


def test_export_is_byte_identical(tmp_path):
    _, a = _export(tmp_path / "a")
    _, b = _export(tmp_path / "b")
    assert a["rows_sha256"] == b["rows_sha256"]


def test_tampered_rows_raise(tmp_path):
    _export(tmp_path)
    f = tmp_path / ex.ROWS_NAME
    f.write_text(f.read_text(encoding="utf-8").replace('"en"', '"en" ', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        ex.read_export(tmp_path)
    assert len(ex.read_export(tmp_path, verify=False)) == 6


def test_missing_manifest_raises(tmp_path):
    _export(tmp_path)
    (tmp_path / ex.MANIFEST_NAME).unlink()
    with pytest.raises(FileNotFoundError, match="verify_manifest=False"):
        ex.read_export(tmp_path)
    assert len(ex.read_export(tmp_path, verify=False)) == 6


def test_version_mismatch_raises(tmp_path):
    _export(tmp_path)
    mp = tmp_path / ex.MANIFEST_NAME
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["package_version"] = "0.0.1"
    mp.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="package version"):
        ex.read_export(tmp_path)


def test_regenerated_item_must_match(tmp_path):
    rows, _ = _export(tmp_path, langs=("en",), n=1)
    rows[0]["answer"] = "wrong"
    ex.write_export(rows, tmp_path, {})  # a consistent manifest for a wrong row
    with pytest.raises(ValueError, match="regenerates"):
        ex.read_export(tmp_path)


def test_export_licence_scope_applies_on_read(tmp_path):
    _export(tmp_path, tasks=("spell_backward",), langs=("en",), n=1, scope="all")
    with pytest.raises(ValueError, match="licence_scope='all'"):
        ex.read_export(tmp_path)
    assert len(ex.read_export(tmp_path, licence_scope="all")) == 1


# ---- the env itself (needs verifiers) ----


@pytest.fixture
def vf():
    return pytest.importorskip("verifiers")


def _score(env, row, content, reasoning_content=None, truncated=False):
    """Score one completion through the env's real rubric; returns (reward, metrics)."""
    import asyncio

    from verifiers.types import AssistantMessage, State

    state = State(
        {
            "input": dict(row),
            "completion": [AssistantMessage(content=content, reasoning_content=reasoning_content)],
            "is_truncated": truncated,
            "trajectory": [],
            "timing": {},
        }
    )
    state["prompt"], state["answer"], state["info"] = row["prompt"], row["answer"], row["info"]
    asyncio.run(env.rubric.score_rollout(state))
    return state["reward"], state["metrics"]


def _env(**kw):
    from rlvr_taskgen_env import load_environment

    return load_environment(**{"tasks": ["basic_arithmetic"], "languages": ["en", "it"], "n": 3, **kw})


def test_env_default_prompt_and_reward(vf):
    env = _env(system_prompt="")
    ds = env.get_dataset()
    assert len(ds) == 6
    row = ds[0]
    assert [m["role"] for m in row["prompt"]] == ["user"]
    gold = row["answer"]
    r, m = _score(env, row, f"x</think><answer>{gold}</answer>")
    assert r == 1.0 and m["raw_score"] == 1.0 and m["score_error"] == 0.0
    assert _score(env, row, "x</think><answer>nope</answer>")[0] == 0.0
    assert _score(env, row, f"<answer>{gold}</answer>")[0] == 0.0  # no closed reasoning
    assert _score(env, row, f"<answer>{gold}</answer>", reasoning_content="x")[0] == 1.0
    assert _score(env, row, f"x</think><answer>{gold}</answer>", truncated=True)[0] == 0.0


def test_env_non_reasoning_model(vf):
    env = _env(reasoning_model=False)
    row = env.get_dataset()[0]
    assert _score(env, row, f"<answer>{row['answer']}</answer>")[0] == 1.0


def test_binary_vs_raw_reward(vf, monkeypatch):
    import rlvr_taskgen_env as mod

    monkeypatch.setattr(mod, "score_entry", lambda answer, info, entry: 0.5)
    row = _env().get_dataset()[0]
    assert _score(_env(), row, "x</think><answer>1</answer>")[0] == 0.0
    r, m = _score(_env(binary_reward=False), row, "x</think><answer>1</answer>")
    assert r == 0.5 and m["raw_score"] == 0.5


def test_score_error_is_a_metric(vf, monkeypatch):
    import rlvr_taskgen_env as mod

    def boom(answer, info, entry):
        raise RuntimeError("scorer broke")

    monkeypatch.setattr(mod, "score_entry", boom)
    env = _env()
    r, m = _score(env, env.get_dataset()[0], "x</think><answer>1</answer>")
    assert r == 0.0 and m["score_error"] == 1.0 and m["item_error"] == 0.0


def test_item_error_is_separate_and_logged_at_error(vf, monkeypatch, caplog):
    import logging

    import rlvr_taskgen_env as mod

    def boom(info):
        raise FileNotFoundError("data file missing")

    env = _env()
    row = env.get_dataset()[0]
    assert _score(env, row, f"x</think><answer>{row['answer']}</answer>")[1]["item_error"] == 0.0
    monkeypatch.setattr(mod, "entry_for", boom)
    with caplog.at_level(logging.WARNING, logger="rlvr_taskgen_env"):
        r, m = _score(env, row, f"x</think><answer>{row['answer']}</answer>")
    assert r == 0.0 and m["item_error"] == 1.0 and m["score_error"] == 0.0
    assert [rec.levelno for rec in caplog.records] == [logging.ERROR]
    # also counted when the model gave no usable answer
    assert _score(env, row, "no answer")[1]["item_error"] == 1.0


def test_regenerated_entries_are_cached_and_copied():
    from rlvr_taskgen_env import rows

    info = {"task": "basic_arithmetic", "lang": "it", "seed": 42, "size": 3, "idx": 1, "config": "{}"}
    rows._entry.cache_clear()
    a = rows.entry_for(info)
    a["answer"] = "changed"
    b = rows.entry_for(info)
    assert b["answer"] != "changed" and rows._entry.cache_info().hits == 1
    assert rows.score(b["answer"], info) == 1.0


# Tasks with no single gold answer (`answer` is empty): the correct answer the item carries in its
# metadata. boxnet and rush_hour carry none, so they are not covered here.
EMPTY_GOLD = {
    "graph_color": lambda m: json.dumps(m["possible_answer"]),
    "propositional_logic": lambda m: m["example_answer"],
    "rubiks_cube": lambda m: m["example_correct_answer"],
}


@pytest.mark.parametrize("task", sorted(EMPTY_GOLD))
def test_empty_gold_tasks_reward_a_correct_answer(vf, task):
    from rlvr_taskgen_env import rows

    env = _env(tasks=[task], languages=["en", "it"], n=2, licence_scope="all")
    ds = env.get_dataset()
    assert len(ds) == 4
    for row in ds:
        assert not row["answer"]
        correct = EMPTY_GOLD[task](rows.entry_for(row["info"])["metadata"])
        r, m = _score(env, row, f"x</think><answer>{correct}</answer>")
        assert r == 1.0 and m["score_error"] == 0.0 and m["item_error"] == 0.0


@pytest.mark.parametrize(
    "kw",
    [
        {"tasks": ["no_such_task"]},
        {"tasks": ["spell_backward"]},
        {"tasks": ["codeio"], "licence_scope": "all"},
        {"licence_scope": "clean"},
        {"answer_instruction": "both"},
        {"system_prompt": "auto", "answer_instruction": "user"},
        {"num_train_examples": 0},
        {"task_configs": {"basic_arithmetic": {"no_such_option": 1}}},
        {"languages": ["xx"]},
        {"dataset_path": "a", "dataset_name": "b"},
        {"language_reward_scope": "middle"},
    ],
)
def test_config_errors_raise_at_load(vf, kw):
    with pytest.raises((ValueError, TypeError, KeyError, FileNotFoundError)):
        _env(**kw)


def test_dataset_name_alias_and_num_train_examples(vf, tmp_path):
    rows, _ = _export(tmp_path)
    env = _env(dataset_name=str(tmp_path), num_train_examples=4)
    ds = env.get_dataset()
    assert len(ds) == 4
    assert [json.loads(i) if isinstance(i, str) else i for i in ds["info"]][:4] == [r["info"] for r in rows[:4]]
    assert ds["prompt"][0] == rows[0]["prompt"]


def test_kwargs_reach_single_turn_env(vf):
    env = _env(max_seq_len=1234, sampling_args={"temperature": 0.5})
    assert isinstance(env, vf.SingleTurnEnv)
    assert env.system_prompt is None
    assert env.max_seq_len == 1234 and env.sampling_args.get("temperature") == 0.5
