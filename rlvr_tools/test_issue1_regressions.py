"""Regression cases for issue #1 (German template validation findings).

Run: <python> -m pytest rlvr_tools/test_issue1_regressions.py -q
Like rlvr_tools/test_checks.py this file is run explicitly; CI collects only tests/.

Scope: deterministic tests only. They read the committed template files, their recorded
_meta history / model_flags (real output of past harness runs, quoted as evidence, not
re-generated) and the task notes in rlvr_tools/wording_tasks/, and they render templates
with fixed values through the production loader (reasoning_gym.i18n.load_templates).
No LLM is called and no judge response is mocked. Whether the current judge prompt
(wording_harness v2.4, PR #4) actually avoids the false findings, and whether a repair
still follows a wrong judge reason, can only be answered by re-running the harness
(paid API calls); that is out of scope here and nothing below claims judge reliability.

Known defects are tracked with xfail(strict=False): the assertion states the CORRECT
behaviour, fails while the defect is present in the committed templates, and reports
XPASS once a fix lands (pytest -rX lists them). The other tests pin the recorded
evidence as it stands today. Production templates and their _meta provenance are not
modified by this change.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATES = ROOT / "reasoning_gym" / "i18n" / "templates"
TASK_NOTES = HERE / "wording_tasks"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def load(task: str, lang: str) -> dict:
    return yaml.safe_load((TEMPLATES / task / f"{lang}.yaml").read_text(encoding="utf-8"))


def notes(task: str) -> str:
    f = TASK_NOTES / f"{task}.yaml"
    return (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("notes", "") if f.exists() else ""


def bracketed_lists(s: str) -> list[str]:
    """The machine-read example lists inside a template string (number_sorting answer format)."""
    return re.findall(r"\[[^\]]*\]", s)


def run(*args) -> tuple[int, str]:
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout


# --- 1. Judge-induced semantic drift during repair (string_splitting) -------------------------


class TestStringSplittingSemanticDrift:
    """Issue #1 finding 1: a repair removed a stopping condition the English source states,
    after the judge wrongly described that condition as absent from the source."""

    def test_english_source_has_two_stopping_conditions(self):
        en = load("string_splitting", "en")["question_template"]
        assert "no more rules can be applied" in en
        assert "is repeated" in en  # the repeated-state condition

    def test_task_notes_omit_the_repeated_state_condition(self):
        # The notes are the judge's only task-specific context; they name just one stopping
        # condition, which likely contributed to the false judge reason. (Harness input, not
        # a template; whether to extend them is a maintainer decision.)
        n = notes("string_splitting")
        assert "until no rule applies" in n
        assert "repeat" not in n.lower()

    def test_repair_round_2_removed_the_condition_on_a_false_reason(self):
        history = load("string_splitting", "de")["_meta"]["history"]
        repairs = [h for h in history if h.get("event") == "repair"]
        assert len(repairs) == 2
        # round 1 kept the condition; round 2 removed it
        assert "wiederholt" in repairs[0]["from"] and "wiederholt" in repairs[0]["to"]
        assert "wiederholt" in repairs[1]["from"] and "wiederholt" not in repairs[1]["to"]
        # the recorded reason claims the condition is absent from the English source,
        # which test_english_source_has_two_stopping_conditions disproves
        assert "not present in the English source" in repairs[1]["reason"]

    def test_current_de_template_lost_the_condition(self):
        # Characterisation of the drifted state committed in the file.
        assert "wiederholt" not in load("string_splitting", "de")["question_template"]

    @pytest.mark.xfail(
        strict=False, reason="issue #1: de template must keep the English repeated-state stopping condition"
    )
    def test_de_template_keeps_the_repeated_state_condition(self):
        # Marker word of the recorded wording; a fix that rephrases the condition must
        # update this marker.
        assert "wiederholt" in load("string_splitting", "de")["question_template"]


# --- 2. Required task-specific clarifications (number_format, number_sorting) -----------------


class TestRequiredTaskClarifications:
    """Issue #1 finding 2: the judge penalised clarifications the task notes require."""

    def test_number_format_notes_require_the_decimal_point_explanation(self):
        n = notes("number_format")
        assert "decimal point" in n and "thousands separators" in n

    def test_number_format_de_has_the_required_explanation_the_source_lacks(self):
        en = load("number_format", "en")["question_template"]
        de = load("number_format", "de")["question_template"]
        assert "Dezimalpunkt" in de
        assert "decimal point" not in en.lower()  # required by the notes, not by the source

    def test_number_format_recorded_flag_calls_required_text_an_addition(self):
        flags = load("number_format", "de")["_meta"].get("model_flags") or {}
        assert "not in the English source" in flags.get("question_template", "")

    def test_judge_prompt_counts_notes_required_text_as_required(self):
        # PR #4 (harness v2.4) changed the prompt text; whether the judge now complies can
        # only be verified by a paid re-run, which this test does not do.
        from wording_harness import JUDGE_PROMPT

        p = JUDGE_PROMPT.format(name="German", context=notes("number_format"), items="{}")
        assert "text the notes ask for is required, not an addition" in p
        assert "never allow leaving out anything the English source says" in p

    def test_number_sorting_notes_require_unchanged_examples(self):
        assert "stay exactly as they are" in notes("number_sorting")

    @pytest.mark.xfail(strict=False, reason="issue #1: number_sorting/de example ## 2 was changed despite the notes")
    def test_number_sorting_examples_match_english(self):
        en = load("number_sorting", "en")["question_template"]
        de = load("number_sorting", "de")["question_template"]
        assert bracketed_lists(en) == bracketed_lists(de)


# --- 3. False-positive judge finding (shortest_path) -------------------------------------------


class TestShortestPathFalsePositive:
    """Issue #1 finding 3: the judge's subject-verb agreement objection appears to be a
    false positive. The mechanical facts are pinned here; the linguistic verdict needs
    native review (the file is unreviewed: reviewed_by is null)."""

    def test_recorded_flag_claims_a_subject_verb_agreement_error(self):
        flags = load("shortest_path", "de")["_meta"].get("model_flags") or {}
        reason = flags.get("question_template", "")
        assert "subject-verb agreement" in reason
        assert "Richtungswörter" in reason and "führt" in reason

    def test_flagged_sentence_has_a_singular_head_noun(self):
        # "eine Folge ... die von * zu # führt": the relative clause's head is the singular
        # "Folge", so the singular verb agrees; "Richtungswörter" is a genitive attribute,
        # not the subject. Only the sentence structure is asserted, not the verdict.
        de = load("shortest_path", "de")["question_template"]
        assert "eine Folge der englischen Richtungswörter" in de
        assert "die von * zu # führt" in de
        assert load("shortest_path", "de")["_meta"].get("reviewed_by") is None


# --- 4. Rendered placeholder and pluralization defects -----------------------------------------


class TestRenderedPlaceholderAndPluralDefects:
    """Issue #1 finding 4: defects visible only when the template is rendered with real
    values. Reproduced through the production loader; no structural check catches them
    (see TestStructuralCheckGap). A generic ban on '{placeholder}' + suffix is NOT added:
    the same pattern is correct grammar elsewhere (e.g. da '{female_name}s' genitive,
    '{cube_size}x{cube_size}' dimensions), so it would false-positive at scale."""

    def test_color_cube_rotation_side_line_suffixes_the_placeholder(self):
        de = load("color_cube_rotation", "de")
        assert "{side}e" in de["side_line"]
        assert any("{side}e" in r for r in de["rotations"])

    def test_color_cube_rotation_seed42_item0_renders_nonwords(self):
        # Exact repro from issue #1 (seed 42, item 0): all six side lines are defective.
        reasoning_gym = pytest.importorskip("reasoning_gym")
        ds = reasoning_gym.create_dataset("color_cube_rotation", language="de", size=1, seed=42)
        q = ds[0]["question"]
        assert "die vornee Seite" in q and "die linkse Seite" in q

    @pytest.mark.xfail(
        strict=False, reason="issue #1: color_cube_rotation/de '{side}e' renders non-words (vornee, linkse, ...)"
    )
    def test_color_cube_rotation_renders_valid_side_forms(self):
        from reasoning_gym.i18n import load_templates

        tpl = load_templates("color_cube_rotation", "de")
        for side in tpl["sides"].values():
            rendered = tpl["side_line"].format(color="rot", side=side)
            assert f"{side}e Seite" not in rendered

    def test_game_of_life_default_config_renders_plural_mismatch(self):
        # The task config default is simulation_steps=1, so the defect is reachable without
        # any override: "nach 1 Simulationsschritten" (singular count, plural noun).
        reasoning_gym = pytest.importorskip("reasoning_gym")
        ds = reasoning_gym.create_dataset("game_of_life", language="de", size=1, seed=42)
        assert "1 Simulationsschritten" in ds[0]["question"]

    @pytest.mark.xfail(
        strict=False, reason="issue #1: game_of_life/de needs an ICU plural block for {simulation_steps}"
    )
    def test_game_of_life_singular_step_renders_singular_noun(self):
        from reasoning_gym.i18n import load_templates

        tpl = load_templates("game_of_life", "de")
        rendered = tpl["prompt_templates"][0].format(simulation_steps=1, board="[[0]]")
        assert "1 Simulationsschritten" not in rendered


# --- 5. The existing structural checks do not catch these defects ------------------------------


class TestStructuralCheckGap:
    def test_structure_check_passes_on_the_affected_tasks(self):
        # Documents the gap deterministically: the committed defects are semantic or
        # rendered, so check_templates.py is green while they are present. If a future
        # check starts catching one of them, this test fails and must be updated.
        for task in (
            "string_splitting",
            "number_format",
            "number_sorting",
            "shortest_path",
            "color_cube_rotation",
            "game_of_life",
        ):
            code, out = run(HERE / "check_templates.py", "--task", task)
            assert code == 0, f"{task}:\n{out}"
