"""Regression cases for issue #1 (German template validation findings).

Run: <python> -m pytest rlvr_tools/test_issue1_regressions.py -q
CI runs this file and rlvr_tools/test_checks.py in a dedicated step (.github/workflows/tests.yml).

Layout: historical evidence vs current-template assertions
----------------------------------------------------------
* rlvr_tools/selftest/issue1/*.yaml are STABLE fixtures: verbatim snapshots of the recorded
  judge/repair evidence (_meta history and model_flags) with provenance. TestHistoricalEvidence
  reads only these fixtures, so a harness re-run, a human review, or any template fix cannot
  break them.
* TestCurrentContracts reads files that are frozen or contractual (en.yaml must stay identical
  to upstream; wording_tasks notes are the task contract; the harness prompt text) and asserts
  currently-correct behaviour.
* TestCurrentTemplateRegressions asserts CORRECT behaviour against the current templates and
  datasets through check_fixed(): while a known defect is present the test reports xfailed with
  the issue reference; once fixed it passes. Rendering happens BEFORE check_fixed is called, so
  runtime errors (bad YAML, missing keys, crashes) propagate as test errors and are never masked
  as expected failures; TestDefectTracker pins this.
* No test asserts that a defect is present in a current template or in review metadata, so
  correcting a defect never makes an unrelated test fail.

Scope: deterministic only. No LLM is called and no judge response is mocked; whether the v2.4
judge prompt (PR #4) actually avoids the false findings needs paid re-runs and is out of scope.
Production templates and their _meta provenance are not modified by this change.

string_splitting: source fidelity vs answer correctness
-------------------------------------------------------
The English source states a repeated-state stopping condition that the current de template lost
in a repair (fidelity defect, tracked in TestCurrentTemplateRegressions). Under the CURRENT
rules that condition is unreachable: every rule strictly decreases P = 4A + 3B + 3C + X + Y + Z
(deltas -1, -5, -5, -2, -1), P is bounded below by 0, so no state can repeat and runs end by
rule exhaustion far below max_iterations. TestStringSplittingAnswerCorrectness proves this on
real trajectories. The tracked test therefore documents a translation divergence from the
frozen English source, not a known error in computed answers.
"""

from __future__ import annotations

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
FIXTURES = HERE / "selftest" / "issue1"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def body(task: str, lang: str) -> dict:
    """Current template file without _meta (review metadata is never read by these tests)."""
    data = yaml.safe_load((TEMPLATES / task / f"{lang}.yaml").read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if k != "_meta"}


def notes(task: str) -> str:
    f = TASK_NOTES / f"{task}.yaml"
    return (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("notes", "") if f.exists() else ""


def load_fixture(name: str) -> dict:
    """Stable snapshot of recorded issue-#1 evidence (see module docstring)."""
    return yaml.safe_load((FIXTURES / name).read_text(encoding="utf-8"))


def bracketed_lists(s: str) -> list[str]:
    """The machine-read example lists inside a template string (number_sorting answer format)."""
    return re.findall(r"\[[^\]]*\]", s)


def run(*args) -> tuple[int, str]:
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout


def check_fixed(ok: bool, reason: str) -> None:
    """Known-defect tracker. `ok` is the CORRECT-behaviour condition, computed by the caller
    BEFORE this call, so runtime errors raised while computing it propagate as test errors and
    are never masked as expected failures. While the defect is present (ok is False) the test
    reports xfailed with `reason`; once the defect is fixed the test passes."""
    if not ok:
        pytest.xfail(reason)


def _load_templates(task: str, lang: str) -> dict:
    """Production template loader; skips when the package with its dependencies is unavailable."""
    pytest.importorskip("reasoning_gym")
    from reasoning_gym.i18n import load_templates

    return load_templates(task, lang)


def _create_dataset(*args, **kwargs):
    reasoning_gym = pytest.importorskip("reasoning_gym")
    return reasoning_gym.create_dataset(*args, **kwargs)


# --- historical evidence: stable fixtures only ------------------------------------------------


class TestHistoricalEvidence:
    """Recorded judge/repair evidence from issue #1, read only from selftest/issue1 fixtures."""

    def test_string_splitting_repair_removed_source_condition_on_false_reason(self):
        f = load_fixture("string_splitting.yaml")
        assert "is repeated" in f["en_stopping_condition"]  # the source states the condition
        repairs = f["repairs"]
        assert len(repairs) == 2
        assert "wiederholt" in repairs[0]["from"] and "wiederholt" in repairs[0]["to"]  # round 1 kept it
        assert "wiederholt" in repairs[1]["from"] and "wiederholt" not in repairs[1]["to"]  # round 2 removed it
        # the recorded reason claims the condition is absent from the English source,
        # which the snapshot of the source sentence above disproves
        assert "not present in the English source" in repairs[1]["reason"]

    def test_string_splitting_notes_omitted_the_condition(self):
        f = load_fixture("string_splitting.yaml")
        assert "until no rule applies" in f["notes"]
        assert "repeat" not in f["notes"].lower()

    def test_number_format_flag_called_required_text_an_addition(self):
        f = load_fixture("number_format.yaml")
        reason = f["model_flags"]["question_template"]
        assert "not in the English source" in reason
        assert "Dezimalpunkt" in f["de_sentence"]  # the flagged sentence is the notes-required one

    def test_number_sorting_recorded_examples_differ(self):
        f = load_fixture("number_sorting.yaml")
        assert f["en_examples"] != f["de_examples"]
        assert f["en_examples"][0] == f["de_examples"][0]  # example ## 1 unchanged
        assert f["en_examples"][1] != f["de_examples"][1]  # example ## 2 was changed

    def test_shortest_path_flag_claimed_agreement_error(self):
        f = load_fixture("shortest_path.yaml")
        reason = f["model_flags"]["question_template"]
        assert "subject-verb agreement" in reason
        # the flagged sentence, quoted in the flag: singular head noun "Folge" with the
        # singular verb "führt"; "Richtungswörter" is a genitive attribute, not the subject.
        # The linguistic verdict (false positive) needs native review; only the recorded
        # claim and the quoted sentence structure are pinned here.
        assert "eine Folge der englischen Richtungswörter" in reason
        assert "die von * zu # führt" in reason

    def test_rendered_defects_were_judge_flagged(self):
        f = load_fixture("rendered_defects.yaml")
        ccr = f["color_cube_rotation"]["model_flags"]
        assert "{side}e" in ccr["side_line"] and "{side}e" in ccr["rotations[4]"]
        gol = f["game_of_life"]["model_flags"]
        assert "Simulationsschritten" in gol["prompt_templates[0]"]


# --- frozen or contractual files: currently-correct behaviour ---------------------------------


class TestCurrentContracts:
    def test_en_source_has_two_stopping_conditions(self):
        # en.yaml is frozen (must stay identical to upstream), so this is stable
        en = body("string_splitting", "en")["question_template"]
        assert "no more rules can be applied" in en
        assert "is repeated" in en

    def test_number_format_notes_require_the_decimal_point_explanation(self):
        n = notes("number_format")
        assert "decimal point" in n and "thousands separators" in n

    def test_number_format_de_keeps_the_required_explanation(self):
        # currently correct: the notes-required clarification is present in de ...
        assert "Dezimalpunkt" in body("number_format", "de")["question_template"]
        # ... and the frozen English source does not state it (notes-required, not source-required)
        assert "decimal point" not in body("number_format", "en")["question_template"].lower()

    def test_number_sorting_notes_require_unchanged_examples(self):
        assert "stay exactly as they are" in notes("number_sorting")

    def test_judge_prompt_counts_notes_required_text_as_required(self):
        # PR #4 (harness v2.4) changed the prompt text; whether the judge now complies can
        # only be verified by a paid re-run, which this test does not do.
        from wording_harness import JUDGE_PROMPT

        p = JUDGE_PROMPT.format(name="German", context=notes("number_format"), items="{}")
        assert "text the notes ask for is required, not an addition" in p
        assert "never allow leaving out anything the English source says" in p


# --- additional review finding: source fidelity vs answer correctness (string_splitting) ------


def _potential(counts) -> int:
    """P = 4A + 3B + 3C + X + Y + Z over counts [A, B, C, X, Y, Z]."""
    a, b, c, x, y, z = counts
    return 4 * a + 3 * b + 3 * c + x + y + z


def _apply_rule(counts: list[int]) -> list[int]:
    """Re-implementation of StringSplittingDataset._apply_rule (reasoning_gym/algorithmic/
    string_splitting.py): apply the first applicable rule, else return counts unchanged.
    Cross-checked against the task's own recorded trajectories below."""
    A, B, C, X, Y, Z = range(6)
    if counts[A] >= 1:  # rule 1: A -> 2X + Y
        counts[A] -= 1
        counts[X] += 2
        counts[Y] += 1
    elif counts[B] >= 2:  # rule 2: 2B -> X
        counts[B] -= 2
        counts[X] += 1
    elif counts[C] >= 2:  # rule 3: 2C -> Y
        counts[C] -= 2
        counts[Y] += 1
    elif counts[B] >= 1 and counts[C] >= 1:  # rule 4: B + C -> A
        counts[B] -= 1
        counts[C] -= 1
        counts[A] += 1
    elif counts[X] >= 1 and counts[Y] >= 1:  # rule 5: X + Y -> Z
        counts[X] -= 1
        counts[Y] -= 1
        counts[Z] += 1
    return counts


class TestStringSplittingAnswerCorrectness:
    """Under the current rules the repeated-state stopping condition is unreachable, so the
    de omission is a source-fidelity defect, not a known answer error (review finding)."""

    def test_every_rule_strictly_decreases_the_potential(self):
        # deltas of P = 4A + 3B + 3C + X + Y + Z per rule (see _apply_rule above)
        deltas = {
            "1: A -> 2X + Y": -4 + 2 + 1,  # -1
            "2: 2B -> X": -6 + 1,  # -5
            "3: 2C -> Y": -6 + 1,  # -5
            "4: B + C -> A": -3 - 3 + 4,  # -2
            "5: X + Y -> Z": -1 - 1 + 1,  # -1
        }
        assert all(d < 0 for d in deltas.values())

    def test_trajectories_never_repeat_and_end_by_exhaustion(self):
        ds = _create_dataset("string_splitting", seed=42, size=50)
        for i in range(50):
            states = [tuple(s) for s in ds[i]["metadata"]["states"]]
            assert len(states) == len(set(states)), f"item {i}: repeated state in trajectory"
            for prev, nxt in zip(states, states[1:]):
                assert _potential(nxt) < _potential(prev), f"item {i}: P did not decrease"
            # P >= 0 bounds the number of rule applications by the initial P (<= 50 with the
            # default initial-machines range 0..5, far below max_iterations=1000)
            assert len(states) - 1 <= _potential(states[0])
            # termination was rule exhaustion, not a repeated state or the iteration limit:
            # one more rule application on the final state changes nothing
            assert _apply_rule(list(states[-1])) == list(states[-1])

    def test_rule_reimplementation_matches_recorded_trajectories(self):
        ds = _create_dataset("string_splitting", seed=42, size=50)
        for i in range(50):
            item = ds[i]
            a, b, c = item["metadata"]["initial_machines"]
            counts = [a, b, c, 0, 0, 0]
            states = [counts]
            for _ in range(1000):  # config default max_iterations
                new = _apply_rule(counts[:])
                if new in states:
                    break
                states.append(new)
                counts = new
            assert states == [list(s) for s in item["metadata"]["states"]], f"item {i}"


# --- current templates/datasets: correct behaviour, tracked via check_fixed -------------------


class TestCurrentTemplateRegressions:
    """CORRECT behaviour against current templates/datasets. check_fixed reports xfailed while
    the known defect is present and passes once fixed; rendering happens before check_fixed,
    so runtime errors surface as errors, not as expected failures."""

    def test_string_splitting_de_keeps_the_repeated_state_condition(self):
        q = body("string_splitting", "de")["question_template"]
        # source fidelity: the translation must state the condition the frozen English source
        # states. Marker word of the recorded wording; a rephrasing fix must update the marker.
        # Answer impact: none known under current rules (TestStringSplittingAnswerCorrectness).
        check_fixed(
            "wiederholt" in q,
            "issue #1: string_splitting/de lost the English repeated-state stopping condition",
        )

    def test_number_sorting_examples_match_english(self):
        en = bracketed_lists(body("number_sorting", "en")["question_template"])
        de = bracketed_lists(body("number_sorting", "de")["question_template"])
        check_fixed(
            en == de,
            "issue #1: number_sorting/de example ## 2 differs from English although the notes "
            "require the examples unchanged",
        )

    def test_color_cube_rotation_side_lines_render_valid_forms(self):
        tpl = _load_templates("color_cube_rotation", "de")
        sides = list(tpl["sides"].values())
        rendered = [tpl["side_line"].format(color="rot", side=s) for s in sides]
        bad = [r for s, r in zip(sides, rendered) if f"{s}e" in r]
        check_fixed(
            not bad,
            f"issue #1: color_cube_rotation/de side_line '{{side}}e' renders non-words, e.g. {bad[:2]}",
        )

    def test_color_cube_rotation_rotation_instructions_render_valid_forms(self):
        tpl = _load_templates("color_cube_rotation", "de")
        sides = list(tpl["sides"].values())
        bad = [
            f"rotations[{i}] with side={s!r}"
            for i, rot in enumerate(tpl["rotations"])
            for s in sides
            if f"{s}e" in rot.format(side=s)
        ]
        check_fixed(
            not bad,
            f"issue #1: color_cube_rotation/de rotation instructions render non-words, e.g. {bad[:2]}",
        )

    def test_color_cube_rotation_end_to_end_seed42(self):
        # exact repro from issue #1: seed 42, item 0
        q = _create_dataset("color_cube_rotation", language="de", size=1, seed=42)[0]["question"]
        bad = [w for w in ("obene", "rechtse", "vornee", "linkse", "hintene", "untene") if w in q]
        check_fixed(not bad, f"issue #1: color_cube_rotation/de seed 42 item 0 renders non-words: {bad}")

    def test_game_of_life_singular_step_renders_singular_noun(self):
        tpl = _load_templates("game_of_life", "de")
        rendered = tpl["prompt_templates"][0].format(simulation_steps=1, board="[[0]]")
        check_fixed(
            "1 Simulationsschritten" not in rendered,
            "issue #1: game_of_life/de needs an ICU plural block for {simulation_steps} (singular)",
        )

    def test_game_of_life_end_to_end_default_config(self):
        # the task config default is simulation_steps=1, so the defect is reachable by default
        q = _create_dataset("game_of_life", language="de", size=1, seed=42)[0]["question"]
        check_fixed(
            "1 Simulationsschritten" not in q,
            "issue #1: game_of_life/de default config renders '1 Simulationsschritten'",
        )

    def test_game_of_life_plural_steps_render_plural_noun(self):
        # currently correct, and must stay correct after a plural-block fix (other branch)
        tpl = _load_templates("game_of_life", "de")
        rendered = tpl["prompt_templates"][0].format(simulation_steps=5, board="[[0]]")
        assert "5 Simulationsschritten" in rendered

    def test_game_of_life_end_to_end_plural_config(self):
        q = _create_dataset("game_of_life", language="de", size=1, seed=42, simulation_steps=5)[0]["question"]
        assert "5 Simulationsschritten" in q


# --- the tracker itself: positive and negative cases ------------------------------------------


class TestDefectTracker:
    """check_fixed must xfail only on a failed condition and never mask runtime errors."""

    def test_passes_when_the_condition_holds(self):
        check_fixed(True, "reason")  # no exception

    def test_xfails_when_the_condition_fails(self):
        with pytest.raises(pytest.xfail.Exception):
            check_fixed(False, "reason")

    def test_runtime_errors_propagate_before_the_tracker(self):
        # same call shape as the regression tests: render first, track second; a rendering
        # crash raises before check_fixed is reached and is never reported as an xfail
        template = "{side}e Seite"
        with pytest.raises(KeyError):
            template.format(colour="rot")  # missing 'side' -> KeyError before check_fixed
            check_fixed(True, "reason")


# --- the existing structural checks do not catch these defects --------------------------------


class TestStructuralCheckGap:
    def test_structure_check_passes_on_the_affected_tasks(self):
        # Documents the gap deterministically: the committed defects are semantic or rendered,
        # so check_templates.py is green while they are present. If a future check starts
        # catching one of them, this test fails and must be updated.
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
