import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import bootstrap_runs  # noqa: E402
import plot_languages  # noqa: E402
import reply_shape  # noqa: E402
from eval_gsm8kx import correct, gold_number, to_number  # noqa: E402


def test_numbers_in_either_notation():
    assert to_number("18") == 18 and to_number("18 dollari") == 18
    assert to_number("70.000") == 70000 and to_number("70,000") == 70000 and to_number("70 000") == 70000
    assert to_number("2,5") == 2.5 and to_number("0.125") == 0.125 and to_number("$18.00") == 18
    assert to_number("1.234,5") == 1234.5 and to_number("1,234.5") == 1234.5 and to_number("1.000.000") == 1e6
    assert to_number("9 * 2 = 18") == 18 and to_number("no number") is None
    assert gold_number("a\n#### 1,080") == "1080"
    assert correct("1.080", "1080") == 1.0 and correct("18", "19") == 0.0 and correct(None, "1") == 0.0


def _write(d: Path, scores: dict):
    d.mkdir()
    with open(d / "completions.jsonl", "w", encoding="utf-8") as f:
        for (task, idx, lang), s in scores.items():
            f.write(json.dumps({"task": task, "idx": idx, "lang": lang, "score": s}) + "\n")


def test_bootstrap_point_estimates_and_pairing(tmp_path, capsys):
    # English always right; Italian right on even problems (run a) or on all (run b)
    a = {("t", i, lang): float(lang == "en" or i % 2 == 0) for i in range(20) for lang in ("en", "it")}
    b = {k: 1.0 for k in a}
    _write(tmp_path / "a", a)
    _write(tmp_path / "b", b)
    assert bootstrap_runs.main([f"a={tmp_path / 'a'}", f"b={tmp_path / 'b'}", "--draws", "200"]) == 0
    out = capsys.readouterr().out
    row_a = next(x for x in out.splitlines() if x.startswith("| a |"))
    assert "+1.000 [+1.000, +1.000]" in row_a and "-0.500 [" in row_a
    diff = next(x for x in out.splitlines() if x.startswith("| b | a |"))
    assert "+0.500 [" in diff and "sha256=" in out


def test_language_gap_uses_only_tasks_the_language_has(tmp_path, capsys):
    d = tmp_path / "a"
    d.mkdir()
    rows = [
        ("en", "t1", 1.0),
        ("en", "t1", 1.0),
        ("en", "t2", 0.0),
        ("it", "t1", 1.0),
        ("it", "t1", 0.0),
        ("it", "t2", 0.0),
        ("mt", "t1", 1.0),
        ("mt", "t3", 0.0),
    ]
    with open(d / "completions.jsonl", "w", encoding="utf-8") as f:
        for lang, task, s in rows:
            f.write(json.dumps({"lang": lang, "task": task, "score": s}) + "\n")
    g = plot_languages.gaps(d, "score")
    # it: (0.5 - 1.0) on t1 and (0 - 0) on t2; mt has only t1 in common with English
    assert g == {"it": -0.25, "mt": 0.0}
    assert plot_languages.main([f"one={d}"]) == 0
    out = capsys.readouterr().out
    assert "| mt | +0.000 |" in out and "| it | -0.250 |" in out and "sha256=" in out
    assert out.index("| mt |") < out.index("| it |")


def test_reply_shape_shares(tmp_path, capsys):
    d = tmp_path / "a"
    d.mkdir()
    rows = [
        {"lang": "en", "lid": "en", "extracted": "1", "reasoning_chars": 100},
        {"lang": "it", "lid": "it", "extracted": "1", "reasoning_chars": 10},
        {"lang": "it", "lid": "en", "extracted": None, "reasoning_chars": 60},
        {"lang": "fi", "lid": "en", "extracted": "2", "reasoning_chars": 70},
    ]
    with open(d / "completions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    assert reply_shape.main([f"run={d}"]) == 0
    out = capsys.readouterr().out
    assert "| run | 4 | 0.750 | 65.0 | 0.250 | 0.333 | 0.667 |" in out and "sha256=" in out
