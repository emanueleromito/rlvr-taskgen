import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import bootstrap_runs  # noqa: E402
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
