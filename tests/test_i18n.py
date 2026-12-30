import pytest

from reasoning_gym.i18n import BANNED, RELEASE_LANGUAGES, available_languages, load_templates, validate_language

EN = """\
_meta: {drafted_by: upstream, reviewed_by: upstream, notes: ""}
question_templates: ["What is {0}?", "Solve {0}."]
"""
IT = """\
_meta: {drafted_by: human, reviewed_by: null, notes: ""}
question_templates: ["Quanto fa {0}?", "Risolvi {0}."]
"""


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "demo"
    d.mkdir()
    (d / "en.yaml").write_text(EN, encoding="utf-8")
    (d / "it.yaml").write_text(IT, encoding="utf-8")
    (d / "ru.yaml").write_text(EN, encoding="utf-8")  # must be ignored
    (d / "xx.yaml").write_text(EN, encoding="utf-8")  # unknown code, ignored
    return tmp_path


def test_language_sets():
    assert "en" in RELEASE_LANGUAGES and "it" in RELEASE_LANGUAGES
    assert not (BANNED & RELEASE_LANGUAGES)
    assert len(RELEASE_LANGUAGES) == 36


def test_load_strips_meta(root):
    tpl = load_templates("demo", "it", root=root)
    assert tpl == {"question_templates": ["Quanto fa {0}?", "Risolvi {0}."]}


def test_default_is_english(root):
    assert load_templates("demo", root=root)["question_templates"][0] == "What is {0}?"


def test_result_is_a_copy(root):
    load_templates("demo", "en", root=root)["question_templates"].append("x")
    assert len(load_templates("demo", "en", root=root)["question_templates"]) == 2


def test_available_languages(root):
    assert available_languages("demo", root=root) == ["en", "it"]
    assert available_languages("missing", root=root) == []


@pytest.mark.parametrize(
    "lang, msg",
    [
        ("ru", "not allowed"),
        ("ka", "not allowed"),
        ("xx", "not a release"),
        ("de", "available: en, it"),
        (None, "string"),
    ],
)
def test_bad_language(root, lang, msg):
    with pytest.raises(ValueError, match=msg):
        validate_language("demo", lang, root=root)
    with pytest.raises(ValueError, match=msg):
        load_templates("demo", lang, root=root)
