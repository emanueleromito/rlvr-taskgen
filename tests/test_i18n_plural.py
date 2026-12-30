import copy
import pickle

import pytest

from reasoning_gym.i18n import load_templates
from reasoning_gym.i18n.plural import CATEGORIES, REQUIRED, PluralStr, category, expand, find_blocks, has_plural

EN = """\
_meta: {drafted_by: upstream, reviewed_by: upstream, notes: ""}
q: "Place {n} queen(s) on a {size} board."
items: ["{n} item(s)", "plain {n}"]
"""
IT = """\
_meta: {drafted_by: human, reviewed_by: null, notes: ""}
q: "Posiziona {n, plural, one {# regina} other {# regine}} su una scacchiera {size}."
items: ["{n, plural, one {# oggetto} other {# oggetti}}", "semplice {n}"]
"""
SL = """\
_meta: {drafted_by: human, reviewed_by: null, notes: ""}
q: "Postavi {n, plural, one {# kraljico} two {# kraljici} few {# kraljice} other {# kraljic}} na ploščo {size}."
items: ["{n, plural, one {# predmet} two {# predmeta} few {# predmeti} other {# predmetov}}", "navadno {n}"]
"""


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "demo"
    d.mkdir()
    for lang, text in (("en", EN), ("it", IT), ("sl", SL)):
        (d / f"{lang}.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def test_english_is_never_wrapped(root):
    tpl = load_templates("demo", "en", root=root)
    assert type(tpl["q"]) is str and all(type(s) is str for s in tpl["items"])


def test_italian_plural(root):
    tpl = load_templates("demo", "it", root=root)
    assert isinstance(tpl["q"], PluralStr)
    assert type(tpl["items"][1]) is str  # no block: stays a plain str
    assert tpl["q"].format(n=1, size="8x8") == "Posiziona 1 regina su una scacchiera 8x8."
    assert tpl["q"].format(n=0, size="8x8") == "Posiziona 0 regine su una scacchiera 8x8."
    assert tpl["items"][0].format(n=5) == "5 oggetti"


def test_slovenian_dual_and_hundreds(root):
    tpl = load_templates("demo", "sl", root=root)
    got = [tpl["items"][0].format(n=k) for k in (1, 2, 3, 5, 101, 102, 103, 111)]
    assert got == [
        "1 predmet",
        "2 predmeta",
        "3 predmeti",
        "5 predmetov",
        "101 predmet",
        "102 predmeta",
        "103 predmeti",
        "111 predmetov",
    ]


def test_wrapped_survives_copy_and_pickle(root):
    s = load_templates("demo", "it", root=root)["q"]
    for t in (copy.deepcopy(s), pickle.loads(pickle.dumps(s))):
        assert isinstance(t, PluralStr) and t.format(n=1, size="x") == s.format(n=1, size="x")


def test_categories_examples():
    assert category("pl", 1) == "one" and category("pl", 22) == "few" and category("pl", 12) == "many"
    assert category("fr", 0) == "one" and category("pt", 0) == "other"  # pt = pt_PT
    assert category("lv", 0) == "zero" and category("lv", 21) == "one" and category("lv", 11) == "zero"
    assert category("it", 1_000_000) == "many" and "many" not in REQUIRED["it"]
    assert CATEGORIES["mt"] == ("one", "two", "few", "many", "other")
    with pytest.raises(TypeError):
        category("it", 1.5)
    with pytest.raises(TypeError):
        category("it", True)
    assert category("sl", "180") == category("sl", 180)  # digit strings count (manipulate_matrix)
    for bad in ("1.5", "-3", "١٢", ""):
        with pytest.raises(TypeError):
            category("it", bad)


def test_block_parsing():
    s = "a {{lit}} {n, plural, one {# x {k}} other {# xs {k}}} b {m}"
    [(start, end, var, br)] = find_blocks(s)
    assert var == "n" and br == {"one": "# x {k}", "other": "# xs {k}"}
    assert expand(s, "it", {"n": 2}) == "a {{lit}} {n} xs {k} b {m}"
    assert not has_plural("plain {n} and {{n, plural, one {x} other {y}}}")  # escaped braces


@pytest.mark.parametrize(
    "bad",
    [
        "{n, plural, one {x}}",  # no other
        "{n, plural, one {x} one {y} other {z}}",  # repeated key
        "{n, plural, =0 {x} other {y}}",  # exact match not supported
        "{n, plural, one {x} other {y}",  # unbalanced
    ],
)
def test_bad_blocks_raise(bad):
    with pytest.raises(ValueError):
        find_blocks(bad)


def test_missing_count_var_raises():
    with pytest.raises(KeyError):
        PluralStr("{n, plural, one {x} other {y}}", "it").format(m=1)
