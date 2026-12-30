"""Word lists (W6, T6) and the non-English path of the converted word tasks.

No non-English templates are drafted yet, so the tests copy en.yaml under another language
code in a temp template root: the wording stays English, the words come from the list.
"""

import re
import shutil
import unicodedata

import pytest

import reasoning_gym
import reasoning_gym.i18n as i18n
from reasoning_gym.i18n.languages import RELEASE_LANGUAGES
from reasoning_gym.i18n.words import has_words, load_words

WORD_TASKS = [
    "spell_backward",
    "letter_counting",
    "word_sequence_reversal",
    "word_sorting",
    "letter_jumble",
    "group_anagrams",
    "word_ladder",
]
NO_LIST = {"ga", "mt", "nn"}


def test_lists_shape():
    langs = sorted(RELEASE_LANGUAGES - {"en"})
    for lang in langs:
        if lang in NO_LIST:
            assert not has_words(lang)
            continue
        words = load_words(lang)
        assert len(words) == 20000 and len(set(words)) == 20000, lang
        for w in words:
            assert w == unicodedata.normalize("NFC", w) and w == w.lower() and 3 <= len(w) <= 12, (lang, w)


def test_no_list_raises():
    with pytest.raises(ValueError):
        load_words("ga")


@pytest.fixture
def fake_root(tmp_path, monkeypatch):
    for task in WORD_TASKS:
        (tmp_path / task).mkdir()
        for lang in ("en", "it", "el"):
            shutil.copy(i18n.TEMPLATES_DIR / task / "en.yaml", tmp_path / task / f"{lang}.yaml")
    monkeypatch.setattr(i18n, "TEMPLATES_DIR", tmp_path)
    return tmp_path


@pytest.mark.parametrize("task", WORD_TASKS)
@pytest.mark.parametrize("lang", ["it", "el"])
def test_non_english_items(fake_root, task, lang):
    vocab = set(load_words(lang))
    ds = reasoning_gym.create_dataset(task, size=30, seed=42, language=lang)
    for item in ds:
        assert ds.score_answer(item["answer"], item) == 1.0, (task, lang, item["question"])
    # words in the answer come from the list (letter_counting answers a count; spell_backward a reversal)
    if task in ("word_sequence_reversal", "word_sorting", "letter_jumble"):
        for item in ds:
            toks = item["answer"].replace(",", " ").split()
            assert all(t in vocab for t in toks), (task, lang, toks)


def test_greek_final_sigma(fake_root):
    ds = reasoning_gym.create_dataset("spell_backward", size=200, seed=42, language="el")
    for item in ds:
        word = item["metadata"]["word"] if "word" in item["metadata"] else None
        if word and word.endswith("ς"):
            # reversed word starts with ς; the σ-form must also score 1.0
            alt = item["answer"].replace("ς", "σ")
            assert ds.score_answer(alt, item) == 1.0
            return
    pytest.skip("no word ending in final sigma in 200 items")


def test_turkish_upper():
    from reasoning_gym.algorithmic.word_ladder import upper

    assert upper("kitap", "tr") == "KİTAP"
    assert upper("kapı", "tr") == "KAPI"
    assert upper("kitap", "it") == "KITAP"


@pytest.mark.parametrize("lang", ["cs", "pl", "uk"])
def test_word_ladder_long_words_do_not_run_out(fake_root, lang):
    shutil.copy(i18n.TEMPLATES_DIR / "word_ladder" / "en.yaml", fake_root / "word_ladder" / f"{lang}.yaml")
    ds = reasoning_gym.create_dataset(
        "word_ladder", size=50, seed=42, language=lang, min_word_length=5, max_word_length=5
    )
    assert all(ds.score_answer(x["answer"], x) == 1.0 for x in ds)


def _fake_lang(tmp_path, monkeypatch, task, edit):
    """en.yaml copied as 'it' with marker strings (not wording) in the given keys."""
    import yaml

    root = tmp_path / "tpl"
    shutil.copytree(i18n.TEMPLATES_DIR / task, root / task)
    data = yaml.safe_load((root / task / "en.yaml").read_text(encoding="utf-8"))
    edit(data)
    (root / task / "it.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(i18n, "TEMPLATES_DIR", root)


def test_acre_labels_and_objects(tmp_path, monkeypatch):
    def edit(d):
        d["labels"] = {k: f"LBL-{k.upper()}" for k in d["labels"]}
        d["objects"] = {k: f"OBJ-{k.replace(' ', '-')}" for k in d["objects"]}

    _fake_lang(tmp_path, monkeypatch, "acre", edit)
    en = reasoning_gym.create_dataset("acre", size=30, seed=42)
    it = reasoning_gym.create_dataset("acre", size=30, seed=42, language="it")
    for a, b in zip(en, it):
        assert b["answer"] == f"LBL-{a['answer'].upper()}"
        assert it.score_answer(b["answer"], b) == 1.0
        assert it.score_answer(b["answer"].lower(), b) == 1.0
        assert it.score_answer("LBL-ON LBL-OFF", b) == 0.0
        assert " metal " not in b["question"] and " rubber " not in b["question"]


def test_color_cube_colors(tmp_path, monkeypatch):
    def edit(d):
        d["colors"] = {k: f"COL-{k}" for k in d["colors"]}
        d["sides"] = {k: f"SIDE-{k}" for k in d["sides"]}

    _fake_lang(tmp_path, monkeypatch, "color_cube_rotation", edit)
    en = reasoning_gym.create_dataset("color_cube_rotation", size=30, seed=42)
    it = reasoning_gym.create_dataset("color_cube_rotation", size=30, seed=42, language="it")
    for a, b in zip(en, it):
        assert b["answer"] == f"COL-{a['answer']}"
        assert b["metadata"] == a["metadata"]
        assert it.score_answer(b["answer"].upper(), b) == 1.0


def test_caesar_cipher_az_only(tmp_path, monkeypatch):
    def edit(d):
        d["question_template"] = "CAESAR-MARKER {cipher_text} END"

    _fake_lang(tmp_path, monkeypatch, "caesar_cipher", edit)
    en = reasoning_gym.create_dataset("caesar_cipher", size=30, seed=42)
    it = reasoning_gym.create_dataset("caesar_cipher", size=30, seed=42, language="it")
    for a, b in zip(en, it):
        m = b["metadata"]
        assert set(m) == set(a["metadata"])
        assert re.fullmatch("[A-Z]+( [A-Z]+)*", b["answer"])
        assert m["cipher_text"] == it._caesar_encrypt(b["answer"], m["rotation"])
        assert m["num_words"] == len(b["answer"].split())
        assert b["question"] == f"CAESAR-MARKER {m['cipher_text']} END"
        assert it.score_answer(b["answer"], b) == 1.0


def test_caesar_cipher_refuses_other_scripts(tmp_path, monkeypatch):
    import yaml

    root = tmp_path / "tpl"
    shutil.copytree(i18n.TEMPLATES_DIR / "caesar_cipher", root / "caesar_cipher")
    (root / "caesar_cipher" / "uk.yaml").write_text(
        (root / "caesar_cipher" / "en.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(i18n, "TEMPLATES_DIR", root)
    with pytest.raises(ValueError):
        reasoning_gym.create_dataset("caesar_cipher", size=5, seed=42, language="uk")


def test_sentence_files_shape():
    from reasoning_gym.data import get_data_file_path
    from reasoning_gym.i18n.languages import RELEASE_LANGUAGES
    from reasoning_gym.i18n.sentences import has_sentences, load_sentences

    assert not has_sentences("en")
    for lang in sorted(RELEASE_LANGUAGES - {"en"}):
        lines = get_data_file_path(f"sentences/{lang}.tsv").read_text(encoding="utf-8").splitlines()
        assert lines, lang
        for line in lines:
            sid, user, text = line.split("\t")
            assert sid.isdigit() and user and text == unicodedata.normalize("NFC", text), (lang, line)
        assert len(set(load_sentences(lang))) == len(lines), lang


def test_sentence_reordering_non_english(tmp_path, monkeypatch):
    from reasoning_gym.i18n.sentences import load_sentences

    def edit(d):
        d["question_template"] = "REORDER-MARKER {sentence} END"

    _fake_lang(tmp_path, monkeypatch, "sentence_reordering", edit)
    en = reasoning_gym.create_dataset("sentence_reordering", size=30, seed=42)
    it = reasoning_gym.create_dataset("sentence_reordering", size=30, seed=42, language="it")
    pool = set(load_sentences("it"))
    for a, b in zip(en, it):
        assert set(b["metadata"]) == set(a["metadata"])
        assert b["answer"] in pool
        shuffled = b["question"][len("REORDER-MARKER ") : -len(" END")]
        assert sorted(shuffled.split()) == sorted(b["answer"].split())
        assert it.score_answer(b["answer"], b) == 1.0
        assert it.score_answer(unicodedata.normalize("NFD", b["answer"]), b) == 1.0


def test_syllogism_term_forms(tmp_path, monkeypatch):
    def edit(d):
        d["answers"] = {"yes": "ANS-Y", "no": "ANS-N"}
        d["terms"] = {t: {k: f"{k.upper()}-{t}" for k in forms} for t, forms in d["terms"].items()}
        for q in ("all", "no", "some", "some_not"):
            d[f"statement_{q}"] = "{subject} STMT-" + q + " {predicate}"

    _fake_lang(tmp_path, monkeypatch, "syllogism", edit)
    en = reasoning_gym.create_dataset("syllogism", size=40, seed=42)
    it = reasoning_gym.create_dataset("syllogism", size=40, seed=42, language="it")
    for a, b in zip(en, it):
        assert b["answer"] == {"Yes": "ANS-Y", "No": "ANS-N"}[a["answer"]]
        assert it.score_answer(b["answer"], b) == 1.0
        assert b["metadata"]["is_valid"] == a["metadata"]["is_valid"]
        # premise "All humans are mortals" -> "ALL_SUBJECT-human STMT-all ALL_PREDICATE-mortal"
        for key in ("premise1", "premise2", "conclusion"):
            words = a["metadata"][key].split()
            q = {"All": "all", "No": "no"}.get(words[0], "some_not" if " are not " in a["metadata"][key] else "some")
            subj, pred = b["metadata"][key].split(f" STMT-{q} ")
            assert subj.startswith(f"{q.upper()}_SUBJECT-") and pred.startswith(f"{q.upper()}_PREDICATE-")


def test_knights_knaves_roles(tmp_path, monkeypatch):
    def edit(d):
        for i, r in enumerate(d["roles"]):
            for role, c in (("knight", "K"), ("knave", "V")):
                w = f"ROLE{i}{c}"
                r.update({role: w, role.capitalize(): w, f"{role}s": w + "S", f"{role.capitalize()}s": w + "S"})
                r[f"a_{role}"] = f"ART {w}"
                r[f"match_{role}"] = f"{w}|ALT{c}{i}"
        d["answer_person_is"] = "{name} MARK {role}"
        d["answer_list"] = "{head} LAST {last}."

    _fake_lang(tmp_path, monkeypatch, "knights_knaves", edit)
    en = reasoning_gym.create_dataset("knights_knaves", size=20, seed=42)
    it = reasoning_gym.create_dataset("knights_knaves", size=20, seed=42, language="it")
    for a, b in zip(en, it):
        assert b["metadata"]["names"] == a["metadata"]["names"]
        assert b["metadata"]["solution"] == a["metadata"]["solution"]
        assert it.score_answer(b["answer"], b) == 1.0
        i = b["metadata"]["knight_knave_terms"]["knight"][len("ROLE") : -1]
        names, sol = b["metadata"]["names"], b["metadata"]["solution"]
        alt = ", ".join(f"{n} is ALT{'K' if s else 'V'}{i}" for n, s in zip(names, sol))
        assert it.score_answer(alt, b) == 1.0
        wrong = ", ".join(f"{n} is ALT{'V' if s else 'K'}{i}" for n, s in zip(names, sol))
        assert it.score_answer(wrong, b) < 1.0
        assert it.score_answer(b["answer"].replace("ROLE", "XROLE"), b) == 0.0


def test_family_relationships_answer_words(tmp_path, monkeypatch):
    def edit(d):
        d["relationships"] = {k: f"REL-{k.upper()}" for k in d["relationships"]}

    _fake_lang(tmp_path, monkeypatch, "family_relationships", edit)
    en = reasoning_gym.create_dataset("family_relationships", size=20, seed=42)
    it = reasoning_gym.create_dataset("family_relationships", size=20, seed=42, language="it")
    for a, b in zip(en, it):
        assert b["metadata"] == a["metadata"]
        assert b["answer"] == f"REL-{a['answer'].upper()}"
        assert it.score_answer(b["answer"].lower(), b) == 1.0
        assert it.score_answer(a["answer"], b) == 0.0


def test_needle_haystack_lists(tmp_path, monkeypatch):
    def edit(d):
        d["verbs"] = [f"VERB-{v}" for v in d["verbs"]]
        d["subjects"] = [f"SUBJ{i}" for i, _ in enumerate(d["subjects"])]

    _fake_lang(tmp_path, monkeypatch, "needle_haystack", edit)
    en = reasoning_gym.create_dataset("needle_haystack", size=10, seed=42)
    it = reasoning_gym.create_dataset("needle_haystack", size=10, seed=42, language="it")
    for a, b in zip(en, it):
        assert b["answer"] == a["answer"]
        assert "VERB-" in b["question"] and "SUBJ" in b["question"]
        assert it.score_answer(b["answer"], b) == 1.0


def test_needle_haystack_refuses_merged_translations(tmp_path, monkeypatch):
    def edit(d):
        d["verbs"] = ["SAME"] * len(d["verbs"])

    _fake_lang(tmp_path, monkeypatch, "needle_haystack", edit)
    with pytest.raises(ValueError, match="share the translation"):
        reasoning_gym.create_dataset("needle_haystack", size=2, seed=42, language="it")


def test_emoji_mystery_non_english(tmp_path, monkeypatch):
    _fake_lang(tmp_path, monkeypatch, "emoji_mystery", lambda d: None)
    from reasoning_gym.i18n.sentences import load_sentences

    it = reasoning_gym.create_dataset("emoji_mystery", size=10, seed=42, language="it")
    pool = set(load_sentences("it"))
    for b in it:
        assert b["answer"] in pool
        assert it.decode(b["question"].split("emoji: ", 1)[1].split("\n", 1)[0]) == b["answer"]
        assert it.score_answer(b["answer"], b) == 1.0
