"""Build the English word list shared by spell_backward, word_ladder, group_anagrams, figlet_font and bf.

Source (CC0-1.0, stated by the Wikimedia Foundation: "All structured data (i.e. the main, Property,
Lexeme, and EntitySchema namespaces) is released into the public domain under Creative Commons Zero",
https://www.wikidata.org/wiki/Wikidata:Licensing):
- Wikidata lexemes dump 20261216,
  https://dumps.wikimedia.org/wikidatawiki/entities/20261216/wikidata-20261216-lexemes.json.gz
  (md5 3f0c648f4191f07837758d18848de2c7 from the dump's wikidata-20261216-md5sums.txt;
  sha256 8f2a07041fa48f0b3a2135c0d8480135fcc473bf76efee421b4ada1d503b56f5).
Offensive-word filter (only used to drop words, nothing from it is shipped):
- LDNOOBW English list, https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words
  @ 5faf2ba42d7b1c0977169ec3611df25a3c08eb13, file `en` (CC-BY-4.0).

Filters, in this order:
1. Lexeme language English (Q1860); lexical category noun, verb, adjective or adverb
   (Q1084, Q24905, Q34698, Q380057). Proper nouns, phrases, affixes, abbreviations categories are out.
2. Drop a lexeme if any of its senses carries a "language style" (P6191) of pejorative (Q545779),
   vulgar (Q1521634), profanity (Q184439) or disparaging (Q140638983).
3. Take the lemma and every form's English representation. Keep a word only if it is exactly
   [a-z] (so no capitals, hyphens, apostrophes, spaces, accents), has 3..12 letters, contains
   one of a e i o u y, and has no letter three times in a row.
4. Drop a lexeme with all its forms if any of its words is a one-word entry of the LDNOOBW English
   list or is in EXTRA_BLOCK (a short hand-written list of slurs and sexual-violence words, see the
   script). A blocked spelling stays out even if another lexeme has it.
Output: one word per line, sorted alphabetically (plain byte order), no duplicates.

Usage: python build_english_words.py --dump DIR_WITH_DUMP --ldnoobw FILE --out FILE [--seed 42]
Run it with `python -I` from a folder that holds no other .py files. The result is deterministic
(no randomness; --seed is accepted like in the other tools). Prints counts and the SHA-256 of the output.
"""

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

DUMP_NAME = "wikidata-20261216-lexemes.json.gz"
DUMP_SHA256 = "8f2a07041fa48f0b3a2135c0d8480135fcc473bf76efee421b4ada1d503b56f5"
LDNOOBW_SHA = "5faf2ba42d7b1c0977169ec3611df25a3c08eb13"
ENGLISH = "Q1860"
CATEGORIES = {"Q1084", "Q24905", "Q34698", "Q380057"}  # noun, verb, adjective, adverb
OFFENSIVE_STYLES = {"Q545779", "Q1521634", "Q184439", "Q140638983"}  # pejorative, vulgar, profanity, disparaging
MIN_LEN, MAX_LEN = 3, 12
# Slurs and sexual-violence words that LDNOOBW misses or lists only in another form; written by hand for
# this build (a blocklist, not shipped). Checked by grep on the output after the build.
EXTRA_BLOCK = set(
    "chink chinks gook gooks wop wops midget midgets retard retards retarded cripple cripples crippled "
    "spastic spastics gyp gyps gypsy gypsies paki jap japs kraut krauts redskin redskins injun injuns "
    "wetback wetbacks tranny trannies halfbreed rape raped rapes raping rapist rapists molest molested "
    "queer queers dago dagos spic spics kike kikes nigger niggers negro negros coon coons".split()
)
WORD = re.compile(r"[a-z]+")
TRIPLE = re.compile(r"(.)\1\1")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keep(word: str) -> bool:
    return (
        MIN_LEN <= len(word) <= MAX_LEN
        and WORD.fullmatch(word) is not None
        and any(c in "aeiouy" for c in word)
        and TRIPLE.search(word) is None
    )


def lexeme_words(lexeme: dict) -> list[str]:
    words = [lexeme["lemmas"][k]["value"] for k in lexeme["lemmas"] if k == "en"]
    for form in lexeme.get("forms", []):
        words.extend(r["value"] for k, r in form["representations"].items() if k == "en")
    return words


def has_offensive_sense(lexeme: dict) -> bool:
    for sense in lexeme.get("senses", []):
        for claim in sense.get("claims", {}).get("P6191", []):
            value = claim["mainsnak"].get("datavalue")
            if value and value["value"]["id"] in OFFENSIVE_STYLES:
                return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="folder holding " + DUMP_NAME)
    ap.add_argument("--ldnoobw", required=True, help="LDNOOBW `en` file at " + LDNOOBW_SHA)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dump = Path(args.dump) / DUMP_NAME
    got = sha256_file(dump)
    if got != DUMP_SHA256:
        sys.exit(f"dump sha256 {got} != pinned {DUMP_SHA256}")
    bad = {w.strip().lower() for w in Path(args.ldnoobw).read_text(encoding="utf-8").splitlines() if w.strip()}

    bad |= EXTRA_BLOCK

    n_en = n_cat = n_flagged = 0
    blocked: set[str] = set()
    words: set[str] = set()
    with gzip.open(dump, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if line in ("[", "]", ""):
                continue
            lexeme = json.loads(line)
            if lexeme.get("language") != ENGLISH:
                continue
            n_en += 1
            if lexeme["lexicalCategory"] not in CATEGORIES:
                continue
            n_cat += 1
            if has_offensive_sense(lexeme):
                n_flagged += 1
                continue
            forms = lexeme_words(lexeme)
            (blocked if any(w.lower() in bad for w in forms) else words).update(w for w in forms if keep(w))
    n_before = len(words | blocked)
    words -= blocked
    out = sorted(words)  # code-point order, no set iteration order involved
    text = "".join(w + "\n" for w in out)
    Path(args.out).write_bytes(text.encode("utf-8"))
    by_len = {n: sum(1 for w in out if len(w) == n) for n in range(MIN_LEN, MAX_LEN + 1)}
    print(f"english lexemes {n_en}; noun/verb/adj/adv {n_cat}; dropped for offensive style {n_flagged}")
    print(f"words after filters {n_before}; removed with a blocked form {n_before - len(out)}; written {len(out)}")
    print("by length", by_len)
    print("seed", args.seed, "(unused: deterministic)")
    print("sha256", hashlib.sha256(text.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
