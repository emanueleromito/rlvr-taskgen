"""Build per-language word lists for the word tasks (sources: reasoning_gym/data/words/SOURCES.md).

Sources (both CC BY-SA 4.0 data; see reasoning_gym/data/words/SOURCES.md):
- wordfreq 3.1.1 wheel (sha256 4b1c6ecf...7473), files wordfreq/data/{large,small}_<lang>.msgpack.gz
- Hermit Dave FrequencyWords @ 525f9b560de45753a5ea01069454e72e9aa541c6, content/2018/<lang>/<lang>_50k.txt

Filters, per language, in frequency order:
1. NFC, length min_len..max_len, already lower case, every character in the CLDR 49 main exemplar
   set of the language (sr: sr_Latn, the script of the source; pt: pt_PT parent pt).
2. Drop the word if it is at least as frequent in English (wordfreq large_en) as in the language
   (a heuristic against English loanwords, names and subtitle noise).
3. Keep the first max_words words.
Greek: wordfreq stores final sigma as medial sigma; a word-final σ is turned back into ς.
No offensive-word filter and no name filter yet (decided: kept, docs/STATUS.md). ga, mt, nn: no source.

Usage: python rlvr_tools/build_wordlists.py [--wordfreq DIR] [--fw DIR] [--cldr DIR] [--out DIR]
       [--max-words N] [--min-len N] [--max-len N] [--seed 42]
Output: one file <lang>.txt per language (one word per line), a summary line per language,
then the sha256 of the summary. Deterministic (no randomness; --seed is accepted for the policy).
"""

import argparse
import gzip
import hashlib
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import msgpack

ROOT = Path(__file__).resolve().parent.parent

WORDFREQ = "bg ca cs da de el es fi fr hu is it lt lv mk nb nl pl pt ro sk sl sv tr uk".split()
FREQUENCYWORDS = "bs hr sr et eu gl sq".split()
NO_SOURCE = "ga mt nn".split()
CLDR_LOCALE = {"sr": "sr_Latn", "pt": "pt_PT"}
CLDR_PARENT = {"pt_PT": "pt", "nb": "no", "nn": "no"}


def exemplar(cldr: Path, lang: str) -> set:
    loc = CLDR_LOCALE.get(lang, lang)
    while loc:
        path = cldr / f"{loc}.xml"
        if path.exists():
            for el in ET.parse(path).iter("exemplarCharacters"):
                if el.get("type") is None and el.text and el.text != "↑↑↑":
                    body = el.text.strip()[1:-1]
                    body = re.sub(r"\{([^}]*)\}", lambda m: " ".join(m.group(1)), body)
                    chars = set()
                    for tok in body.split():
                        tok = tok.replace("\\", "")
                        if "-" in tok and len(tok) == 3:
                            chars.update(chr(c) for c in range(ord(tok[0]), ord(tok[2]) + 1))
                        else:
                            chars.update(unicodedata.normalize("NFC", tok))
                    return chars
        loc = CLDR_PARENT.get(loc)
    raise SystemExit(f"no CLDR exemplar set for {lang}")


def wordfreq_ranked(d: Path, lang: str):
    """(word, frequency) in frequency order from a wordfreq cBpack file."""
    path = d / f"large_{lang}.msgpack.gz"
    if not path.exists():
        path = d / f"small_{lang}.msgpack.gz"
    with gzip.open(path, "rb") as f:
        data = msgpack.load(f, raw=False)
    assert data[0].get("format") == "cB", data[0]
    for bucket, words in enumerate(data[1:]):
        freq = 10 ** (-bucket / 100)
        for w in words:
            yield w, freq


def frequencywords_ranked(d: Path, lang: str):
    rows = []
    for line in (d / f"{lang}_50k.txt").read_text(encoding="utf-8").splitlines():
        w, _, c = line.rpartition(" ")
        if w and c.isdigit():
            rows.append((w, int(c)))
    total = sum(c for _, c in rows)
    for w, c in rows:
        yield w, c / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wordfreq", default=str(ROOT / "_local/dl/wordfreq/x/wordfreq/data"))
    ap.add_argument("--fw", default=str(ROOT / "_local/dl/frequencywords"))
    ap.add_argument("--cldr", default=str(ROOT / "_local/cldr-49/main"))
    ap.add_argument("--out", default=str(ROOT / "reasoning_gym/data/words"))
    ap.add_argument("--max-words", type=int, default=20000)
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--langs", default=",".join(WORDFREQ + FREQUENCYWORDS))
    a = ap.parse_args()
    wf, fw, cldr, out = Path(a.wordfreq), Path(a.fw), Path(a.cldr), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    english = {}
    for w, fr in wordfreq_ranked(wf, "en"):
        english.setdefault(w, fr)

    lines = []
    for lang in a.langs.split(","):
        alphabet = exemplar(cldr, lang)
        src = wordfreq_ranked(wf, lang) if lang in WORDFREQ else frequencywords_ranked(fw, lang)
        kept, seen, n_in, n_alpha, n_en = [], set(), 0, 0, 0
        for w, fr in src:
            n_in += 1
            w = unicodedata.normalize("NFC", w)
            if lang == "el" and w.endswith("\u03c3"):
                w = w[:-1] + "\u03c2"  # wordfreq folds final sigma; restore it at word end
            if w in seen or not (a.min_len <= len(w) <= a.max_len) or w != w.lower():
                continue
            seen.add(w)
            if not set(w) <= alphabet:
                continue
            n_alpha += 1
            if english.get(w, 0.0) >= fr:
                n_en += 1
                continue
            kept.append(w)
            if len(kept) >= a.max_words:
                break
        body = "\n".join(kept) + "\n"
        (out / f"{lang}.txt").write_text(body, encoding="utf-8", newline="\n")
        sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        lens = sorted(len(w) for w in kept)
        line = (
            f"{lang} source={'wordfreq' if lang in WORDFREQ else 'frequencywords'} read={n_in} "
            f"alphabet_ok={n_alpha} dropped_english={n_en} kept={len(kept)} "
            f"median_len={lens[len(lens) // 2] if lens else 0} sha256={sha}"
        )
        print(line)
        lines.append(line)
    print("no_source=" + ",".join(NO_SOURCE))
    summary = "\n".join(lines).encode("utf-8")
    print(f"sha256={hashlib.sha256(summary).hexdigest()}")


if __name__ == "__main__":
    sys.exit(main())
