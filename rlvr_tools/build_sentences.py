"""Build per-language sentence files for sentence_reordering (sources: reasoning_gym/data/sentences/SOURCES.md).

Source: Tatoeba per-language exports, `https://downloads.tatoeba.org/exports/per_language/
<iso3>/<iso3>_sentences_detailed.tsv.bz2` (columns: id, lang, text, username, added, modified).
Licence: CC BY 2.0 FR (some sentences also CC0); attribution = sentence id + username, kept in
every output line. Tatoeba exports are rebuilt weekly and cannot be pinned: the script records
the SHA-256 of each downloaded file (see reasoning_gym/data/sentences/SOURCES.md).

Filters, per language:
1. NFC, whitespace collapsed; a username is required (attribution).
2. min_words..max_words whitespace tokens; ends in . ! ? (or the Greek question mark ;).
3. Every letter, lower-cased, is in the CLDR 49 main exemplar set of the language
   (same sets as build_wordlists.py; sr: sr_Latn, pt: pt_PT). Drops other scripts and foreign names
   with letters outside the alphabet.
4. No digits (numbers would bring the number policy into the task).
5. Distinct text; sorted by id; at most max_sentences drawn with Random(seed) and written in id order.

Usage: python rlvr_tools/build_sentences.py [--dl DIR] [--cldr DIR] [--out DIR] [--langs a,b]
       [--max-sentences N] [--min-words N] [--max-words N] [--seed 42] [--download]
Output: <lang>.tsv (id, username, text) per language, a summary line per language, and the
sha256 of the summary.
"""

import argparse
import bz2
import hashlib
import random
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rlvr_tools"))
from build_wordlists import exemplar  # noqa: E402  same CLDR sets as the word lists

ISO3 = {
    "bg": "bul",
    "bs": "bos",
    "ca": "cat",
    "cs": "ces",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "es": "spa",
    "et": "est",
    "eu": "eus",
    "fi": "fin",
    "fr": "fra",
    "ga": "gle",
    "gl": "glg",
    "hr": "hrv",
    "hu": "hun",
    "is": "isl",
    "it": "ita",
    "lt": "lit",
    "lv": "lvs",
    "mk": "mkd",
    "mt": "mlt",
    "nb": "nob",
    "nl": "nld",
    "nn": "nno",
    "pl": "pol",
    "pt": "por",
    "ro": "ron",
    "sk": "slk",
    "sl": "slv",
    "sq": "sqi",
    "sr": "srp",
    "sv": "swe",
    "tr": "tur",
    "uk": "ukr",
}
URL = "https://downloads.tatoeba.org/exports/per_language/{c}/{c}_sentences_detailed.tsv.bz2"
END = (".", "!", "?", ";")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keep(text: str, letters: set, lang: str, min_w: int, max_w: int) -> bool:
    n = len(text.split())
    if not (min_w <= n <= max_w):
        return False
    if not text.endswith(END + ((";",) if lang == "el" else ())):
        return False
    if any(ch.isdigit() for ch in text):
        return False
    for ch in text:
        if ch.isalpha() and ch.lower() not in letters and unicodedata.normalize("NFC", ch.lower()) not in letters:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl", default=str(ROOT / "_local/dl/tatoeba"))
    ap.add_argument("--cldr", default=str(ROOT / "_local/cldr-49/main"))
    ap.add_argument("--out", default=str(ROOT / "reasoning_gym/data/sentences"))
    ap.add_argument("--langs", default=",".join(sorted(ISO3)))
    ap.add_argument("--max-sentences", type=int, default=3000)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--download", action="store_true", help="fetch missing exports")
    a = ap.parse_args()
    dl, out, cldr = Path(a.dl), Path(a.out), Path(a.cldr)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for lang in a.langs.split(","):
        code = ISO3[lang]
        src = dl / f"{code}_sentences_detailed.tsv.bz2"
        if not src.exists():
            if not a.download:
                raise SystemExit(f"missing {src} (use --download)")
            dl.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(URL.format(c=code), headers={"User-Agent": "rlvr-taskgen"})
            with urllib.request.urlopen(req) as r, open(src, "wb") as f:
                f.write(r.read())
        letters = exemplar(cldr, lang)
        rows, seen, total = [], set(), 0
        with bz2.open(src, "rt", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                total += 1
                sid, text, user = parts[0], parts[2], parts[3]
                if not user or user == "\\N":
                    continue
                text = " ".join(unicodedata.normalize("NFC", text).split())
                if text in seen or not keep(text, letters, lang, a.min_words, a.max_words):
                    continue
                seen.add(text)
                rows.append((int(sid), user, text))
        rows.sort()
        kept = len(rows)
        if kept > a.max_sentences:
            rows = sorted(random.Random(a.seed).sample(rows, a.max_sentences))
        dest = out / f"{lang}.tsv"
        with open(dest, "w", encoding="utf-8", newline="\n") as f:
            for sid, user, text in rows:
                f.write(f"{sid}\t{user}\t{text}\n")
        line = (
            f"{lang} src={src.name} src_sha256={sha256(src)} rows={total} passed={kept} "
            f"written={len(rows)} out_sha256={sha256(dest)}"
        )
        print(line)
        summary.append(line)
    print("sha256=" + hashlib.sha256("\n".join(summary).encode()).hexdigest())


if __name__ == "__main__":
    main()
