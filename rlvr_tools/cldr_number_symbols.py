"""Print the CLDR decimal, group and minus symbols for the release languages.

Input: CLDR `common/main/<locale>.xml` files (default dir _local/cldr-49/main/, tag
`release-49`, commit 96e54b273d2da4ec6fbad350ba19ff23fa24a588). Locale inheritance:
locale -> parent (pt_PT -> pt, nb/nn -> no) -> root; the value "↑↑↑" means "inherit" and is skipped. Only the `latn` numbering system.
`pt` is read as `pt_PT` (same choice as plural.py).

Usage: python rlvr_tools/cldr_number_symbols.py [--dir DIR]
Output: one line per language, then sha256 of the output.
"""

import argparse
import hashlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from reasoning_gym.i18n.languages import RELEASE_LANGUAGES  # noqa: E402

CLDR_LOCALE = {"pt": "pt_PT"}
PARENT = {"pt_PT": "pt", "nb": "no", "nn": "no"}
FIELDS = ("decimal", "group", "minusSign")


def symbols(path):
    if not path.exists():
        return {}
    tree = ET.parse(path)
    out = {}
    for sym in tree.iter("symbols"):
        if sym.get("numberSystem") != "latn" or sym.get("alt"):
            continue
        for f in FIELDS:
            el = sym.find(f)
            if el is not None and el.text not in (None, "\u2191\u2191\u2191") and el.get("alt") is None:
                out.setdefault(f, el.text)
    return out


def resolve(loc, d):
    chain, cur = [], loc
    while cur:
        chain.append(cur)
        cur = PARENT.get(cur) or (cur.rsplit("_", 1)[0] if "_" in cur else None)
    chain.append("root")
    res = {}
    for c in chain:
        for k, v in symbols(d / f"{c}.xml").items():
            res.setdefault(k, v)
    return res


def show(ch):
    names = {" ": "NBSP", " ": "NNBSP", "−": "U+2212", "’": "U+2019", " ": "SPACE"}
    return names.get(ch, ch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "_local" / "cldr-49" / "main"))
    a = ap.parse_args()
    d = Path(a.dir)
    lines = []
    for lang in sorted(RELEASE_LANGUAGES):
        loc = CLDR_LOCALE.get(lang, lang)
        s = resolve(loc, d)
        lines.append(f"{lang} ({loc}): decimal={show(s.get('decimal'))} group={show(s.get('group'))} "
                     f"minus={show(s.get('minusSign'))}")
    text = "\n".join(lines)
    print(text)
    print("sha256=" + hashlib.sha256(text.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
