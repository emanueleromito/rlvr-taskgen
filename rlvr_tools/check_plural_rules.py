"""Check reasoning_gym/i18n/plural.py against the CLDR integer samples.

Reads CLDR `common/supplemental/plurals.xml` (default: _local/cldr-49/plurals.xml, tag
release-49, commit 96e54b273d2da4ec6fbad350ba19ff23fa24a588) and, for every release
language, checks that each `@integer` sample of each category maps to that category.
`pt` is checked against `pt_PT`. Also checks the rules on 0..`--upto` (plus a few millions) agree with the
categories listed in `CATEGORIES`. Prints PASS/FAIL and a SHA-256 of the report.

    python rlvr_tools/check_plural_rules.py [--xml PATH] [--upto 10000]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reasoning_gym.i18n.languages import RELEASE_LANGUAGES  # noqa: E402
from reasoning_gym.i18n.plural import CATEGORIES, category  # noqa: E402

CLDR_LOCALE = {"pt": "pt_PT"}


def parse_sample(tok: str) -> list[int]:
    tok = tok.strip()
    if not tok or tok in ("…", "..."):
        return []
    if "~" in tok:
        a, b = tok.split("~")
        return list(range(int(a), int(b) + 1))
    if "c" in tok or "e" in tok:
        mant, _, exp = tok.replace("e", "c").partition("c")
        if "." in mant:
            return []  # not an integer in compact form
        return [int(mant) * 10 ** int(exp)]
    return [int(tok)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=str(ROOT / "_local" / "cldr-49" / "plurals.xml"))
    ap.add_argument("--upto", type=int, default=10000)
    args = ap.parse_args()

    raw = Path(args.xml).read_bytes()
    tree = ET.fromstring(raw)
    rules: dict[str, dict[str, str]] = {}
    for plurals in tree.iter("plurals"):
        if plurals.get("type") != "cardinal":
            continue
        for pr in plurals.iter("pluralRules"):
            cats = {r.get("count"): (r.text or "") for r in pr.iter("pluralRule")}
            for loc in pr.get("locales", "").split():
                rules[loc] = cats

    lines, errors = [f"cldr_sha256={hashlib.sha256(raw).hexdigest()}"], 0
    for lang in sorted(RELEASE_LANGUAGES):
        loc = CLDR_LOCALE.get(lang, lang)
        if loc not in rules:
            lines.append(f"{lang}: ERROR no CLDR rules for '{loc}'")
            errors += 1
            continue
        checked, bad = 0, []
        for cat, text in rules[loc].items():
            if "@integer" not in text:
                continue
            ints = text.split("@integer", 1)[1].split("@decimal", 1)[0]
            for tok in ints.split(","):
                for n in parse_sample(tok):
                    checked += 1
                    got = category(lang, n)
                    if got != cat:
                        bad.append(f"{n}: want {cat} got {got}")
        nums = [*range(args.upto + 1), 1_000_000, 2_000_000, 10_000_000]
        seen = sorted({category(lang, n) for n in nums} | {"other"})
        if seen != sorted(CATEGORIES[lang]):
            bad.append(f"categories on 0..{args.upto} {seen} != CATEGORIES {sorted(CATEGORIES[lang])}")
        errors += len(bad)
        lines.append(
            f"{lang} ({loc}): samples={checked} categories={','.join(CATEGORIES[lang])} "
            f"{'OK' if not bad else 'ERRORS ' + '; '.join(bad[:5])}"
        )

    report = "\n".join(lines)
    print(report)
    print(f"{'PASS' if errors == 0 else 'FAIL'} languages={len(RELEASE_LANGUAGES)} errors={errors}")
    print("sha256", hashlib.sha256(report.encode("utf-8")).hexdigest())
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
