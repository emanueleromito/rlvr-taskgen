"""Plural forms in non-English templates.

A template string may contain ICU-style plural blocks:

    "Rimuovi {n, plural, one {# regina} other {# regine}}."

`{n, plural, ...}` picks a branch from the integer value of `n` passed to `.format()`,
using the language's CLDR plural rules for integers. Inside a branch, `#` is the number
(it becomes `{n}`, so a literal `#` cannot appear in a branch) and other `{placeholders}`
work as usual; blocks do not nest. Only category names are
allowed as branch keys (no `=0` exact matches): the language's `CATEGORIES`; every block
must give its `REQUIRED` ones (always including `other`).

English templates never contain plural blocks: English output must stay identical to
upstream, so `load_templates` only wraps non-English strings that contain a block.

Rules: hand-written from CLDR 49 `common/supplemental/plurals.xml` (tag `release-49`,
commit 96e54b273d2da4ec6fbad350ba19ff23fa24a588; Unicode License v3), integers only
(v = 0, so n = i). `pt` uses the `pt_PT` rule (European Portuguese: 0 is "other").
Check against the CLDR samples: `rlvr_tools/check_plural_rules.py`.
"""
from __future__ import annotations

import re
from typing import Callable

__all__ = ["CATEGORIES", "REQUIRED", "PluralStr", "category", "expand", "find_blocks", "has_plural", "wrap"]


def _one_i1(n: int) -> str:  # i = 1 and v = 0  /  n = 1
    return "one" if n == 1 else "other"


def _romance_many(n: int) -> str:  # ca gl it pt_PT es (es: n = 1, same for integers)
    if n == 1:
        return "one"
    if n != 0 and n % 1_000_000 == 0:
        return "many"
    return "other"


def _fr(n: int) -> str:
    if n in (0, 1):
        return "one"
    if n != 0 and n % 1_000_000 == 0:
        return "many"
    return "other"


def _is_mk(n: int) -> str:
    return "one" if n % 10 == 1 and n % 100 != 11 else "other"


def _lv(n: int) -> str:
    if n % 10 == 0 or 11 <= n % 100 <= 19:
        return "zero"
    if n % 10 == 1 and n % 100 != 11:
        return "one"
    return "other"


def _ro(n: int) -> str:
    if n == 1:
        return "one"
    if n == 0 or (n != 1 and 1 <= n % 100 <= 19):
        return "few"
    return "other"


def _bs_hr_sr(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "one"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return "few"
    return "other"


def _sl(n: int) -> str:
    r = n % 100
    if r == 1:
        return "one"
    if r == 2:
        return "two"
    if r in (3, 4):
        return "few"
    return "other"


def _cs_sk(n: int) -> str:
    if n == 1:
        return "one"
    if 2 <= n <= 4:
        return "few"
    return "other"


def _pl(n: int) -> str:
    if n == 1:
        return "one"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return "few"
    return "many"


def _lt(n: int) -> str:
    if n % 10 == 1 and not 11 <= n % 100 <= 19:
        return "one"
    if 2 <= n % 10 <= 9 and not 11 <= n % 100 <= 19:
        return "few"
    return "other"


def _uk(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "one"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return "few"
    return "many"


def _mt(n: int) -> str:
    if n == 1:
        return "one"
    if n == 2:
        return "two"
    if n == 0 or 3 <= n % 100 <= 10:
        return "few"
    if 11 <= n % 100 <= 19:
        return "many"
    return "other"


def _ga(n: int) -> str:
    if n == 1:
        return "one"
    if n == 2:
        return "two"
    if 3 <= n <= 6:
        return "few"
    if 7 <= n <= 10:
        return "many"
    return "other"


RULES: dict[str, Callable[[int], str]] = {
    **{lang: _one_i1 for lang in ("de", "en", "et", "fi", "nl", "sv", "da",
                                  "bg", "el", "eu", "hu", "nb", "nn", "sq", "tr")},
    **{lang: _romance_many for lang in ("ca", "gl", "it", "pt", "es")},
    "fr": _fr,
    "is": _is_mk, "mk": _is_mk,
    "lv": _lv,
    "ro": _ro,
    **{lang: _bs_hr_sr for lang in ("bs", "hr", "sr")},
    "sl": _sl,
    "cs": _cs_sk, "sk": _cs_sk,
    "pl": _pl,
    "lt": _lt,
    "uk": _uk,
    "mt": _mt,
    "ga": _ga,
}

_ORDER = ("zero", "one", "two", "few", "many", "other")
# CATEGORIES: every integer category of the language, the allowed branch keys.
# REQUIRED: the ones reached by 0..999, which every plural block must give. The Romance
# "many" (exact millions only) is optional and falls back to "other". pl/uk: CLDR "other"
# is for decimals only, but every block still needs "other" so it never fails on a value.
CATEGORIES: dict[str, tuple[str, ...]] = {}
REQUIRED: dict[str, tuple[str, ...]] = {}
for _lang, _fn in RULES.items():
    _small = {_fn(k) for k in range(1000)} | {"other"}
    _all = _small | {_fn(k) for k in (1_000_000, 2_000_000)}
    CATEGORIES[_lang] = tuple(c for c in _ORDER if c in _all)
    REQUIRED[_lang] = tuple(c for c in _ORDER if c in _small)


def category(language: str, n: int) -> str:
    """CLDR plural category of the non-negative integer `n` in `language`."""
    if isinstance(n, bool) or not isinstance(n, int):
        if isinstance(n, float) and n.is_integer():
            n = int(n)
        elif isinstance(n, str) and n.isascii() and n.isdigit():
            n = int(n)  # some tasks pass counts as digit strings (manipulate_matrix degrees "180")
        else:
            raise TypeError(f"plural count must be an integer, got {n!r}")
    if language not in RULES:
        raise ValueError(f"no plural rules for language '{language}'")
    return RULES[language](abs(n))


_HEAD = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*plural\s*,", re.S)
_KEY = re.compile(r"\s*(zero|one|two|few|many|other)\s*\{")


def _match_brace(s: str, i: int) -> int:
    """Index of the `}` closing the `{` at s[i] (nested braces counted)."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    raise ValueError(f"unbalanced braces in template: {s!r}")


def find_blocks(s: str) -> list[tuple[int, int, str, dict[str, str]]]:
    """Top-level plural blocks in `s` as (start, end, count_var, {category: body})."""
    out = []
    i = 0
    while i < len(s):
        if s.startswith("{{", i) or s.startswith("}}", i):
            i += 2
            continue
        if s[i] != "{":
            i += 1
            continue
        m = _HEAD.match(s, i + 1)
        if not m:
            i += 1
            continue
        end = _match_brace(s, i)
        var, pos, branches = m.group(1), m.end(), {}
        while True:
            k = _KEY.match(s, pos)
            if not k:
                break
            open_ = k.end() - 1
            close = _match_brace(s, open_)
            if k.group(1) in branches:
                raise ValueError(f"plural block for '{var}' repeats '{k.group(1)}': {s!r}")
            branches[k.group(1)] = s[open_ + 1 : close]
            pos = close + 1
        if s[pos:end].strip():
            raise ValueError(f"bad plural block for '{var}' near {s[pos:end]!r}: {s!r}")
        if "other" not in branches:
            raise ValueError(f"plural block for '{var}' has no 'other' branch: {s!r}")
        out.append((i, end + 1, var, branches))
        i = end + 1
    return out


def has_plural(s: str) -> bool:
    return isinstance(s, str) and bool(find_blocks(s))


def expand(s: str, language: str, values: dict) -> str:
    """Replace each plural block by its branch for `values[var]`, with `#` -> `{var}`."""
    parts, last = [], 0
    for start, end, var, branches in find_blocks(s):
        if var not in values:
            raise KeyError(var)
        cat = category(language, values[var])
        body = branches.get(cat, branches["other"])
        if find_blocks(body):
            raise ValueError(f"nested plural blocks are not supported: {s!r}")
        parts.append(s[last:start])
        parts.append(body.replace("#", "{" + var + "}"))
        last = end
    parts.append(s[last:])
    return "".join(parts)


class PluralStr(str):
    """A template string whose `.format()` resolves plural blocks first."""

    language: str

    def __new__(cls, value: str, language: str):
        obj = super().__new__(cls, value)
        obj.language = language
        return obj

    def format(self, *args, **kwargs) -> str:  # noqa: A003
        return str.format(expand(str(self), self.language, kwargs), *args, **kwargs)

    def format_map(self, mapping) -> str:
        return str.format_map(expand(str(self), self.language, mapping), mapping)

    def __reduce__(self):
        return (PluralStr, (str(self), self.language))

    def __deepcopy__(self, memo):
        return self


def wrap(value, language: str):
    """Recursively turn strings with plural blocks into PluralStr (other values unchanged)."""
    if isinstance(value, str):
        return PluralStr(value, language) if has_plural(value) else value
    if isinstance(value, list):
        return [wrap(v, language) for v in value]
    if isinstance(value, dict):
        return {k: wrap(v, language) for k, v in value.items()}
    return value
