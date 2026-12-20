"""Language codes a task may be rendered in.

ISO 639-1 codes from post-training-hub `configs/target-languages.yaml`
(source OpenEuroLLM/training-data-collection @ 62b1b63aed85ce6d92cf7a83ff6a5d9266f5704e).
That file lists 36 codes; the project text says 35 release languages (not reconciled).
"""

EU_OFFICIAL = "bg cs da de el en et fi fr ga hr hu it lv lt mt nl pl pt ro sk sl es sv".split()
CO_OFFICIAL = "ca eu gl".split()
CANDIDATES = "bs mk sq sr tr uk".split()
SCANDINAVIAN = "is nb nn".split()

RELEASE_LANGUAGES = frozenset(EU_OFFICIAL + CO_OFFICIAL + CANDIDATES + SCANDINAVIAN)

# Never allowed, even if a template file exists.
BANNED = frozenset({"ru", "ka"})

DEFAULT_LANGUAGE = "en"

# Extra codes accepted on request, each standing for a code above. OpenEuroLLM's language list
# has `no` (Norwegian); the wording here is per written form, `nb` (Bokmal) and `nn` (Nynorsk).
# An alias is not a release language: `languages="all"` and `available_languages` never list it.
ALIASES = {"no": "nb"}


def resolve_language(language):
    """The code whose wording is used for `language`: `ALIASES[language]`, else `language` unchanged."""
    return ALIASES.get(language, language) if isinstance(language, str) else language
