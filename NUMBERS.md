# Number policy (W5 / T4)

Status: **level 1 decided 2026-12-16** (user). Answer normalisation is still open. Applies to tasks that show or expect decimals, large numbers,
negative numbers, dates or times (wave W5 in `rlvr_tools/wording_waves.yaml`, and W7 notation).

## The problem

Upstream writes numbers the English way: `3.75`, `-12`, sometimes `1,234,567`. In 33 of the 36
release languages the decimal sign is a comma. Writing `3.75` inside an Italian sentence is
understandable but not natural; writing `3,75` changes what the scorer must accept.

CLDR 49 symbols per language (`rlvr_tools/cldr_number_symbols.py`, output
`_local/out/cldr_number_symbols.txt`, sha256 `4cdd27d2…5f59`):

| Decimal | Group | Languages |
|---|---|---|
| `.` | `,` | en, ga, mt |
| `,` | `.` | bs ca da de el es eu hr is it mk nl ro sl sr tr |
| `,` | no-break space (fr: narrow no-break space) | bg cs et fi fr gl hu lt lv nb nn pl pt sk sq sv uk |

CLDR minus is U+2212 (not ASCII `-`) for et eu fi hr lt nb nn sl sv. A model answering in those
languages may write `−5`.

## Levels

**Level 1 (decided 2026-12-16): numbers stay in upstream notation.**
- Problem text: every number exactly as upstream prints it (`3.75`, `-12`). Formatting stays in Python.
- Instruction: each non-English template says explicitly that the answer uses a decimal point and
  no thousands separators (task notes in `rlvr_tools/wording_tasks/<task>.yaml` tell the drafter).
- Scorer: unchanged. Contract 2 (same seed = same problem, same gold answer) holds trivially.
- Cost: the prompt mixes local wording with English-style numbers. Acceptable for RL (maths papers
  in many of these languages use the point too), but not fully natural.
- Optional, cheap, still scorer-safe: normalise the model's answer before scoring
  (U+2212 → `-`, strip NBSP/NNBSP) — only where it cannot change a correct/incorrect verdict.
  Not done yet: it would change upstream scoring, so it needs its own test and a decision.

**Level 2 (open decision): local notation.**
- Problem text renders numbers with the CLDR symbols of the language (`3,75`, `1 234 567`).
- Scorer accepts the local form (and probably also the point form), per language.
- Contract 2 still holds for the problem, but the scorer differs per language: needs a
  per-language scorer test, and care where `,` is also a list separator in the answer format
  (number_sorting, number_filtering answer lists like `['3.5', '-1.2']`).
- More natural; more code; risk of silently wrong rewards if the parser is ambiguous.

## Per-task notes

| Task | Issue | Level 1 handling |
|---|---|---|
| decimal_arithmetic, decimal_chain_sum, power_function, complex_arithmetic | decimals in problem and answer | point notation, instruction says so |
| number_format | the task *is* number formatting (T6) | keep upstream formats; candidate for W9 if wording can't explain them |
| number_sorting, number_filtering | answers are Python-style lists of number strings | list format and point stay; instruction says so |
| simple_geometry, advanced_geometry | decimals, degrees, coordinates | point notation |
| coin_flip | probabilities as fractions/decimals | point notation |
| time_intervals | time/date formats parsed by the scorer (T5/T7) | formats stay as upstream; instruction says so |
| calendar_arithmetic | weekday/month names: some answers are English weekday words (T5) | answer words stay English, instruction says so; shown names may become template keys |
| W7 algebra | expressions, `**`, `C`, variable names | notation stays as upstream in every language |

## Decisions

1. Done (2026-12-16): level 1 now. Level 2 can come later, as its own change with per-language scorer tests.
2. Open: whether to add answer normalisation (U+2212, NBSP) to the scorers of W5 tasks.
