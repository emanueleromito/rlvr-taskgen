# Word lists for W6

Status: **CC BY-SA 4.0 word lists accepted 2026-12-16 (user), documented in
`reasoning_gym/data/words/SOURCES.md`.** Built and used; see "What is built" below. The survey
that led there follows it.
W6 tasks need a word list or sentences per language (T6: the words are part of the problem).

## What is built (2026-12-16)

- `reasoning_gym/data/words/<lang>.txt`: 20,000 words per language, most frequent first, for 32
  release languages: wordfreq 3.1.1 for 25, Hermit Dave FrequencyWords (commit `525f9b56`) for
  bs hr sr et eu gl sq. Built by `rlvr_tools/build_wordlists.py` (filters in the script;
  summary SHA-256 `9a9f70d2…`). Credits and licence: `reasoning_gym/data/words/SOURCES.md`.
- **ga, mt, nn have no list**: the word tasks raise `ValueError` there and get no templates.
- `reasoning_gym/i18n/words.py`: `has_words`, `load_words`, `nfc`.
- English keeps the upstream data files unchanged (identity holds).

Converted (English templates, non-English path uses the lists): spell_backward, letter_counting,
word_sequence_reversal, word_sorting, letter_jumble, group_anagrams, word_ladder; also
color_cube_rotation and acre (colour/object words are template keys, no list needed).

Per task, non-English path:
- **group_anagrams**: anagram groups (2+ words with the same sorted letters) from the list.
  Groups per language from 398 (sk) to 1459 (sr); English upstream has 30177.
- **word_ladder**: words of length 3-5 whose upper-case form keeps its length (drops `ß`
  words); alphabet = the letters of the list; start/end pairs drawn from the largest connected
  component of each length (without this, length 5 ran out of pairs in cs el hu pl sk uk). The
  scorer still accepts any valid word of the list. Turkish upper case maps i→İ, ı→I.
  Length-5 pair sets range from 147 (cs) to 2279 (is) words; mean chains at length 5 are
  9.6-18.4 vs 9.5 in English. Source: `rlvr_tools/probe_word_tasks.py --seed 42`, SHA-256
  `c67bf56b…`; all languages 50/50 gold answers score 1.0 at lengths 3, 4, 5.
- Answers are compared after NFC; Greek final sigma: `ς` and `σ` both accepted in spell_backward.
- Not converted: **figlet_font** (pyfiglet draws ASCII only), **sentence_reordering** (needs a
  licensed sentence source). caesar_cipher converted 2026-12-16 (see below).

## Decided 2026-12-16 (user)

- **caesar_cipher: A-Z shift only.** Non-English plain text is a random sequence of words from
  the language list, keeping only words written in a-z, so every letter is shifted. Not offered
  for bg, el, mk, uk (lists have no a-z words: other scripts) nor ga, mt, nn (no list).
  a-z words per list: from 34% (cs) to 100% (eu); bg, el, mk, uk 0.
- **ga, mt, nn: skipped for the list-based tasks for now.** No list found (see SOURCES.md);
  those three languages get no W6 list tasks. color_cube_rotation and acre need no list and
  stay open to all 35.
- **Names and offensive words: kept.** The lists are not filtered; prompts may show personal
  names, brand names or offensive words.

## Still open

1. Sentence source for sentence_reordering. Tatoeba read 2026-12-16 (downloads page and terms
   of use): sentences are CC BY 2.0 FR by default, part also CC0 (separate per-language CC0
   files, not for every language); attribution = the author's username (detailed export has a
   Username column, no licence column); no rule found on machine-translated or AI-written
   sentences (FAQ and guidelines not read). Counts on the stats page (no date shown) range from
   699 (mt), 1,760 (bs), 2,636 (sq), 3,103 (ga), 3,618 (sl) to 997,623 (it).
   **Adopted 2026-12-16 (user)** for sentence_reordering; usernames kept for attribution.
2. Upstream English files (`words3to10.txt`, `words.csv`, `anagrams.jsonl`) still have no
   recorded source or licence.

## acre and GPL-3.0 (read 2026-12-16)

Upstream `reasoning_gym/induction/acre/` says "Culled and Adapted from
https://github.com/WellyZhang/ACRE, Licensed under GPL-3.0". That repo's LICENSE is GPL-3.0
and its README has no separate licence for code or data. Its `src/dataset/blicket.py` and
`const.py` have the same classes (BlicketView, BlicketQuestion, OnOffOff, OnOnOff, serialize),
the same constant names and values, and its `src/render/data/all.json` the same 8 colours x
2 materials x 3 shapes = 48 objects. So the acre code is GPL-3.0-derived code inside an
Apache-2.0 repo. Not settled: whether the generated prompts carry any GPL obligation (not
legal advice; not read in the GPL FAQ). The task stays converted (English only in use).
**Decided 2026-12-16 (user): acre is left out of drafting**; no non-English templates.

## What upstream uses (`reasoning_gym/data/`)

| File | Tasks | Source / licence |
|---|---|---|
| `in_the_year_2889.txt` | letter_counting, letter_jumble, caesar_cipher, word_sorting, word_sequence_reversal, sentence_reordering, emoji_mystery | Project Gutenberg eBook (header in file); Gutenberg terms not re-read |
| `words3to10.txt` | spell_backward | unknown source and licence |
| `anagrams.jsonl` | group_anagrams, figlet_font | unknown source and licence |
| `words.csv` | word_ladder | unknown source and licence |
| colour enum in code | color_cube_rotation | hard-coded |

The repo's Apache-2.0 licence doesn't settle the licence of each data file. Under the "no
unspecified licence" rule this is an open point even for English.

## Candidates (all unverified until the licence file is read at a pinned version)

| Source | Coverage of the 36 | Licence (as reported) | Notes |
|---|---|---|---|
| wordfreq (rspeer), tag v3.2 `42233e6c` | 29; missing et ga mt eu gl sq nn | data CC BY-SA 4.0 (README); per-source NOTICE | frequency-ranked, inflected forms; includes Twitter/Reddit/OSCAR, so noisy; frozen around 2021 |
| Hermit Dave FrequencyWords (OpenSubtitles) | wider (adds et eu gl sq); missing ga mt nn | content CC BY-SA 4.0 | raw subtitle tokens; no tags, pin a commit |
| Leipzig Wortschatz | many | CC BY vs CC BY-NC unclear | words with lemma/POS, plus sentences; blocked until licence settled |
| Tatoeba export | many | per sentence, CC BY 2.0 FR or CC0 | simple sentences (sentence_reordering); per-sentence attribution |
| Universal Dependencies 2.19 | many | per treebank (BY, BY-SA, NC, GPL) | sentences and lemmas; filter to permissive treebanks |
| Hunspell / LibreOffice | many | per language, mostly GPL/LGPL/MPL | valid forms, no frequency; copyleft |
| Kaikki / wiktextract | many | Wiktionary CC BY-SA (unverified) | lemmas and tags (useful to drop vulgar words) |
| CLDR | n/a | n/a | has no colour names, as far as we know |

## Tentative route

- Words: wordfreq for its 29 languages, Hermit Dave for et eu gl sq; ga, mt and nn have no
  source yet. Both are CC BY-SA, which must be flagged and attributed.
- Filter: alphabetic only, length window, frequency cut, drop names and offensive words.
  No per-language blocklist found yet.
- Sentences: Tatoeba CC0/CC BY rows, or permissive UD treebanks.
- Colours: a short per-language list reviewed by native speakers (Claude must not write it, T11).
- word_ladder needs a same-length word graph per language. Feasibility is not checked.

## Decisions (survey time)

1. CC BY-SA word data: accepted 2026-12-16, documented.
2. ga, mt, nn: still open (above).
