# Word lists for W6 (survey, not decided)

Status: **survey only. Nothing downloaded, and no licence has been re-read at its primary file yet.**
W6 tasks need a word list or sentences per language (T6: the words are part of the problem).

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

## Decisions needed

1. Is CC BY-SA word data acceptable for the project? (It must be flagged per the hard rules.)
2. ga, mt, nn: leave W6 unsupported there, or look for more sources.
