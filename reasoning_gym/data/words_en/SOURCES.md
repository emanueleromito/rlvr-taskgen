# English word list: source and licence

`words_en.txt`: one lower-case word per line, `a-z` only, 3 to 12 letters, sorted, no duplicates.
Used by `spell_backward`, `word_ladder` (3-5 letters, upper-cased on load), `group_anagrams`
(groups of 2 or more words with the same letters), `figlet_font` and `bf` (5-letter words).
Built by `rlvr_tools/build_english_words.py --seed 42` (pins the source, prints the SHA-256 of the output).

## Licence

**CC0-1.0.** The words come from Wikidata lexemes, and Wikidata states: "All structured data
(i.e. the main, Property, Lexeme, and EntitySchema namespaces) is released into the public domain under
Creative Commons Zero" (https://www.wikidata.org/wiki/Wikidata:Licensing, read 2026-12-21).

## Source

- Wikidata lexemes dump 2026-12-16, https://dumps.wikimedia.org/wikidatawiki/entities/20261216/wikidata-20261216-lexemes.json.gz
  (677,009,888 bytes; md5 `3f0c648f4191f07837758d18848de2c7` as listed by Wikimedia in the dump's md5sums;
  sha256 `8f2a07041fa48f0b3a2135c0d8480135fcc473bf76efee421b4ada1d503b56f5`).
- Open question: many of the 125,490 English lexemes cite an American Heritage Dictionary through
  "described by source" (P1343): 88,213 cite the 2nd college edition of 1982 (Q141528168) and 57,564 the new
  college edition of 1976 (Q141515608). Whether the words were taken from those books was not established.

## Filters

1. English lexemes (Q1860) of category noun, verb, adjective or adverb (114,392 of 125,490).
2. A lexeme is dropped if any sense has language style pejorative, vulgar, profanity or disparaging (83 lexemes).
3. Lemma and every form's English spelling; kept only if exactly `[a-z]`, 3-12 letters, one vowel (`aeiouy`),
   no letter three times in a row.
4. A lexeme is dropped with all its forms if any of them is a one-word entry of the LDNOOBW English list (CC-BY-4.0,
   https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words @ `5faf2ba42d7b1c0977169ec3611df25a3c08eb13`)
   or in a short hand-written slur and sexual-violence list inside the build script. 339 words removed,
   including harmless ones that share a form with a listed word ("finger").

Result: 117,428 words, sha256 `69f68993d5abd395c8459d3cd67fa3089fa7d9c46049c23ae995f5c9eb9aec3e`.

No frequency filter exists (the source has no frequencies), so rare words and some inflected forms of doubtful
standing are present. The offensive-word filter is best effort, not a guarantee.
