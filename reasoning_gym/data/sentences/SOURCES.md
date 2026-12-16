# Sentences: source and licence

Files `<lang>.tsv`: `id<TAB>username<TAB>text`, one sentence per line, in Tatoeba id order.
Built by `rlvr_tools/build_sentences.py` (filters are described in that script). Used only by
the non-English path of `sentence_reordering` (W6); English keeps the upstream text.

## Licence and attribution

Sentences from **Tatoeba** (https://tatoeba.org), licensed **CC BY 2.0 FR**
(https://creativecommons.org/licenses/by/2.0/fr/); some are also CC0. They are not covered by
the repository's Apache-2.0 licence. Attribution: each line keeps the Tatoeba sentence id
(`https://tatoeba.org/sentences/show/<id>`) and the contributor's username. Anyone who
redistributes these files, or data built from them, must keep that attribution.

Changes made to the source data: NFC, whitespace collapsed; kept only sentences with a username,
3-20 words, ending in `.`, `!` or `?` (Greek also `;`), no digits, every letter in the language's
CLDR 49 exemplar set (sr: Latin script; pt: pt_PT set, sentences may be pt-BR or pt-PT);
duplicates removed; at most 3,000 per language drawn with `Random(42)`.

Not checked: Tatoeba has no rule we found on machine-translated or AI-written sentences, and
many sentences are translations of other Tatoeba sentences (mostly English). Quality per
language is unreviewed.

## Downloads (2026-12-16)

Per-language exports `https://downloads.tatoeba.org/exports/per_language/<iso3>/<iso3>_sentences_detailed.tsv.bz2`.
Tatoeba rebuilds them weekly, so they cannot be pinned; the SHA-256 of each downloaded file and
the count of sentences kept are printed by the build script (run 2026-12-16, summary sha256
`e4bc49fd89b87cbf5fcced2343d6812a5f1fe1e1bcb101ec4929a7822872e61e`).

Sentences written per language: 3,000 everywhere except mt 467, bs 1,405, ga 1,756, sq 2,327, sl 2,653.
