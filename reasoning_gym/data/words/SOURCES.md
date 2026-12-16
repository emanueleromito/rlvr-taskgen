# Word lists: sources and licence

Files `<lang>.txt`: one word per line, most frequent first, 20,000 words per language.
Built by `rlvr_tools/build_wordlists.py` (filters are described in that script). These lists
are used only by the non-English path of the word tasks (W6); English keeps the upstream data.

## Licence

**These lists are derived data under CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/).
They are not covered by the repository's Apache-2.0 licence. Anyone who redistributes them, or
data built from them, must keep this attribution and the share-alike terms.

Changes made to the source data: words filtered by length (3-12), lower case, letters of the
language's CLDR 49 exemplar set, and frequency relative to English; cut to the first 20,000;
Greek final sigma restored. Frequencies are dropped (rank order kept).

## Sources

### wordfreq 3.1.1 (bg ca cs da de el es fi fr hu is it lt lv mk nb nl pl pt ro sk sl sv tr uk)

- Robyn Speer, *wordfreq*, version 3.1.1, https://github.com/rspeer/wordfreq.
  PyPI wheel sha256 `4b1c6ecffc6198be3396d5cf871c4423ca71c907c231348d352dd54d62b97473`.
  Code Apache-2.0; data files CC BY-SA 4.0 (licence section of the package metadata).
- wordfreq combines these sources (credits as its documentation asks):
  - Google Books Ngrams (http://books.google.com/ngrams) and Google Books Syntactic Ngrams.
  - The Leeds Internet Corpus, University of Leeds Centre for Translation Studies
    (http://corpus.leeds.ac.uk/list.html).
  - Wikipedia.
  - ParaCrawl, a multilingual Web crawl (https://paracrawl.eu).
  - OPUS OpenSubtitles 2018 (http://opus.nlpl.eu/OpenSubtitles.php), data from the
    OpenSubtitles project (http://www.opensubtitles.org/), used with attribution to OpenSubtitles.
  - SUBTLEX-US, SUBTLEX-UK, SUBTLEX-CH, SUBTLEX-DE and SUBTLEX-NL, created by Marc Brysbaert
    et al. SUBTLEX is freely available data.
  - Word statistics from Twitter and Reddit, as collected by wordfreq (no text republished).
- Citation: Robyn Speer. (2022). rspeer/wordfreq: v3.0 (v3.0.2). Zenodo.
  https://doi.org/10.5281/zenodo.7199437

### Hermit Dave FrequencyWords (bs hr sr et eu gl sq)

- Hermit Dave, *FrequencyWords*, https://github.com/hermitdave/FrequencyWords,
  commit `525f9b560de45753a5ea01069454e72e9aa541c6`, files `content/2018/<lang>/<lang>_50k.txt`.
  Code MIT; content CC BY-SA 4.0 (README).
- Built from OpenSubtitles 2018 (http://www.opensubtitles.org/) via OPUS.
- `sr` is Latin script (the script of the source file).

## Known limits

- No name filter and no offensive-word filter: lists contain proper names and may contain
  vulgar words.
- Frequency lists contain inflected forms, typos and subtitle noise.
- No list for ga, mt, nn (no source found).
