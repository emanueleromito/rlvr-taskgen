# rlvr-taskgen

Code-checked RL tasks in the EU release languages, built to be used from OpenEuroLLM's Prelude
post-training. See [docs/OPENEUROLLM.md](docs/OPENEUROLLM.md).

This is a fork of [Reasoning Gym](https://github.com/open-thought/reasoning-gym) (Apache-2.0, by the
Open-Thought community; paper: [arXiv 2505.24760](https://arxiv.org/abs/2505.24760)). The fork adds a
`language` option to its procedural tasks: the same generator writes the problem in English or in
other European languages, and the same code checker scores the answer. The licence stays Apache-2.0
(`LICENSE`, `NOTICE.txt`). Changes from upstream: [CHANGES.md](CHANGES.md).

## Licence scope

Each task is labelled with the most restrictive licence among its sources (code and data); the
labels are in `reasoning_gym/licences.yaml`. `unknown` means no clear licence was found for a
source. The environment argument `licence_scope` is `"allowlisted"` (default) or `"all"`.

OpenEuroLLM's data policy admits only data under an exact licence allow-list for final
training: Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, ISC, CC0-1.0, CC-BY-4.0, CDLA-Permissive-2.0. So the
default task set keeps only tasks whose sources are all on that list.

Full tables: [docs/REFERENCE.md](docs/REFERENCE.md).

## Languages

`languages="all"` gives 36 codes: bg bs ca cs da de el en es et eu fi fr ga gl hr hu is it lt lv mk
mt nb nl nn pl pt ro sk sl sq sr sv tr uk. OpenEuroLLM's list has 35 and uses `no` (Norwegian) where this repo
has `nb` (Bokmål) and `nn` (Nynorsk), the two written forms of Norwegian. `no` is accepted as an
alias of `nb`: same items, rows carry `info.lang="no"` and `info.wording_lang="nb"`. It is not part
of `"all"`, and asking for `no` and `nb` together raises.

Non-English wording is model-drafted and **unreviewed** by native speakers.
Native speakers who want to review a language are welcome. The default `min_level=2` leaves out
wording that the model check flagged, and six languages (eu, ga, is, lv, mt, sk) get the English
answer-format instruction because their translation was flagged. Details:
[docs/REFERENCE.md](docs/REFERENCE.md), [docs/LIMITS.md](docs/LIMITS.md).

Two invariants, both tested:

1. English output is identical to upstream for the same seed, except for the few tasks fixed on purpose
   (listed in [CHANGES.md](CHANGES.md)).
2. The same seed gives the same problem in every language; only the wording changes.

## Install

The distribution is `rlvr-taskgen` 0.2.0 (import package `reasoning_gym`). It is not on PyPI:
install it from a checkout or a built wheel.

```
pip install .                    # from the repo root
pip install '.[zebra]'           # only for zebra_puzzles, which needs pycosat
```

`pycosat` is optional because it does not build on Windows. The prime-rl environment is a second
package, see [envs/rlvr_taskgen_env/README.md](envs/rlvr_taskgen_env/README.md).

## Quick use

Export a fixed set of rows once, then give the directory to the environment as `dataset_path`:

```
python rlvr_tools/export_jsonl.py --languages it,de --n 100 --seed 42 --out my_export
```

```toml
[[orchestrator.train.env]]
id = "rlvr-taskgen-env"
name = "rlvr_multi"

[orchestrator.train.env.args]
dataset_path = "/path/to/my_export"
```

The export writes `rows.jsonl` and `manifest.json`. The environment checks the file against the
manifest when it loads. To use a task directly in Python:

```python
import reasoning_gym
data = reasoning_gym.create_dataset("basic_arithmetic", language="it", size=5, seed=42)
for x in data:
    print(x["question"])
    assert data.score_answer(answer=x["answer"], entry=x) == 1.0
```

## More

- [docs/INDEX.md](docs/INDEX.md)
- [envs/rlvr_taskgen_env/README.md](envs/rlvr_taskgen_env/README.md)
