# rlvr-taskgen

**Multilingual, verifiable RL tasks for European languages.** A fork of
[Reasoning Gym](https://github.com/open-thought/reasoning-gym) (Apache-2.0) that adds a
`language` option to its procedural tasks, so the same generator can produce prompts in
English and 35 other European languages, each scored by the same code checker.

### What this fork is about

Each converted task takes a `language` option and reads its wording from
`reasoning_gym/i18n/templates/<task>/<lang>.yaml`. The English output stays identical to
upstream for the same seed, and the same seed gives the same problem in every language; both are
tested. Every template file records which model drafted it, which model checked it and who
reviewed it, so unreviewed wording is easy to spot.

For more, see [STATUS.md](STATUS.md) for what is done and what is open,
[I18N.md](I18N.md) for how to convert a task, and [WORDING.md](WORDING.md) for how the
wording is drafted and checked.

### Usage

```python
import reasoning_gym
data = reasoning_gym.create_dataset("basic_arithmetic", size=5, seed=42, language="it")
for item in data:
    print(item["question"])
    assert data.score_answer(item["answer"], item) == 1.0
```

Tasks not yet converted raise an error for a non-English `language`.

### Training with prime-rl

`envs/rlvr_taskgen_env/` is a [verifiers](https://github.com/PrimeIntellect-ai/verifiers)
environment. Install this fork, then `pip install -e envs/rlvr_taskgen_env`. One environment
per language (or language group) lets the trainer config set the mix; keep English in it:

```toml
[[orchestrator.train.env]]
id = "rlvr-taskgen-env"
name = "rlvr_en"
ratio = 1.0
args = { languages = ["en"], n = 200, seed = 42 }

[[orchestrator.train.env]]
id = "rlvr-taskgen-env"
name = "rlvr_it"
ratio = 1.0
args = { languages = ["it"], n = 200, seed = 42, min_level = 2 }
```

The reward is the task's own `score_answer` on the last `<answer>...</answer>` after the
reasoning. `min_level = 2` (default) leaves out flagged wording. The system message asking for
the `<answer>` tags is in the row's language when that translation exists
(`templates/system_prompt/`), English otherwise; `system_prompt = "en"` forces English. To freeze the rows for audit,
`rlvr_tools/export_jsonl.py` writes them to jsonl with a manifest (template hashes, git
commit, SHA-256); pass the file as `dataset_path`.

### Measuring the language gap

`rlvr_tools/eval_lang_gap.py` asks a model the same held-out problems (seed + 10,000,000, never
used for training) in every language and reports accuracy per language, the gap to English,
how often the `<answer>` tags are used, and (with fastText lid.176, CC BY-SA 3.0) whether the
model answers in the prompt's language. `--backend gold` is a CPU self-check.
`rlvr_tools/modal_eval.py` runs it on Modal GPUs for three pinned Qwen3 models.
`placeholder_copy.py` counts answers that copy the prompt's "answer here" text, and
`compare_lang_gap.py` puts several runs in one table.

First run: Qwen3 0.6B, 1.7B and 4B in thinking mode (temperature 0.6, top-p 0.95, top-k 20,
4,096 output tokens), 10 tasks, 5 items per task and language (1,735 items per model), lenient scoring:

| | 0.6B | 1.7B | 4B |
|---|---|---|---|
| English accuracy | 0.64 | 0.72 | 0.82 |
| mean gap to English (34 languages) | -0.143 | -0.023 | +0.006 |
| languages more than 0.10 below English | 15 | 8 | 1 (ga) |

- The gap shrinks with model size. At 1.7B it is in smaller languages (mt, ga, fi, sq, et, eu, is);
  at 4B only ga is clearly behind.
- At 0.6B much of the gap is format, not reasoning: in fi and et about 70% of answers copy the
  translated "answer here" placeholder instead of the answer. This is gone at 1.7B.
- All three models think in English whatever the prompt language.
- About 50 items per language: differences under about 0.1 are noise. These are small Qwen3
  models, not Prelude; the result says nothing yet about Prelude.

### Changes from upstream

Notice of changes under Apache-2.0 section 4(b). Forked from upstream commit
`1ac2f636792062624fcaa3a65dcf03772f79ca33` (0.1.26.dev0); `LICENSE` and `NOTICE.txt` are unchanged.

- **Task modules** (100 tasks): English strings moved unchanged into `templates/<task>/en.yaml`,
  a `language` config field added (default `"en"`), and non-English code paths added (word lists,
  NFC answer normalisation). Small refactors in `arc/board_format.py`, sokoban, number_sorting,
  advanced_geometry, power_function and aiw; none changes the English output.
- **System prompt**: `SYSTEM_PROMPTS["default"]` from `reasoning_gym/utils.py` copied unchanged into
  `templates/system_prompt/en.yaml` so it can be translated; `utils.py` is unchanged.
- **New**: `reasoning_gym/i18n/`, `rlvr_tools/`, `envs/rlvr_taskgen_env/` (prime-rl environment),
  `tests/test_i18n*.py`, `tests/test_rlvr_env_rows.py`, `tests/test_eval_lang_gap.py`, and data in
  `reasoning_gym/data/words/` (CC BY-SA 4.0) and `reasoning_gym/data/sentences/` (CC BY 2.0 FR;
  licences differ from the repo's, see each folder's `SOURCES.md`).
- **Also edited**: `pyproject.toml` (packages templates and data) and this README section.

Most non-English wording is model-drafted and **unreviewed**. Native speakers who want to review
a language are very welcome.

The original Reasoning Gym README follows.

---

<p align="center">
     <!-- title -->
        <h1 align="center"><img src="https://github.com/open-thought/reasoning-gym/raw/main/assets/icon.png" alt="Reasoning Gym Logo" style="vertical-align: bottom;" width="54px" height="40px"> Reasoning Gym</h1>
        <!-- teaser -->
        <p align="center">
            <img src="https://github.com/open-thought/reasoning-gym/raw/main/assets/examples.png" width="800px">
        </p>
        <!-- badges -->
        <p align="center">
            <a href="https://arxiv.org/abs/2505.24760" target="_blank" style="margin-right: 10px;">
                <img src="https://img.shields.io/badge/arXiv-2505.24760-b31b1b.svg?style=for-the-badge" alt="Paper PDF">
            </a>
            <a href="https://discord.gg/gpumode" target="_blank">
                <img src="https://dcbadge.limes.pink/api/server/gpumode?style=for-the-badge" alt="Discord Server">
            </a>
        </p>
</p>

## 🧠 About

**Reasoning Gym** is a community-created Python library of procedural dataset generators and algorithmically verifiable reasoning environments for training reasoning models with reinforcement learning (RL). The goal is to generate virtually infinite training data with adjustable complexity.

It currently provides **more than 100** tasks over many domains, including but not limited to _algebra_, _arithmetic_, _computation_, _cognition_, _geometry_, _graph theory_, _logic_, and many common _games_.

Some tasks have a single correct answer, while others, such as [Rubik's Cube](https://en.wikipedia.org/wiki/Rubik%27s_Cube) and [Countdown](<https://en.wikipedia.org/wiki/Countdown_(game_show)#Numbers_Round>), have many correct solutions. To support this, we provide a standard interface for procedurally verifying solutions.

## 🖼️ Dataset Gallery

In [GALLERY.md](https://github.com/open-thought/reasoning-gym/blob/main/GALLERY.md), you can find example outputs of all datasets available in `reasoning-gym`.

## ⬇️ Installation

The `reasoning-gym` package requires Python >= 3.10.

Install the latest published [package from PyPI](https://pypi.org/project/reasoning-gym/) via `pip`:

```
pip install reasoning-gym
```

_Note that this project is currently under active development, and the version published on PyPI may be a few days behind `main`._

## ✨ Quickstart

Starting to generate tasks using Reasoning Gym is straightforward:

```python
import reasoning_gym
data = reasoning_gym.create_dataset('leg_counting', size=10, seed=42)
for i, x in enumerate(data):
    print(f'{i}: q="{x['question']}", a="{x['answer']}"')
    print('metadata:', x['metadata'])
    # use the dataset's `score_answer` method for algorithmic verification
    assert data.score_answer(answer=x['answer'], entry=x) == 1.0
```

Output:

```
0: q="How many legs are there in total if you have 1 sea slug, 1 deer?", a="4"
metadata: {'animals': {'sea slug': 1, 'deer': 1}, 'total_legs': 4}
1: q="How many legs are there in total if you have 2 sheeps, 2 dogs?", a="16"
metadata: {'animals': {'sheep': 2, 'dog': 2}, 'total_legs': 16}
2: q="How many legs are there in total if you have 1 crab, 2 lobsters, 1 human, 1 cow, 1 bee?", a="42"
...
```

Use keyword arguments to pass task-specific configuration values:

```python
reasoning_gym.create_dataset('leg_counting', size=10, seed=42, max_animals=20)
```

Create a composite dataset containing multiple task types, with optional relative task weightings:

```python
from reasoning_gym.composite import DatasetSpec
specs = [
    # here, leg_counting tasks will make up two thirds of tasks
    DatasetSpec(name='leg_counting', weight=2, config={}),  # default config
    DatasetSpec(name='figlet_font', weight=1, config={"min_word_len": 4, "max_word_len": 6}),  # specify config
]
reasoning_gym.create_dataset('composite', size=10, seed=42, datasets=specs)
```

For the simplest way to get started training models with Reasoning Gym, we recommend using the `verifiers` library, which directly supports RG tasks. See `examples/verifiers` for details. However, RG data can be used with any major RL training framework.

The *cascade scorer* applies progressively lenient fallback matchers — string, numeric, and symbolic math — to reduce false negatives from formatting differences (LaTeX wrappers, casing, numeric representation). Install with `pip install reasoning-gym[scoring]` for symbolic math verification.

```python
from reasoning_gym import cascade_score

assert cascade_score(answer=r"\text{42}", expected="42") == 1.0
```

## 🔍 Evaluation

Instructions for running the evaluation scripts are provided in [eval/README.md](https://github.com/open-thought/reasoning-gym/blob/main/eval/README.md).

Evaluation results of different reasoning models will be tracked in the [reasoning-gym-eval](https://github.com/open-thought/reasoning-gym-eval) repo.

## 🤓 Training

The `training/` directory has full details of the training runs we carried out with RG for the paper. In our experiments, we utilise custom Dataset code to dynamically create RG samples at runtime, and to access the RG scoring function for use as a training reward. See `training/README.md` to reproduce our runs.

For a more plug-and-play experience, it may be easier to build a dataset ahead of time. See `scripts/hf_dataset/` for a simple script allowing generation of RG data and conversion to a HuggingFace dataset. To use the script, build your dataset configurations in the YAML. You can find a list of tasks and configurable parameters in [the dataset gallery](GALLERY.md). Then run `save_hf_dataset.py` with desired arguments.

The script will save each dataset entries as a row with `question`, `answer`, and `metadata` columns. The RG scoring functions expect the entry object from each row along with the model response to obtain reward values. Calling the scoring function is therefore simple:

```python
from reasoning_gym import get_score_answer_fn

for entry in dataset:
    model_response = generate_response(entry["question"])
    rg_score_fn = get_score_answer_fn(entry["metadata"]["source_dataset"])
    score = rg_score_fn(model_response, entry)
    # do something with the score...
```

## 👷 Contributing

Please see [CONTRIBUTING.md](CONTRIBUTING.md).

If you have ideas for dataset generators please create an issue here or contact us in the `#reasoning-gym` channel of the [GPU-Mode discord server](https://discord.gg/gpumode).

[![](https://dcbadge.limes.pink/api/server/gpumode?style=flat)](https://discord.gg/gpumode)


## 🚀 Projects Using Reasoning Gym

Following is a list of awesome projects building on top of Reasoning Gym:
- [Verifiers: Reinforcement Learning with LLMs in Verifiable Environments](https://github.com/willccbb/verifiers)
- [(NVIDIA) ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models](https://arxiv.org/abs/2505.24864)
- [(Nous Research) Atropos - an LLM RL Gym](https://github.com/NousResearch/atropos)
- [(PrimeIntellect) SYNTHETIC-2: a massive open-source reasoning dataset](https://www.primeintellect.ai/blog/synthetic-2)
- [(Gensyn) RL Swarm: a framework for planetary-scale collaborative RL](https://x.com/gensynai/status/1937917790922649669)
- [(Axon RL) GEM: a comprehensive framework for RL environments](https://github.com/axon-rl/gem)
- [(FAIR at Meta) OptimalThinkingBench: Evaluating Over and Underthinking in LLMs](https://github.com/facebookresearch/RAM/tree/main/projects/otb)
- [(Gensyn) Sharing is Caring: Efficient LM Post-Training with Collective RL Experience Sharing](https://arxiv.org/abs/2509.08721v1)
- [(MILA) Self-Evolving Curriculum for LLM Reasoning](https://arxiv.org/abs/2505.14970)
- [(MILA) Recursive Self-Aggregation Unlocks Deep Thinking in Large Language Models](https://rsa-llm.github.io)
- [(NVIDIA) BroRL: Scaling Reinforcement Learning via Broadened Exploration](https://arxiv.org/abs/2510.01180)
- [(NVIDIA) Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf)
- [(Apple) Multilingual Reasoning Gym: Multilingual Scaling of Procedural Reasoning Environments](https://arxiv.org/abs/2603.10793)
- [(Caltech) Actor-Curator: Online Curriculum Learning for Efficient RL Post-Training](https://arxiv.org/abs/2602.20532)


## 📝 Citation

If you use this library in your research, please cite the paper:

```bibtex
@misc{stojanovski2025reasoninggymreasoningenvironments,
      title={REASONING GYM: Reasoning Environments for Reinforcement Learning with Verifiable Rewards},
      author={Zafir Stojanovski and Oliver Stanley and Joe Sharratt and Richard Jones and Abdulhakeem Adefioye and Jean Kaddour and Andreas Köpf},
      year={2025},
      eprint={2505.24760},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2505.24760},
}
```

## ⭐️ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=open-thought/reasoning-gym&type=Date)](https://www.star-history.com/#open-thought/reasoning-gym&Date)
