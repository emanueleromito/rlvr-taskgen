"""Group all anagrams together in a list.

Anagram is a word formed by rearranging the letters of a different word, using all the original letters exactly once.

A popular Leetcode problem:
https://leetcode.com/problems/group-anagrams/description/
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from random import Random
from typing import Any, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..data import read_data_file
from ..factory import ProceduralDataset, register_dataset
from ..i18n import DEFAULT_LANGUAGE, load_templates, validate_language
from ..i18n.words import load_words, nfc

DATASET_NAME = "group_anagrams"


@dataclass
class GroupAnagramsConfig:
    """Configuration for Group Anagrams dataset generation"""

    min_anagram_groups: int = 2  # Minimum number of anagram groups present in the input
    max_anagram_groups: int = 10  # Maximum number of anagram groups present in the input
    min_words_per_group: int = 2  # Minimum number of words in a single anagram group
    max_words_per_group: int = 5  # Maximum number of words in a single anagram group

    size: int = 500  # Virtual dataset size
    seed: Optional[int] = None
    language: str = DEFAULT_LANGUAGE  # non-English: anagram groups from data/words/<language>.txt (T6)

    def validate(self):
        """Validate configuration parameters"""
        validate_language(DATASET_NAME, self.language)
        assert 2 <= self.min_anagram_groups <= self.max_anagram_groups, "Invalid number of anagram groups"
        assert 2 <= self.min_words_per_group <= self.max_words_per_group, "Invalid number of words per group"


class GroupAnagramsDataset(ProceduralDataset):
    """Generates Group Anagrams exercises with configurable difficulty"""

    def __init__(self, config: GroupAnagramsConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)
        self.templates = load_templates(DATASET_NAME, config.language)
        if config.language == DEFAULT_LANGUAGE:
            # anagram groups (2 or more words, same letters) of the shared English list; sorted keys, so deterministic
            groups = defaultdict(list)
            for word in read_data_file("words_en/words_en.txt").splitlines():
                groups["".join(sorted(word))].append(word)
            self.anagrams = [groups[key] for key in sorted(groups) if len(groups[key]) >= 2]
        else:  # T6: groups of the language's own words with the same letters, in frequency order
            groups = defaultdict(list)
            for word in load_words(config.language):
                groups["".join(sorted(word))].append(word)
            self.anagrams = [g for g in groups.values() if len(g) >= 2]

    def _get_anagram_words(self, rng: Random, num_groups: int) -> list[str]:
        """Generate a list of words with anagrams"""
        words = []
        for sample in rng.sample(self.anagrams, num_groups):
            num_words = min(len(sample), rng.randint(self.config.min_words_per_group, self.config.max_words_per_group))
            anagrams = rng.sample(sample, num_words)
            words.extend(anagrams)
        return words

    def _sort_nested_list(self, lst: list[list[str]]) -> list[list[str]]:
        """Sort a nested list of strings"""
        return sorted([sorted(sublist) for sublist in lst], key=lambda x: x[0] if x else "")

    def _group_anagrams(self, words: list[str]) -> list[list[str]]:
        """Group anagrams together"""

        def _codify(word):
            if self.config.language != DEFAULT_LANGUAGE:  # letters outside a-z
                return "".join(sorted(word))
            code = [0] * 26
            for c in word:
                code[ord(c) - ord("a")] += 1
            return tuple(code)

        res = defaultdict(list)
        for word in words:
            code = _codify(word)
            res[code].append(word)

        anagrams = list(res.values())
        return self._sort_nested_list(anagrams)

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        """Score a single Group Anagrams question"""
        reward = 0.0
        if answer is not None:
            try:
                answer = json.loads(answer)
                if self.config.language != DEFAULT_LANGUAGE:
                    answer = [[nfc(w) for w in group] for group in answer]
                oracle = entry["metadata"]["solution"]
                answer_str = json.dumps(self._sort_nested_list(answer))
                oracle_str = json.dumps(self._sort_nested_list(oracle))
                if answer_str == oracle_str:
                    reward = 1.0
                else:
                    reward = 0.01  # json parsable
            except Exception:
                reward = 0.0
        return reward

    def __getitem__(self, idx: int) -> dict:
        """Generate a single Group Anagrams question"""
        rng = Random(self.seed + idx)

        anagram_groups = min(
            len(self.anagrams), rng.randint(self.config.min_anagram_groups, self.config.max_anagram_groups)
        )
        words = self._get_anagram_words(rng, num_groups=anagram_groups)
        answer = self._group_anagrams(words)
        answer_str = json.dumps(answer)

        return {
            "question": self.templates["question_template"].format(words=json.dumps(words)),
            "answer": answer_str,
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "words": words,
                "solution": answer,
                "anagram_groups": anagram_groups,
                "difficulty": {
                    "anagram_groups": (self.config.min_anagram_groups, self.config.max_anagram_groups),
                    "words_per_group": (self.config.min_words_per_group, self.config.max_words_per_group),
                },
            },
        }


class GroupAnagramsCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(GroupAnagramsCurriculum.__name__, GroupAnagramsConfig)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="anagram_groups",
                levels=[5, 10, 50, 100],
                description="Number of anagram groups in the input",
                lower_field_name="min_anagram_groups",
                upper_field_name="max_anagram_groups",
                ensure_interval=True,
            ),
            RangeAttributeDefinition(
                name="words_per_group",
                levels=[2, 5, 10],
                description="Number of words in a single anagram group",
                lower_field_name="min_words_per_group",
                upper_field_name="max_words_per_group",
            ),
        )


register_dataset(DATASET_NAME, GroupAnagramsDataset, GroupAnagramsConfig, GroupAnagramsCurriculum)
