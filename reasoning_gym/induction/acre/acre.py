"""ACRE(Abstract Causal REasoning Beyond Covariation) dataset"""

# Culled and Adapted from https://github.com/WellyZhang/ACRE
# Licensed under GPL-3.0

from dataclasses import dataclass
from random import Random
from typing import Any, Optional

from reasoning_gym.factory import ProceduralDataset, register_dataset
from reasoning_gym.i18n import DEFAULT_LANGUAGE, load_templates, validate_language
from reasoning_gym.i18n.words import nfc

from .blicket import config_control, dist_control, final_parse, serialize
from .const import ALL_CONFIG_SIZE, ATTR_CONFIG_SIZE

DATASET_NAME = "acre"


# Create blicket questions
@dataclass
class ACREDatasetConfig:
    """Configuration for ACRE dataset generation"""

    train: int = 1  # The default is 1 for training, otherwise 0 for validation and testing
    size: int = 500  #  Split ratio = 6 : 2 : 2 -> IID : Comp : Sys
    seed: Optional[int] = None
    language: str = DEFAULT_LANGUAGE

    def validate(self) -> None:
        """Validate configuration parameters"""
        validate_language(DATASET_NAME, self.language)
        assert self.train in (0, 1), "train must be either 0 or 1"
        assert self.size > 0, "Dataset size must be positive."


class ACREDataset(ProceduralDataset):

    def __init__(self, config: ACREDatasetConfig):
        super().__init__(config, config.seed, config.size)
        self.questions = self._generate_questions()
        self.templates = load_templates(DATASET_NAME, config.language)
        self.prompt_template = self.templates["prompt_template"]

    def _generate_questions(self):
        """
        Generates questions of particular size
        """

        iid_size = int(0.6 * self.config.size)
        comp_size = int(0.2 * self.config.size)
        sys_size = self.config.size - (iid_size + comp_size)
        rng = Random(self.seed)
        iid_questions = config_control(iid_size, self.config.train, ALL_CONFIG_SIZE, "IID", rng)
        comp_questions = config_control(comp_size, self.config.train, ATTR_CONFIG_SIZE, "Comp", rng)
        sys_questions = dist_control(sys_size, self.config.train, "Sys", rng)

        questions = []
        questions.extend(iid_questions)
        questions.extend(comp_questions)
        questions.extend(sys_questions)
        rng.shuffle(questions)
        final_questions = final_parse(serialized_questions=serialize(questions))
        return final_questions

    def __getitem__(self, idx: int) -> dict:
        """Generate a single induction-based list function dataset"""
        input = self.questions[idx]
        examples = input["examples"]
        formatted_examples = ""
        for object in examples:
            input_ = ", ".join(self.templates["objects"][" ".join(x)] for x in object["input"])
            output = self.templates["labels"][object["output"]]
            if len(formatted_examples) > 0:
                formatted_examples += "\n"
            formatted_examples += f"{input_} → {output}"

        prompt_input = ", ".join(self.templates["objects"][" ".join(x)] for x in input["question"]["input"])
        labels = self.templates["labels"]
        answer = labels[input["question"]["output"]]
        question = self.prompt_template.format(examples=formatted_examples, input=prompt_input, **labels)
        return {
            "question": question,
            "answer": answer,
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
            },
        }

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        if self.config.language == DEFAULT_LANGUAGE:
            return super().score_answer(answer, entry)
        # Translated labels can contain one another (e.g. a negated form), so no partial credit for containment.
        if isinstance(answer, str) and nfc(answer.strip()).casefold() == nfc(entry["answer"]).casefold():
            return 1.0
        return 0.0


register_dataset(DATASET_NAME, ACREDataset, ACREDatasetConfig)
