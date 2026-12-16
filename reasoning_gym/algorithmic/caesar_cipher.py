"""Caesar cipher task generator"""

import re
from dataclasses import dataclass
from random import Random
from typing import Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..data import read_data_file
from ..factory import ProceduralDataset, register_dataset
from ..i18n import DEFAULT_LANGUAGE, load_templates, validate_language
from ..i18n.words import load_words

DATASET_NAME = "caesar_cipher"


@dataclass
class CaesarCipherConfig:
    """Configuration for Caesar cipher task generation"""

    delimiter: str = "."  # Delimiter for splitting text into sentences
    min_words: int = 3  # Minimum words per sentence
    max_words: int = 20  # Maximum words per sentence
    min_rotation: int = 1  # Minimum Caesar rotation
    max_rotation: int = 25  # Maximum Caesar rotation
    seed: Optional[int] = None
    size: int = 500  # Virtual dataset size
    language: str = DEFAULT_LANGUAGE  # non-English: words a-z only from data/words/<language>.txt (T6)

    def validate(self) -> None:
        """Validate configuration parameters"""
        validate_language(DATASET_NAME, self.language)
        assert self.min_words > 0, "min_words must be positive"
        assert self.max_words >= self.min_words, "max_words must be >= min_words"
        assert 0 < self.min_rotation <= self.max_rotation < 26, "rotation must be in range [1,25]"


class CaesarCipherDataset(ProceduralDataset):
    """Generates Caesar cipher encryption/decryption tasks"""

    def __init__(self, config: CaesarCipherConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)

        self.templates = load_templates(DATASET_NAME, config.language)
        if config.language == DEFAULT_LANGUAGE:
            # Load and preprocess text
            text = read_data_file("in_the_year_2889.txt")

            # Split into sentences and filter
            sentences = [s.strip() for s in text.split(config.delimiter) if s.strip()]

            # Process each sentence
            self.valid_sentences = []
            for sentence in sentences:
                # Split into words and filter for alpha-only
                words = [w.upper() for w in sentence.split() if w.isalpha()]
                if self.config.min_words <= len(words) <= self.config.max_words:
                    self.valid_sentences.append(" ".join(words))
        else:
            # The shift runs over A-Z only (decided 2026-12-16): keep only words written in a-z,
            # so every letter of the text is shifted. Lists in other scripts have none: refused.
            self.words = [w.upper() for w in load_words(config.language) if re.fullmatch("[a-z]+", w)]
            if not self.words:
                raise ValueError(f"caesar_cipher: no a-z words for language '{config.language}' (A-Z shift only)")

    def _caesar_encrypt(self, text: str, rotation: int) -> str:
        """Apply Caesar cipher encryption with given rotation"""
        result = []
        for char in text:
            if char.isalpha():
                # Convert to 0-25 range, rotate, convert back to ASCII
                base = ord("A")
                rotated = (ord(char) - base + rotation) % 26
                result.append(chr(base + rotated))
            else:
                result.append(char)
        return "".join(result)

    def __getitem__(self, idx: int) -> dict:
        """Generate a single Caesar cipher task"""
        rng = Random(self.seed + idx)

        # Select random sentence and rotation
        if self.config.language == DEFAULT_LANGUAGE:
            sentence = rng.choice(self.valid_sentences)
        else:
            n = rng.randint(self.config.min_words, self.config.max_words)
            sentence = " ".join(rng.choice(self.words) for _ in range(n))
        num_words = len(sentence.split())
        rotation = rng.randint(self.config.min_rotation, self.config.max_rotation)

        # Generate cipher text
        cipher_text = self._caesar_encrypt(sentence, rotation)

        return {
            "question": self.templates["question_template"].format(cipher_text=cipher_text),
            "answer": sentence,
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "rotation": rotation,
                "cipher_text": cipher_text,
                "clear_text": sentence,
                "num_words": num_words,
                "difficulty": {
                    "words": (self.config.min_words, self.config.max_words),
                    "rotation": (self.config.min_rotation, self.config.max_rotation),
                },
            },
        }


class CaesarCipherCurriculum(BaseCurriculum):
    """Curriculum for Caesar cipher task generation"""

    def __init__(self):
        super().__init__(CaesarCipherCurriculum.__name__, CaesarCipherConfig)

        self._define_attributes(
            RangeAttributeDefinition(
                name="rotation",
                levels=[5, 15, 25, 50],
                description="Max rotation for cipher",
                lower_field_name="min_rotation",
                upper_field_name="max_rotation",
                ensure_interval=True,
            ),
            RangeAttributeDefinition(
                name="words",
                levels=[5, 15, 25, 50],
                description="Max number of words",
                lower_field_name="min_words",
                upper_field_name="max_words",
                ensure_interval=True,
            ),
        )


register_dataset(DATASET_NAME, CaesarCipherDataset, CaesarCipherConfig, CaesarCipherCurriculum)
