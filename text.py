"""Load the articles and turn words into numbers."""
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
TOPICS = ["business", "entertainment", "politics", "sport", "tech"]
LENGTH = 200  # words read from each article
PADDING, UNKNOWN = 0, 1


def load_articles():
    """Return the articles without repeats. A repeat could land in both training and test data."""
    return pd.read_csv(ROOT / "data" / "bbc-text.csv").drop_duplicates("text", ignore_index=True)


def split(articles):
    """Split into training (70%), validation (10%) and test (20%) articles."""
    rest, test = train_test_split(articles, test_size=0.2, stratify=articles["category"], random_state=42)
    train, validation = train_test_split(rest, test_size=0.125, stratify=rest["category"], random_state=42)
    return train, validation, test


def words(text):
    return re.findall(r"[a-z']+|\d+", text.lower())


class Vocabulary:
    """Gives a number to each of the most common words."""

    def __init__(self, known):
        self.known = list(known)
        self.numbers = {word: number for number, word in enumerate(self.known, start=2)}

    @classmethod
    def from_texts(cls, texts, size=5000):
        counts = Counter(word for text in texts for word in words(text))
        return cls(word for word, _ in counts.most_common(size))

    def __len__(self):
        return len(self.known) + 2

    def encode(self, text):
        """Return LENGTH numbers. Short articles are padded at the start."""
        numbers = [self.numbers.get(word, UNKNOWN) for word in words(text)[:LENGTH]]
        return [PADDING] * (LENGTH - len(numbers)) + numbers

    def tensors(self, articles):
        encoded = torch.tensor([self.encode(text) for text in articles["text"]])
        return encoded, torch.tensor([TOPICS.index(topic) for topic in articles["category"]])
