from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextExample:
    text: str
    label: int


def load_examples() -> list[TextExample]:
    positive = [
        "rag retrieval improves answer quality",
        "agent verifier improves reliability",
        "transformer attention learns token relations",
        "recommendation ranking improves user experience",
        "model evaluation uses clear metrics",
        "feature engineering improves prediction quality",
        "attention model improves classification metrics",
        "retrieval ranking uses evaluation metrics",
    ]
    negative = [
        "random text lacks technical evidence",
        "unclear workflow reduces reliability",
        "poor ranking hurts user experience",
        "missing metrics weakens model evaluation",
        "unstructured notes are hard to verify",
        "shallow implementation limits interview discussion",
        "random workflow lacks evaluation quality",
        "unclear notes weaken classification reliability",
    ]
    return [TextExample(text, 1) for text in positive] + [TextExample(text, 0) for text in negative]


def split_examples(examples: list[TextExample]) -> tuple[list[TextExample], list[TextExample]]:
    positives = [example for example in examples if example.label == 1]
    negatives = [example for example in examples if example.label == 0]
    train = positives[:6] + negatives[:6]
    valid = positives[6:] + negatives[6:]
    return train, valid
