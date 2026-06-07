from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .math_ops import dot, sigmoid, softmax


@dataclass
class TinyTransformerClassifier:
    vocab_size: int
    dim: int = 12
    seed: int = 7

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        self.embeddings = [[rng.uniform(-0.2, 0.2) for _ in range(self.dim)] for _ in range(self.vocab_size)]
        self.query = [[rng.uniform(-0.2, 0.2) for _ in range(self.dim)] for _ in range(self.dim)]
        self.key = [[rng.uniform(-0.2, 0.2) for _ in range(self.dim)] for _ in range(self.dim)]
        self.value = [[rng.uniform(-0.2, 0.2) for _ in range(self.dim)] for _ in range(self.dim)]
        self.classifier = [rng.uniform(-0.2, 0.2) for _ in range(self.dim)]
        self.bias = 0.0

    def _linear(self, vector: list[float], matrix: list[list[float]]) -> list[float]:
        return [dot(vector, [row[col] for row in matrix]) for col in range(self.dim)]

    def encode(self, token_ids: list[int]) -> tuple[list[float], list[list[float]]]:
        vectors = [self.embeddings[token_id] for token_id in token_ids]
        queries = [self._linear(vector, self.query) for vector in vectors]
        keys = [self._linear(vector, self.key) for vector in vectors]
        values = [self._linear(vector, self.value) for vector in vectors]
        cls_query = queries[0]
        scores = [dot(cls_query, key) / math.sqrt(self.dim) for key in keys]
        attention = softmax(scores)
        pooled = [sum(weight * value[idx] for weight, value in zip(attention, values)) for idx in range(self.dim)]
        return pooled, [attention]

    def predict_proba(self, token_ids: list[int]) -> float:
        pooled, _ = self.encode(token_ids)
        return sigmoid(dot(pooled, self.classifier) + self.bias)

    def fit_classifier(self, encoded_rows: list[list[float]], labels: list[int], epochs: int = 120, lr: float = 0.8) -> None:
        for _ in range(epochs):
            for features, label in zip(encoded_rows, labels):
                pred = sigmoid(dot(features, self.classifier) + self.bias)
                error = pred - label
                for idx, value in enumerate(features):
                    self.classifier[idx] -= lr * error * value
                self.bias -= lr * error

