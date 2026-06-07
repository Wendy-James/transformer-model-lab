from __future__ import annotations

import re

from .data import TextExample


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class Vocabulary:
    def __init__(self, max_len: int = 8) -> None:
        self.max_len = max_len
        self.token_to_id = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2}

    def fit(self, examples: list[TextExample]) -> "Vocabulary":
        tokens = sorted({token for example in examples for token in tokenize(example.text)})
        for token in tokens:
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)
        return self

    def encode(self, text: str) -> list[int]:
        ids = [self.token_to_id["[CLS]"]]
        ids.extend(self.token_to_id.get(token, self.token_to_id["[UNK]"]) for token in tokenize(text))
        ids = ids[: self.max_len]
        return ids + [0] * (self.max_len - len(ids))

