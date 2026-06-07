from __future__ import annotations

import csv
import json
from pathlib import Path

from .data import load_examples, split_examples
from .metrics import accuracy, best_threshold, f1_score
from .model import TinyTransformerClassifier
from .vectorizer import Vocabulary


def run_baseline(output_dir: Path) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    examples = load_examples()
    train, valid = split_examples(examples)
    vocab = Vocabulary().fit(train)
    model = TinyTransformerClassifier(vocab_size=len(vocab.token_to_id))

    train_ids = [vocab.encode(example.text) for example in train]
    train_labels = [example.label for example in train]
    encoded_train = [model.encode(ids)[0] for ids in train_ids]
    model.fit_classifier(encoded_train, train_labels)
    train_scores = [model.predict_proba(ids) for ids in train_ids]
    threshold = best_threshold(train_labels, train_scores)

    valid_ids = [vocab.encode(example.text) for example in valid]
    valid_labels = [example.label for example in valid]
    scores = [model.predict_proba(ids) for ids in valid_ids]
    result = {
        "accuracy": round(accuracy(valid_labels, scores, threshold), 4),
        "f1": round(f1_score(valid_labels, scores, threshold), 4),
        "threshold": round(threshold, 4),
        "vocab_size": float(len(vocab.token_to_id)),
        "train_examples": float(len(train)),
        "valid_examples": float(len(valid)),
    }

    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result.keys()))
        writer.writeheader()
        writer.writerow(result)
    with (output_dir / "attention_trace.json").open("w", encoding="utf-8") as handle:
        sample_ids = valid_ids[0]
        _, attention = model.encode(sample_ids)
        json.dump({"sample_token_ids": sample_ids, "cls_attention": attention[0]}, handle, indent=2)
        handle.write("\n")
    return result
