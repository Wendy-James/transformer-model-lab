from __future__ import annotations


def accuracy(labels: list[int], scores: list[float], threshold: float = 0.5) -> float:
    preds = [1 if score >= threshold else 0 for score in scores]
    return sum(int(pred == label) for pred, label in zip(preds, labels)) / max(len(labels), 1)


def f1_score(labels: list[int], scores: list[float], threshold: float = 0.5) -> float:
    preds = [1 if score >= threshold else 0 for score in scores]
    tp = sum(1 for pred, label in zip(preds, labels) if pred == 1 and label == 1)
    fp = sum(1 for pred, label in zip(preds, labels) if pred == 1 and label == 0)
    fn = sum(1 for pred, label in zip(preds, labels) if pred == 0 and label == 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def best_threshold(labels: list[int], scores: list[float]) -> float:
    candidates = sorted(set(scores))
    if not candidates:
        return 0.5
    return max(candidates, key=lambda threshold: f1_score(labels, scores, threshold))
