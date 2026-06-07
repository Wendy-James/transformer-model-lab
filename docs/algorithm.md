# Algorithm Notes

## Transformer Attention Path

The project implements the core attention flow:

```text
token ids -> embeddings -> Q/K/V projections -> attention scores -> softmax -> weighted value sum
```

## Self-Attention

For the `[CLS]` token query:

```text
score_i = Q_cls · K_i / sqrt(d)
attention = softmax(scores)
pooled = sum(attention_i * V_i)
```

The pooled representation is passed into a sigmoid classifier.

## Training Flow

The current version freezes the randomly initialized attention block and trains the classifier head. This keeps the implementation lightweight and makes the forward path easy to inspect.

Future versions should train Q/K/V and embeddings with a deep-learning framework.

## Threshold Calibration

The classifier selects a decision threshold on the training split by maximizing F1, then evaluates the selected threshold on the validation split. This makes the classification decision explicit and easy to discuss.

## Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Percentage of correct predictions |
| F1 | Balance between precision and recall |
| Threshold | Decision boundary for converting scores into labels |
| Attention trace | Token-level contribution pattern from `[CLS]` |
