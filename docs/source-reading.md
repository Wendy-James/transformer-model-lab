# Source Reading Notes

## Reading Goal

This project is a source-level Transformer understanding lab. The goal is to explain the model path from text input to token IDs, embeddings, Q/K/V attention, pooled representation, classifier output, and thresholded prediction.

## Entry Points

| File | Responsibility |
|---|---|
| `src/transformer_model_lab/cli.py` | CLI entry for the baseline experiment |
| `scripts/run_experiment.py` | Reproducible experiment runner |
| `src/transformer_model_lab/experiment.py` | Training, validation, threshold search, and trace export |

## Core Model Files

| File | What To Explain In Interviews |
|---|---|
| `vectorizer.py` | Vocabulary building, tokenization, and ID conversion |
| `model.py` | Embeddings, attention path, pooling, and classification |
| `math_ops.py` | Softmax, dot products, and numeric helpers used by attention |
| `metrics.py` | Accuracy and F1 computation |
| `experiment.py` | Training loop, validation loop, threshold calibration, and attention trace output |

## Data Flow

```text
text samples
  -> tokenization and vocabulary IDs
  -> token embeddings
  -> Q/K/V self-attention
  -> pooled representation
  -> classifier score
  -> threshold calibration
  -> metrics and attention trace
```

## Interview Takeaways

- The project demonstrates model mechanics rather than only calling a pretrained API.
- Q/K/V attention can be explained from the actual forward path.
- Threshold calibration shows how model outputs become task decisions.
- Attention traces provide a bridge from implementation to model interpretability.
