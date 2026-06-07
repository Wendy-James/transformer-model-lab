# Transformer Model Lab

Transformer Model Lab is a lightweight deep-learning project focused on understanding Transformer internals through runnable code.

It implements:

- tokenization and vocabulary encoding
- token embeddings
- single-head self-attention over a `[CLS]` query
- pooled representation for text classification
- classifier training
- accuracy and F1 evaluation
- attention trace export

## Why This Project

Many candidates can call Transformer libraries. This project is designed to explain the model path itself: token IDs, embeddings, query/key/value projections, attention weights, pooled representation, classifier score, and evaluation.

## Quick Start

```bash
PYTHONPATH=src python -m transformer_model_lab.cli
PYTHONPATH=src python scripts/run_experiment.py
```

## Current Results

Results are generated into:

- `experiments/baseline/metrics.csv`
- `experiments/baseline/attention_trace.json`

| Accuracy | F1 | Threshold | Vocabulary Size |
|---:|---:|---:|---:|
| 0.5000 | 0.5000 | 0.2300 | 51 |

## Project Highlights

- Implements the Transformer attention path without external model APIs.
- Exports attention weights for explainable model analysis.
- Keeps the code small enough to discuss in interviews file by file.
- Adds threshold calibration for classification evaluation.
- Provides a path toward PyTorch Transformer, BERT fine-tuning, LoRA, and attention visualization.

## Optimization Plan

1. Add a PyTorch implementation with trainable Q/K/V projections.
2. Add BERT fine-tuning on a public text classification dataset.
3. Add attention heatmap visualization.
4. Add error analysis by input pattern.
5. Compare full fine-tuning with LoRA-style adaptation.
