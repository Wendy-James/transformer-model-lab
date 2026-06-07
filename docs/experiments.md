# Experiments

Run:

```bash
PYTHONPATH=src python scripts/run_experiment.py
```

Generated files:

- `experiments/baseline/metrics.csv`
- `experiments/baseline/attention_trace.json`

## Experiment Log

| Date | Experiment | Accuracy | F1 | Notes |
|---|---|---:|---:|---|
| 2026-06-07 | Tiny Transformer classifier baseline | 0.5000 | 0.5000 | Frozen attention, trained classifier head, threshold calibration |

## Next Experiments

1. Train attention parameters with PyTorch.
2. Add BERT fine-tuning.
3. Add attention heatmap.
4. Add LoRA-style adaptation comparison.
5. Add error analysis by sentence type.
