# Architecture

```mermaid
flowchart LR
    Text["Input Text"] --> Tok["Tokenizer"]
    Tok --> IDs["Token IDs"]
    IDs --> Emb["Token Embeddings"]
    Emb --> QKV["Q / K / V Projection"]
    QKV --> Attn["Self-Attention"]
    Attn --> Pool["CLS Pooling"]
    Pool --> Cls["Classifier"]
    Cls --> Metrics["Accuracy / F1"]
    Attn --> Trace["Attention Trace"]
```

## Modules

| Module | File | Responsibility |
|---|---|---|
| Data | `data.py` | Build small labeled text dataset |
| Vectorizer | `vectorizer.py` | Tokenize and encode text |
| Math ops | `math_ops.py` | Dot product, softmax, sigmoid |
| Model | `model.py` | Embedding, Q/K/V projection, attention, classifier |
| Metrics | `metrics.py` | Accuracy and F1 |
| Experiment | `experiment.py` | Train classifier, evaluate, export traces |
| CLI | `cli.py` | Run baseline experiment |

