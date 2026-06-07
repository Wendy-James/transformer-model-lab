# Interview Notes

## 60-Second Pitch

I built a lightweight Transformer model lab to explain the model path from tokenization to attention and classification. The project implements vocabulary encoding, token embeddings, Q/K/V projection, `[CLS]` self-attention pooling, classifier training, Accuracy/F1 evaluation, and attention trace export.

## STAR Version

Situation: Many Transformer projects only call pretrained APIs, which makes it difficult to explain model internals in interviews.

Task: Build a small runnable project that exposes the Transformer forward path and evaluation process.

Action: Implemented tokenization, embeddings, Q/K/V projections, attention weights, pooled representation, classifier training, metrics, and attention trace export.

Result: Delivered a project that demonstrates model understanding and provides a clear path toward PyTorch Transformer, BERT fine-tuning, LoRA, and attention visualization.

## Common Questions

### Why does attention divide by sqrt(d)?

The scaling prevents dot-product scores from becoming too large as dimension grows, which keeps softmax gradients more stable.

### Why use `[CLS]`?

The `[CLS]` representation acts as a sequence-level summary for classification tasks.

### What is the next improvement?

Train the attention block with PyTorch, fine-tune BERT on a public dataset, and compare full fine-tuning with parameter-efficient adaptation.

