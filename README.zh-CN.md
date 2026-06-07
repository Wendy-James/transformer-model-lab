# Transformer Model Lab

Transformer Model Lab 是一个面向深度学习/模型理解方向的轻量项目，重点不是调用模型 API，而是用可运行代码拆解 Transformer 的核心路径。

当前实现：

- 文本分词与词表编码
- Token Embedding
- 基于 `[CLS]` 查询的单头 Self-Attention
- 池化表示与文本分类
- 分类器训练
- Accuracy / F1 评估
- Attention 权重导出

## 快速运行

```bash
PYTHONPATH=src python -m transformer_model_lab.cli
PYTHONPATH=src python scripts/run_experiment.py
```

## 当前实验结果

| Accuracy | F1 | Threshold | Vocabulary Size |
|---:|---:|---:|---:|
| 0.5000 | 0.5000 | 0.2300 | 51 |

## 面试价值

这个项目可以讲清楚：

- token id 如何进入 embedding
- Q/K/V projection 的作用
- attention weight 如何计算
- `[CLS]` 表示如何用于分类
- Accuracy 与 F1 如何评估分类效果
- 阈值校准如何影响分类指标
- 后续如何扩展到 BERT fine-tuning 和 LoRA
