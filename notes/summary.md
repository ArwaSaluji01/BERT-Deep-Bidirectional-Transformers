# Project Summary: Mini-BERT from Scratch

## Objective

Implement a compact BERT-style language model in PyTorch to understand the Transformer encoder, tokenization, and BERT's two pretraining objectives without using a pretrained BERT checkpoint.

## Implementation

- Custom WordPiece tokenizer
- Token, positional, and segment embeddings
- Four-layer Transformer encoder
- Multi-head self-attention and feed-forward blocks
- Dynamic Masked Language Modeling (MLM)
- Next Sentence Prediction (NSP)
- Joint MLM + NSP pretraining
- NSP evaluation, SST-2 fine-tuning, and NSP-off ablation

## Configuration

| Parameter | Value |
|---|---:|
| Hidden size | 256 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Intermediate size | 1,024 |
| Vocabulary size | 8,000 |
| Maximum sequence length | 128 |
| Pretraining epochs | 10 |
| Pretraining batch size | 16 |

Pretraining data: A subset of WikiText-103.

Downstream task: SST-2 sentiment classification.

## Results

### Pretraining

| Metric | Result |
|---|---:|
| Validation loss | 5.3378 |
| MLM validation loss | 4.9307 |
| NSP validation loss | 0.4072 |
| NSP validation accuracy | 81.39% |

The NSP validation set contains 5,719 negative and 5,707 positive examples. The model's accuracy exceeds the 50.00% random-chance reference and 50.05% majority-class baseline.

### SST-2 Fine-Tuning

| Model | Validation Accuracy |
|---|---:|
| Pretrained Mini-BERT | 70.64% |
| No-pretraining baseline | 68.46% |
| Difference | **+2.18 percentage points** |

Both configurations were fine-tuned for three epochs in the reported experiment.

### NSP-Off Ablation

| Setup | Final Validation MLM Loss |
|---|---:|
| NSP included | 4.9307 |
| NSP removed | 4.5148 |
| Difference (NSP-off minus NSP-on) | -0.4159 |

The NSP-off run had lower validation MLM loss in this experiment. This is an observed result, not a universal conclusion about the NSP objective.

## Key Takeaways

1. Implementing BERT-style pretraining requires coordinating tokenization, input construction, masking, attention, and multiple training objectives.
2. The model learned to distinguish the constructed NSP sentence pairs above simple baselines.
3. The pretrained model achieved a modest improvement over the no-pretraining baseline on the reported SST-2 validation comparison.
4. The ablation illustrates why training objectives should be investigated empirically rather than assumed to help every metric.

## Limitations

This is a resource-constrained educational implementation: the model and dataset are much smaller than the original BERT setup, the downstream experiment is limited to three epochs, and the results are not directly comparable to published BERT benchmarks.

## Reference

Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*.

https://arxiv.org/abs/1810.04805
