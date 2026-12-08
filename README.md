# Mini-BERT: BERT Pretraining from Scratch

A compact, educational implementation of the BERT pretraining pipeline using PyTorch. This project builds a BERT-style encoder from scratch and explores its two original pretraining objectives: **Masked Language Modeling (MLM)** and **Next Sentence Prediction (NSP)**.

The project goes beyond implementing the architecture: it evaluates NSP, fine-tunes the pretrained model on SST-2 sentiment classification, and compares it with a no-pretraining baseline.

> **Scope:** This is a small-scale learning and experimentation project, not a reproduction of the original BERT paper or a production-ready language model.

## Highlights

- Custom WordPiece tokenizer
- Token, positional, and segment embeddings
- Transformer encoder with multi-head self-attention
- Dynamic masking for MLM
- Positive and negative sentence-pair construction for NSP
- Joint MLM + NSP pretraining
- NSP validation evaluation and confusion matrix
- SST-2 downstream fine-tuning
- Pretrained vs. no-pretraining comparison
- NSP-off ablation experiment

## Architecture and Implementation

The model implements the central components of a BERT-style encoder:

- Token, positional, and segment embeddings
- Multi-head self-attention
- Feed-forward sublayers
- Residual connections and layer normalization
- GELU activation
- MLM prediction head
- NSP classification head

### Model Configuration

| Configuration | Value |
|---|---:|
| Hidden size | 256 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Intermediate size | 1,024 |
| Vocabulary size | 8,000 |
| Maximum sequence length | 128 |
| Pretraining epochs | 10 |
| Pretraining batch size | 16 |

The model is intentionally smaller than BERT Base to make the implementation and experiments more manageable.

## Dataset and Preprocessing

### Pretraining

The pretraining pipeline uses a subset of **WikiText-103**. The data is processed into documents and sentence pairs, then used to train a custom WordPiece tokenizer and construct model inputs.

Dataset: [WikiText-103 on Hugging Face](https://huggingface.co/datasets/Salesforce/wikitext)

The pipeline includes:

1. Loading a manageable subset of WikiText-103.
2. Splitting text into documents and sentences.
3. Training a custom WordPiece tokenizer.
4. Constructing positive and negative sentence pairs for NSP.
5. Adding `[CLS]` and `[SEP]` special tokens.
6. Applying dynamic masking for MLM.
7. Padding or truncating sequences to 128 tokens.

### Downstream Evaluation

The pretrained model is fine-tuned on the **SST-2 sentiment classification task**. A no-pretraining baseline is trained for comparison under the same reported three-epoch fine-tuning schedule.

## Pretraining Objectives

### 1. Masked Language Modeling (MLM)

Selected input tokens are used as prediction targets. The model learns to recover the original token from its bidirectional context.

The BERT-style masking policy is:

- 80% of selected tokens are replaced with `[MASK]`.
- 10% are replaced with a random token.
- 10% are left unchanged.

Special tokens are excluded from masking.

### 2. Next Sentence Prediction (NSP)

The model receives a pair of sentences and predicts whether the second sentence follows the first in the source text.

- **Positive pair:** The second sentence follows the first.
- **Negative pair:** The second sentence is sampled from another location.

NSP is trained as a binary classification objective alongside MLM.

## Results

### Pretraining

![Mini-BERT pretraining loss curves](assets/training_curves.png)

*Training and validation loss curves for combined pretraining, MLM, and NSP.*

| Metric | Result |
|---|---:|
| Validation loss | 5.3378 |
| MLM validation loss | 4.9307 |
| NSP validation loss | 0.4072 |
| NSP validation accuracy | 81.39% |

The loss curves show a consistent decline over the ten pretraining epochs.

The validation NSP set contains 11,426 examples, with a nearly balanced label distribution:

| NSP Label | Count |
|---|---:|
| Negative | 5,719 |
| Positive | 5,707 |

The random-chance reference is 50.00%, and the majority-class baseline is 50.05%. The model's 81.39% validation accuracy is above both references.

### NSP Confusion Matrix

![NSP validation confusion matrix](assets/nsp_confusion_matrix.png)

*Row-normalized NSP validation confusion matrix. Rows are actual labels; columns are predicted labels.*

| Actual Label | Predicted Not Next | Predicted Next |
|---|---:|---:|
| Not Next | 4,570 | 1,149 |
| Next | 977 | 4,730 |

### Downstream Task: SST-2 Sentiment Classification

The pretrained Mini-BERT model and a model trained without the pretraining stage were fine-tuned for three epochs.

![SST-2 validation accuracy comparison](assets/sst2_accuracy_comparison.png)

*Validation accuracy after three fine-tuning epochs.*

| Model | SST-2 Validation Accuracy |
|---|---:|
| Pretrained Mini-BERT | 70.64% |
| No-pretraining baseline | 68.46% |
| Absolute difference | **+2.18 percentage points** |

The pretrained model achieved a higher validation accuracy in this experiment. This is a small-scale comparison and should not be interpreted as a general performance claim about BERT pretraining.

### NSP-Off Ablation

The NSP objective was removed in a separate pretraining comparison, and the final validation MLM losses were compared.

![NSP ablation comparison](assets/nsp_ablation_comparison.png)

*Final validation MLM loss in the NSP-on and NSP-off runs.*

| Setup | Final Validation MLM Loss |
|---|---:|
| NSP included | 4.9307 |
| NSP removed | 4.5148 |
| NSP-off minus NSP-on | -0.4159 |

The NSP-off run recorded a lower MLM validation loss. This is an observation from the ablation performed here; it does not establish that NSP is harmful in general. Differences in training dynamics and experimental controls should be considered when interpreting the result.

## What This Project Demonstrates

- Building Transformer encoder components in PyTorch.
- Implementing a WordPiece tokenization and preprocessing pipeline.
- Training with two language-model pretraining objectives.
- Tracking and interpreting training and validation losses.
- Evaluating a binary sentence-pair objective with baselines and a confusion matrix.
- Fine-tuning a pretrained encoder on a downstream classification task.
- Comparing pretrained and no-pretraining setups.
- Using an ablation to investigate the behavior of a training objective.

## Limitations and Interpretation

- The model is much smaller than BERT Base.
- Pretraining uses a limited subset of WikiText-103.
- The vocabulary and maximum sequence length are reduced.
- Training duration and compute are limited.
- SST-2 results are from a small three-epoch experiment; no claim is made that this is a benchmark-level result.
- The NSP-off MLM loss comparison should be interpreted as an experiment-specific observation.
- The project is educational and is not intended for production deployment.

## Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/mini-bert-from-scratch.git
cd mini-bert-from-scratch
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Notebook

Open the notebook in Jupyter or Google Colab and execute the cells in order.

```bash
jupyter notebook
```

The notebook contains the data preparation, tokenizer training, model implementation, pretraining, evaluation, fine-tuning, and ablation workflow.

## Repository Structure

```text
mini-bert-from-scratch/
├── notebooks/
│   └── BERT-Deep Bidirectional Transformers.ipynb
├── assets/
│   ├── training_curves.png
│   ├── nsp_confusion_matrix.png
│   ├── sst2_accuracy_comparison.png
│   └── nsp_ablation_comparison.png
├──notes/
    ├──summary.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Research Reference

**BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding**

Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova

https://arxiv.org/abs/1810.04805

This project follows the central architectural and objective-level ideas of the paper while using a substantially reduced model and dataset scale. It is an independent educational implementation, not an exact reproduction.
