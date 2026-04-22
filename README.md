# The Self-Pruning Neural Network

A neural network that **learns to prune itself during training** using learnable sigmoid gates on every weight.

## Overview

Instead of pruning weights after training, this network learns *which weights to remove* as part of the training process itself. Each weight has a learnable gate score. When passed through sigmoid and penalized with an L1 sparsity loss, unimportant gates collapse toward zero — effectively removing those connections.

## Architecture

- **Dataset:** CIFAR-10 (50,000 train / 10,000 test)
- **Network:** 3-layer feedforward — `3072 → 512 → 256 → 10`
- **Custom Layer:** `PrunableLinear` — standard linear + learnable `gate_scores`
- **Loss:** `Total Loss = CrossEntropyLoss + λ × SparsityLoss`

## Key Components

| Component | Description |
|---|---|
| `PrunableLinear` | Custom linear layer with per-weight sigmoid gates |
| `SelfPruningNet` | 3-layer network built from `PrunableLinear` layers |
| `sparsity_loss()` | Normalized L1 norm of all gate values |
| `train_model()` | Training loop with separate param groups for gates |
| `evaluate_model()` | Reports test accuracy and sparsity level |

## Results

| Lambda (λ) | Test Accuracy | Sparsity Level |
|:----------:|:-------------:|:--------------:|
| 1e-02      | 52.79%        | 0.0%           |
| 1e-01      | 52.80%        | 0.3%           |
| 5e-01      | 53.87%        | 9.0%           |

Higher λ increases sparsity at the cost of accuracy. At λ=0.5, the network pruned 9% of weights while slightly *improving* accuracy, suggesting those connections were noise.

## Gate Distribution

![Gate Distributions](gate_distributions.png)

## How to Run

```bash
pip install -r requirements.txt
```

Then open `case_study_FINAL.ipynb` in Jupyter or Google Colab and run all cells.

## Requirements

- Python 3.8+
- GPU recommended (trained on T4)