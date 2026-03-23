# Global-aware Efficient LLM Evaluation via Latent Factor Projection

This project implements a method for efficient LLM evaluation that uses latent factor projection to reconstruct full model evaluation results from a small subset of evaluated items. By learning the underlying latent structure in model-benchmark scoring patterns, it dramatically reduces the number of evaluations needed for new models.

## Overview

The pipeline has four stages:

1. **Latent factor decomposition** -- SVD on global benchmark scores to discover model capability dimensions.
2. **Text-to-latent coordinate prediction** -- A Ridge regression model maps item text (bag-of-words unigrams/bigrams) to latent coordinates.
3. **Subset selection** -- K-means clustering or random sampling in latent space picks a small, representative set of items.
4. **Score reconstruction** -- Full benchmark scores are predicted from the subset via ridge-regularized least squares.

## Required Data Format

> **All score matrices must be complete (no NaN / missing values). Scores must be in the range [0, 100].**

The `LatentFactorProjectionEvaluator.fit()` method requires the following inputs:

| Argument | Type | Shape | Description |
|----------|------|-------|-------------|
| `global_benchmark_scores` | `numpy.ndarray` | `(n_models, n_benchmarks)` | Scores of historical models on a set of global benchmarks. Values in **[0, 100]**. |
| `historical_item_scores` | `numpy.ndarray` | `(n_models, n_items)` | Scores of historical models on historical evaluation items. Values in **[0, 100]**. |
| `historical_item_texts` | `list[str]` | length `n_items` | Plain-text description/prompt for each historical evaluation item (space-separated tokens). |
| `target_item_texts` | `list[str]` (optional) | length `n_target_items` | Text descriptions for new target items whose scores you want to reconstruct. |

### Score matrix layout

```
                  benchmark_1  benchmark_2  ...  benchmark_B
model_1           72.5         85.1         ...  63.0
model_2           68.3         79.4         ...  71.2
  ...
model_M           74.1         82.7         ...  66.8
```

- **Rows** = models, **Columns** = benchmarks or evaluation items.
- Each cell is a score in **[0, 100]** (a logit transform is applied internally).

### Item text format

Each item text is a plain string of space-separated tokens describing the evaluation item. Example:

```
"reasoning_pos reasoning_level_3 reasoning_bin_p3 logic logic logic proof coding_neg ..."
```

### For reconstruction

After fitting, call `reconstruct_many()` with:

| Argument | Type | Shape | Description |
|----------|------|-------|-------------|
| `observed_score_matrix` | `numpy.ndarray` | `(n_new_models, subset_size)` | Scores of new models on the selected subset items. Values in **[0, 100]**. |
| `item_indices` | `numpy.ndarray` | `(subset_size,)` | Integer indices of the subset items within the target item list. |

Returns a `numpy.ndarray` of shape `(n_new_models, n_target_items)` with predicted scores for all target items.

## Installation

```bash
pip install numpy scikit-learn
```

## Quick Start

### Synthetic experiment

```bash
# Run with default settings
python run_synthetic_experiment.py

# Custom parameters with JSON output
python run_synthetic_experiment.py --seed 42 --latent-dim 8 --subset-size 15 --json
```

### Programmatic usage

```python
import numpy as np
from global_aware_eval import LatentFactorProjectionEvaluator

evaluator = LatentFactorProjectionEvaluator(latent_dim=5, subset_size=12)

evaluator.fit(
    global_benchmark_scores=global_scores,       # (n_models, n_benchmarks), values in [0,100]
    historical_item_scores=hist_item_scores,      # (n_models, n_items), values in [0,100]
    historical_item_texts=hist_item_texts,        # list[str], length n_items
    target_item_texts=target_texts,               # list[str], length n_target_items
)

selection = evaluator.select_subset(strategy="kmeans")

predicted = evaluator.reconstruct_many(
    observed_score_matrix=new_model_subset_scores,  # (n_new_models, subset_size)
    item_indices=selection.indices,
)
# predicted shape: (n_new_models, n_target_items)
```

## CLI Arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--seed` | 7 | Random seed |
| `--latent-dim` | 5 | Number of latent factors |
| `--subset-size` | 12 | Number of items in the evaluation subset |
| `--historical-models` | 96 | Number of historical models |
| `--new-models` | 24 | Number of new models to evaluate |
| `--global-benchmarks` | 40 | Number of global benchmarks |
| `--historical-items` | 320 | Number of historical evaluation items |
| `--target-items` | 120 | Number of target items to reconstruct |
| `--noise-scale` | 0.18 | Noise level in synthetic data |
| `--random-trials` | 10 | Number of random subset trials |
| `--json` | off | Output results as JSON |

## Evaluation Metrics

Reconstruction quality is measured by:

- **MAE** -- Mean Absolute Error
- **RMSE** -- Root Mean Squared Error
- **MAPE** -- Mean Absolute Percentage Error
- **R²** -- Coefficient of Determination
- **Correlation** -- Pearson correlation

## Project Structure

```
efficient_eval/
├── README.md
├── AGENTS.md
├── run_synthetic_experiment.py          # CLI entry point
├── global_aware_eval/
│   ├── __init__.py
│   ├── pipeline.py                      # LatentFactorProjectionEvaluator
│   ├── metrics.py                       # Regression metrics
│   └── synthetic.py                     # Synthetic data generation
└── tests/
    └── test_pipeline.py                 # Unit tests
```

## Running Tests

```bash
python -m pytest tests/ -v
```
