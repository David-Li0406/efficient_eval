#!/usr/bin/env python3
"""Fit LatentFactorProjectionEvaluator on preprocessed benchmark tables and report reconstruction metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from global_aware_eval import (  # noqa: E402
    LatentFactorProjectionEvaluator,
    compute_regression_metrics,
)
from global_aware_eval.benchmark_io import load_tables_npz, split_tasks  # noqa: E402


def coordinate_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def evaluate_strategy(
    evaluator: LatentFactorProjectionEvaluator,
    target_item_scores: np.ndarray,
    strategy: str,
    random_trials: int,
    oracle_target_coords: np.ndarray | None = None,
) -> dict[str, float]:
    metrics_per_trial: list[dict[str, float]] = []

    for trial_idx in range(random_trials):
        selection = evaluator.select_subset(
            strategy=strategy,
            target_item_coords=oracle_target_coords,
            random_state=evaluator.random_state + trial_idx,
        )
        predictions = evaluator.reconstruct_many(
            observed_score_matrix=target_item_scores[:, selection.indices],
            item_indices=selection.indices,
            target_item_coords=oracle_target_coords,
        )
        metrics = compute_regression_metrics(target_item_scores, predictions)
        metrics["subset_size"] = float(len(selection.indices))
        metrics_per_trial.append(metrics)

        if strategy != "random":
            break

    return {key: float(np.mean([trial[key] for trial in metrics_per_trial])) for key in metrics_per_trial[0]}


def parse_task_list(raw: str | None) -> list[str] | None:
    if raw is None or raw.strip() == "":
        return None
    return [t.strip() for t in raw.split(",") if t.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables",
        type=Path,
        default=_REPO_ROOT / "artifacts" / "benchmark_tables.npz",
        help="Path from preprocess_benchmarks.py (default: artifacts/benchmark_tables.npz).",
    )
    parser.add_argument(
        "--global-tasks",
        type=str,
        default=None,
        help="Comma-separated task names for global benchmarks (optional; see split_tasks defaults).",
    )
    parser.add_argument(
        "--item-tasks",
        type=str,
        default=None,
        help="Comma-separated task names for evaluation items (optional).",
    )
    parser.add_argument(
        "--n-historical-models",
        type=int,
        default=None,
        help="Number of models used for fitting (alphabetical order). Default: all but one.",
    )
    parser.add_argument("--latent-dim", type=int, default=None, help="Latent dimension (default: auto).")
    parser.add_argument("--subset-size", type=int, default=None, help="Subset size (default: auto).")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--random-trials", type=int, default=10)
    parser.add_argument("--json", action="store_true", help="Emit JSON.")
    args = parser.parse_args()

    tables = load_tables_npz(args.tables)
    model_names_sorted = sorted(tables.model_names)
    n_models = len(model_names_sorted)
    n_hist = args.n_historical_models
    if n_hist is None:
        n_hist = max(1, n_models - 1)
    if n_hist < 1 or n_hist >= n_models:
        raise ValueError(
            f"--n-historical-models must be in [1, {n_models - 1}] for a non-empty holdout (got {n_hist})."
        )

    global_list, item_list = split_tasks(
        tables.task_names,
        parse_task_list(args.global_tasks),
        parse_task_list(args.item_tasks),
    )
    if not global_list:
        raise ValueError("No global benchmark tasks after split; adjust --global-tasks / --item-tasks.")
    if not item_list:
        raise ValueError("No item tasks after split; adjust task lists.")

    g_idx = [tables.task_names.index(t) for t in global_list]
    i_idx = [tables.task_names.index(t) for t in item_list]

    name_to_row = {n: i for i, n in enumerate(tables.model_names)}
    hist_names = model_names_sorted[:n_hist]
    new_names = model_names_sorted[n_hist:]
    hist_rows = [name_to_row[n] for n in hist_names]
    new_rows = [name_to_row[n] for n in new_names]

    global_benchmark_scores = tables.scores_0_100[np.ix_(hist_rows, g_idx)]
    historical_item_scores = tables.scores_0_100[np.ix_(hist_rows, i_idx)]
    target_item_scores = tables.scores_0_100[np.ix_(new_rows, i_idx)]

    item_texts = [t.replace("_", " ") for t in item_list]

    max_latent = min(global_benchmark_scores.shape[0], global_benchmark_scores.shape[1])
    latent_dim = args.latent_dim
    if latent_dim is None:
        latent_dim = max(1, min(4, max_latent))
    if latent_dim < 1:
        raise ValueError("latent_dim must be >= 1")
    if latent_dim > max_latent:
        raise ValueError(
            f"latent_dim={latent_dim} too large for global matrix {global_benchmark_scores.shape} "
            f"(max {max_latent})."
        )

    subset_size = args.subset_size
    if subset_size is None:
        subset_size = max(1, min(8, len(item_list)))
    if subset_size > len(item_list):
        raise ValueError(f"subset_size={subset_size} exceeds number of item tasks ({len(item_list)}).")

    evaluator = LatentFactorProjectionEvaluator(
        latent_dim=latent_dim,
        subset_size=subset_size,
        random_state=args.seed,
    )
    evaluator.fit(
        global_benchmark_scores=global_benchmark_scores,
        historical_item_scores=historical_item_scores,
        historical_item_texts=item_texts,
        target_item_texts=item_texts,
    )

    oracle_target_coords = evaluator.fold_in_items(historical_item_scores)
    text_coord_rmse = coordinate_rmse(oracle_target_coords, evaluator.target_item_coords_)

    results = {
        "latent_kmeans": evaluate_strategy(
            evaluator=evaluator,
            target_item_scores=target_item_scores,
            strategy="kmeans",
            random_trials=1,
        ),
        "random_subset": evaluate_strategy(
            evaluator=evaluator,
            target_item_scores=target_item_scores,
            strategy="random",
            random_trials=args.random_trials,
        ),
        "oracle_kmeans": evaluate_strategy(
            evaluator=evaluator,
            target_item_scores=target_item_scores,
            strategy="kmeans",
            random_trials=1,
            oracle_target_coords=oracle_target_coords,
        ),
    }

    payload = {
        "config": {
            "tables": str(args.tables),
            "n_historical_models": n_hist,
            "historical_models": hist_names,
            "new_models": new_names,
            "global_tasks": global_list,
            "item_tasks": item_list,
            "latent_dim": latent_dim,
            "subset_size": subset_size,
            "seed": args.seed,
            "random_trials": args.random_trials,
        },
        "text_to_latent_coord_rmse": text_coord_rmse,
        "results": results,
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print("Latent factor projection on lm-eval benchmark tables")
    print(f"Historical models ({n_hist}): {', '.join(hist_names)}")
    print(f"Holdout models ({len(new_names)}): {', '.join(new_names)}")
    print(f"Global tasks ({len(global_list)}): {', '.join(global_list)}")
    print(f"Item tasks ({len(item_list)}): {', '.join(item_list)}")
    print(f"latent_dim={latent_dim} subset_size={subset_size}")
    print(f"Text-to-latent coordinate RMSE: {text_coord_rmse:.4f}")
    print()
    print(f"{'strategy':<16} {'mae':>8} {'rmse':>8} {'mape':>8} {'r2':>8} {'corr':>8}")
    for name, metrics in results.items():
        print(
            f"{name:<16} "
            f"{metrics['mae']:>8.3f} "
            f"{metrics['rmse']:>8.3f} "
            f"{metrics['mape']:>8.3f} "
            f"{metrics['r2']:>8.3f} "
            f"{metrics['corr']:>8.3f}"
        )


if __name__ == "__main__":
    main()
