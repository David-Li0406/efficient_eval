"""Run the full latent-factor projection method on synthetic data."""

from __future__ import annotations

import argparse
import json

import numpy as np

from global_aware_eval import (
    LatentFactorProjectionEvaluator,
    compute_regression_metrics,
    generate_synthetic_dataset,
)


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

    summary = {
        key: float(np.mean([trial[key] for trial in metrics_per_trial]))
        for key in metrics_per_trial[0]
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--latent-dim", type=int, default=5)
    parser.add_argument("--subset-size", type=int, default=12)
    parser.add_argument("--historical-models", type=int, default=96)
    parser.add_argument("--new-models", type=int, default=24)
    parser.add_argument("--global-benchmarks", type=int, default=40)
    parser.add_argument("--historical-items", type=int, default=320)
    parser.add_argument("--target-items", type=int, default=120)
    parser.add_argument("--noise-scale", type=float, default=0.18)
    parser.add_argument("--random-trials", type=int, default=10)
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of a text table.")
    args = parser.parse_args()

    data = generate_synthetic_dataset(
        n_historical_models=args.historical_models,
        n_new_models=args.new_models,
        n_global_benchmarks=args.global_benchmarks,
        n_historical_items=args.historical_items,
        n_target_items=args.target_items,
        latent_dim=args.latent_dim,
        noise_scale=args.noise_scale,
        seed=args.seed,
    )

    evaluator = LatentFactorProjectionEvaluator(
        latent_dim=args.latent_dim,
        subset_size=args.subset_size,
        random_state=args.seed,
    )
    evaluator.fit(
        global_benchmark_scores=data.global_benchmark_scores,
        historical_item_scores=data.historical_item_scores,
        historical_item_texts=data.historical_item_texts,
        target_item_texts=data.target_item_texts,
    )

    oracle_target_coords = evaluator.fold_in_items(data.historical_target_item_scores)
    text_coord_rmse = coordinate_rmse(oracle_target_coords, evaluator.target_item_coords_)

    results = {
        "latent_kmeans": evaluate_strategy(
            evaluator=evaluator,
            target_item_scores=data.target_item_scores,
            strategy="kmeans",
            random_trials=1,
        ),
        "random_subset": evaluate_strategy(
            evaluator=evaluator,
            target_item_scores=data.target_item_scores,
            strategy="random",
            random_trials=args.random_trials,
        ),
        "oracle_kmeans": evaluate_strategy(
            evaluator=evaluator,
            target_item_scores=data.target_item_scores,
            strategy="kmeans",
            random_trials=1,
            oracle_target_coords=oracle_target_coords,
        ),
    }

    payload = {
        "config": vars(args),
        "text_to_latent_coord_rmse": text_coord_rmse,
        "results": results,
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print("Global-aware latent factor projection on synthetic data")
    print(f"Seed: {args.seed}")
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
