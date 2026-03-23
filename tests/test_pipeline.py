from __future__ import annotations

import unittest

import numpy as np

from global_aware_eval import (
    LatentFactorProjectionEvaluator,
    compute_regression_metrics,
    generate_synthetic_dataset,
)


class LatentFactorProjectionSmokeTest(unittest.TestCase):
    def test_end_to_end_pipeline_reconstructs_target_scores(self) -> None:
        data = generate_synthetic_dataset(
            n_historical_models=48,
            n_new_models=12,
            n_global_benchmarks=24,
            n_historical_items=160,
            n_target_items=64,
            latent_dim=4,
            noise_scale=0.16,
            seed=11,
        )

        evaluator = LatentFactorProjectionEvaluator(
            latent_dim=4,
            subset_size=10,
            random_state=11,
        )
        evaluator.fit(
            global_benchmark_scores=data.global_benchmark_scores,
            historical_item_scores=data.historical_item_scores,
            historical_item_texts=data.historical_item_texts,
            target_item_texts=data.target_item_texts,
        )

        oracle_target_coords = evaluator.fold_in_items(data.historical_target_item_scores)
        coord_rmse = np.sqrt(np.mean((oracle_target_coords - evaluator.target_item_coords_) ** 2))

        latent_selection = evaluator.select_subset("kmeans")
        reconstructed = evaluator.reconstruct_many(
            observed_score_matrix=data.target_item_scores[:, latent_selection.indices],
            item_indices=latent_selection.indices,
        )
        latent_metrics = compute_regression_metrics(data.target_item_scores, reconstructed)

        random_rmses = []
        for seed_offset in range(5):
            random_selection = evaluator.select_subset("random", random_state=100 + seed_offset)
            random_reconstructed = evaluator.reconstruct_many(
                observed_score_matrix=data.target_item_scores[:, random_selection.indices],
                item_indices=random_selection.indices,
            )
            random_metrics = compute_regression_metrics(data.target_item_scores, random_reconstructed)
            random_rmses.append(random_metrics["rmse"])

        self.assertEqual(len(np.unique(latent_selection.indices)), 10)
        self.assertLess(coord_rmse, 0.75)
        self.assertGreater(latent_metrics["r2"], 0.75)
        self.assertLess(latent_metrics["rmse"], 8.5)
        self.assertLessEqual(latent_metrics["rmse"], float(np.mean(random_rmses)) * 1.05)


if __name__ == "__main__":
    unittest.main()
