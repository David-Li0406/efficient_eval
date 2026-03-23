"""Latent-factor projection pipeline described in the proposal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline


@dataclass
class SelectionResult:
    indices: np.ndarray
    coordinates: np.ndarray


class LatentFactorProjectionEvaluator:
    """Implements the proposal's four-stage global-aware evaluation pipeline."""

    def __init__(
        self,
        latent_dim: int,
        subset_size: int,
        text_alpha: float = 1.0,
        coordinate_ridge: float = 1e-3,
        use_logit_transform: bool = True,
        random_state: int = 0,
    ) -> None:
        self.latent_dim = latent_dim
        self.subset_size = subset_size
        self.text_alpha = text_alpha
        self.coordinate_ridge = coordinate_ridge
        self.use_logit_transform = use_logit_transform
        self.random_state = random_state

        self.model_basis_: np.ndarray | None = None
        self.historical_item_coords_: np.ndarray | None = None
        self.target_item_coords_: np.ndarray | None = None
        self.text_encoder_: Pipeline | None = None

    @staticmethod
    def _scores_to_linear(scores: np.ndarray, use_logit_transform: bool) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if not use_logit_transform:
            return scores

        probs = np.clip(scores / 100.0, 1e-4, 1.0 - 1e-4)
        return np.log(probs / (1.0 - probs))

    @staticmethod
    def _linear_to_scores(values: np.ndarray, use_logit_transform: bool) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if not use_logit_transform:
            return values

        probs = 1.0 / (1.0 + np.exp(-values))
        return probs * 100.0

    def fit(
        self,
        global_benchmark_scores: np.ndarray,
        historical_item_scores: np.ndarray,
        historical_item_texts: list[str],
        target_item_texts: list[str] | None = None,
    ) -> "LatentFactorProjectionEvaluator":
        """Fit the full pipeline on historical model, benchmark, and item data."""
        global_linear = self._scores_to_linear(global_benchmark_scores, self.use_logit_transform)
        u_matrix, _, _ = np.linalg.svd(global_linear, full_matrices=False)
        self.model_basis_ = u_matrix[:, : self.latent_dim]

        historical_linear = self._scores_to_linear(historical_item_scores, self.use_logit_transform)
        self.historical_item_coords_ = historical_linear.T @ self.model_basis_

        self.text_encoder_ = Pipeline(
            steps=[
                ("vectorizer", CountVectorizer(ngram_range=(1, 2), min_df=1)),
                ("regressor", Ridge(alpha=self.text_alpha)),
            ]
        )
        self.text_encoder_.fit(historical_item_texts, self.historical_item_coords_)

        if target_item_texts is not None:
            self.target_item_coords_ = self.text_encoder_.predict(target_item_texts)

        return self

    def fold_in_items(self, item_scores: np.ndarray) -> np.ndarray:
        """Project item performance vectors onto the learned model basis."""
        if self.model_basis_ is None:
            raise RuntimeError("fit must be called before fold_in_items")

        item_linear = self._scores_to_linear(item_scores, self.use_logit_transform)
        return item_linear.T @ self.model_basis_

    def predict_item_coordinates(self, item_texts: list[str]) -> np.ndarray:
        """Predict target-item latent coordinates directly from text."""
        if self.text_encoder_ is None:
            raise RuntimeError("fit must be called before predict_item_coordinates")
        return self.text_encoder_.predict(item_texts)

    def select_subset(
        self,
        strategy: str = "kmeans",
        subset_size: int | None = None,
        target_item_coords: np.ndarray | None = None,
        random_state: int | None = None,
    ) -> SelectionResult:
        """Select representative target items in latent space."""
        coords = self.target_item_coords_ if target_item_coords is None else np.asarray(target_item_coords)
        if coords is None:
            raise RuntimeError("target-item coordinates are unavailable")

        subset_size = subset_size or self.subset_size
        if subset_size > len(coords):
            raise ValueError("subset_size cannot exceed the number of target items")

        rng = np.random.default_rng(self.random_state if random_state is None else random_state)

        if strategy == "random":
            indices = np.sort(rng.choice(len(coords), size=subset_size, replace=False))
            return SelectionResult(indices=indices, coordinates=coords[indices])

        if strategy != "kmeans":
            raise ValueError(f"Unknown subset selection strategy: {strategy}")

        coord_mean = coords.mean(axis=0, keepdims=True)
        coord_scale = coords.std(axis=0, keepdims=True)
        coord_scale[coord_scale < 1e-8] = 1.0
        normalized_coords = (coords - coord_mean) / coord_scale

        kmeans = KMeans(n_clusters=subset_size, n_init=10, random_state=self.random_state if random_state is None else random_state)
        labels = kmeans.fit_predict(normalized_coords)

        chosen_indices: list[int] = []
        for cluster_idx in range(subset_size):
            member_indices = np.where(labels == cluster_idx)[0]
            if member_indices.size == 0:
                continue
            distances = np.linalg.norm(
                normalized_coords[member_indices] - kmeans.cluster_centers_[cluster_idx],
                axis=1,
            )
            chosen_indices.append(int(member_indices[np.argmin(distances)]))

        indices = np.array(sorted(chosen_indices), dtype=int)
        return SelectionResult(indices=indices, coordinates=coords[indices])

    def estimate_model_coordinates(
        self,
        observed_scores: np.ndarray,
        item_indices: np.ndarray,
        target_item_coords: np.ndarray | None = None,
    ) -> np.ndarray:
        """Recover a new model's latent coordinates from subset observations."""
        coords = self.target_item_coords_ if target_item_coords is None else np.asarray(target_item_coords)
        if coords is None:
            raise RuntimeError("target-item coordinates are unavailable")

        item_indices = np.asarray(item_indices, dtype=int)
        observed_scores = np.asarray(observed_scores, dtype=float).reshape(-1)

        design = coords[item_indices]
        targets = self._scores_to_linear(observed_scores, self.use_logit_transform)

        gram = design.T @ design + self.coordinate_ridge * np.eye(design.shape[1])
        rhs = design.T @ targets
        return np.linalg.solve(gram, rhs)

    def reconstruct_scores(
        self,
        observed_scores: np.ndarray,
        item_indices: np.ndarray,
        target_item_coords: np.ndarray | None = None,
    ) -> np.ndarray:
        """Reconstruct full target-benchmark scores from subset measurements."""
        coords = self.target_item_coords_ if target_item_coords is None else np.asarray(target_item_coords)
        if coords is None:
            raise RuntimeError("target-item coordinates are unavailable")

        model_coords = self.estimate_model_coordinates(
            observed_scores=observed_scores,
            item_indices=item_indices,
            target_item_coords=coords,
        )
        full_linear = coords @ model_coords
        return self._linear_to_scores(full_linear, self.use_logit_transform)

    def reconstruct_many(
        self,
        observed_score_matrix: np.ndarray,
        item_indices: np.ndarray,
        target_item_coords: np.ndarray | None = None,
    ) -> np.ndarray:
        """Batch reconstruction for multiple new models."""
        observed_score_matrix = np.asarray(observed_score_matrix, dtype=float)
        return np.vstack(
            [
                self.reconstruct_scores(row, item_indices=item_indices, target_item_coords=target_item_coords)
                for row in observed_score_matrix
            ]
        )
