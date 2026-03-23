"""Synthetic data generation for latent-factor LLM evaluation experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CAPABILITY_FAMILIES = [
    ("reasoning", ["logic", "proof", "deduction"], ["guess", "shortcut", "intuition"]),
    ("coding", ["compiler", "debug", "algorithm"], ["syntax", "snippet", "template"]),
    ("knowledge", ["facts", "recall", "reference"], ["rumor", "hearsay", "surface"]),
    ("planning", ["search", "branch", "strategy"], ["greedy", "single", "local"]),
    ("math", ["equation", "algebra", "theorem"], ["estimate", "rough", "approx"]),
    ("dialog", ["nuance", "context", "intent"], ["literal", "rigid", "shallow"]),
    ("tool", ["api", "schema", "execution"], ["manual", "copy", "static"]),
    ("safety", ["policy", "caution", "boundary"], ["unsafe", "loose", "casual"]),
]

STYLE_TOKENS = [
    "multi_step",
    "strict_rubric",
    "open_response",
    "few_shot",
    "chain_style",
    "concise_prompt",
]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def scores_from_logits(logits: np.ndarray) -> np.ndarray:
    return sigmoid(logits) * 100.0


@dataclass
class SyntheticEvaluationData:
    """Container for the full synthetic experiment state."""

    global_benchmark_scores: np.ndarray
    historical_item_scores: np.ndarray
    historical_item_texts: list[str]
    historical_target_item_scores: np.ndarray
    target_item_scores: np.ndarray
    target_item_texts: list[str]
    historical_model_coords: np.ndarray
    new_model_coords: np.ndarray
    historical_item_coords: np.ndarray
    target_item_coords: np.ndarray


def _sample_item_coords(
    rng: np.random.Generator,
    n_items: int,
    latent_dim: int,
    latent_scales: np.ndarray,
) -> np.ndarray:
    base_levels = rng.choice(
        np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        size=(n_items, latent_dim),
        p=[0.12, 0.18, 0.40, 0.18, 0.12],
    )
    coords = base_levels * (latent_scales * 0.55)
    dominant_dims = rng.integers(0, latent_dim, size=(n_items, 2))

    for item_idx in range(n_items):
        for slot, strength in zip(dominant_dims[item_idx], (1.35, 0.8), strict=True):
            sign = -1.0 if rng.random() < 0.45 else 1.0
            coords[item_idx, slot] += sign * latent_scales[slot] * rng.normal(loc=strength, scale=0.08)

    coords += rng.normal(scale=0.04, size=coords.shape)
    return coords / np.sqrt(max(latent_dim, 1))


def _render_item_text(coord: np.ndarray, rng: np.random.Generator) -> str:
    tokens: list[str] = []
    for dim, value in enumerate(coord):
        family_name, positive_words, negative_words = CAPABILITY_FAMILIES[dim % len(CAPABILITY_FAMILIES)]
        signed_bucket = int(np.clip(np.round(value / 0.35), -4, 4))
        magnitude_bucket = min(4, abs(signed_bucket))
        direction = "pos" if value >= 0 else "neg"
        words = positive_words if value >= 0 else negative_words
        signed_label = f"p{signed_bucket}" if signed_bucket >= 0 else f"n{abs(signed_bucket)}"

        tokens.append(f"{family_name}_{direction}")
        tokens.append(f"{family_name}_level_{magnitude_bucket}")
        tokens.append(f"{family_name}_bin_{signed_label}")
        tokens.extend([words[0]] * max(1, magnitude_bucket))
        tokens.append(words[1])

    difficulty_bucket = min(4, int(np.linalg.norm(coord)))
    tokens.append(f"difficulty_{difficulty_bucket}")
    tokens.append(rng.choice(STYLE_TOKENS))
    return " ".join(tokens)


def _generate_scores(
    rng: np.random.Generator,
    model_coords: np.ndarray,
    task_coords: np.ndarray,
    noise_scale: float,
) -> np.ndarray:
    logits = (model_coords @ task_coords.T) / np.sqrt(model_coords.shape[1])
    logits = logits + rng.normal(scale=noise_scale, size=logits.shape)
    logits = np.clip(logits, -5.0, 5.0)
    return scores_from_logits(logits)


def generate_synthetic_dataset(
    n_historical_models: int = 96,
    n_new_models: int = 24,
    n_global_benchmarks: int = 40,
    n_historical_items: int = 320,
    n_target_items: int = 120,
    latent_dim: int = 5,
    noise_scale: float = 0.18,
    seed: int = 7,
) -> SyntheticEvaluationData:
    """Generate synthetic matrices and item texts with shared latent structure."""
    rng = np.random.default_rng(seed)
    latent_scales = np.linspace(1.6, 0.8, latent_dim)

    historical_model_coords = rng.normal(size=(n_historical_models, latent_dim)) * latent_scales
    new_model_coords = rng.normal(size=(n_new_models, latent_dim)) * latent_scales

    global_benchmark_coords = rng.normal(size=(n_global_benchmarks, latent_dim)) * latent_scales
    historical_item_coords = _sample_item_coords(rng, n_historical_items, latent_dim, latent_scales)
    target_item_coords = _sample_item_coords(rng, n_target_items, latent_dim, latent_scales)

    historical_item_texts = [_render_item_text(coord, rng) for coord in historical_item_coords]
    target_item_texts = [_render_item_text(coord, rng) for coord in target_item_coords]

    global_benchmark_scores = _generate_scores(
        rng,
        model_coords=historical_model_coords,
        task_coords=global_benchmark_coords,
        noise_scale=noise_scale,
    )
    historical_item_scores = _generate_scores(
        rng,
        model_coords=historical_model_coords,
        task_coords=historical_item_coords,
        noise_scale=noise_scale,
    )
    historical_target_item_scores = _generate_scores(
        rng,
        model_coords=historical_model_coords,
        task_coords=target_item_coords,
        noise_scale=noise_scale,
    )
    target_item_scores = _generate_scores(
        rng,
        model_coords=new_model_coords,
        task_coords=target_item_coords,
        noise_scale=noise_scale,
    )

    return SyntheticEvaluationData(
        global_benchmark_scores=global_benchmark_scores,
        historical_item_scores=historical_item_scores,
        historical_item_texts=historical_item_texts,
        historical_target_item_scores=historical_target_item_scores,
        target_item_scores=target_item_scores,
        target_item_texts=target_item_texts,
        historical_model_coords=historical_model_coords,
        new_model_coords=new_model_coords,
        historical_item_coords=historical_item_coords,
        target_item_coords=target_item_coords,
    )
