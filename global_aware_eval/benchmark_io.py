"""Load lm-eval `results_*.json` trees under a benchmarks folder into score matrices."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# Prefer lm-eval aggregate keys that exist across multiple_choice / generative / code tasks.
_METRIC_PRIORITY: tuple[str, ...] = (
    "acc,none",
    "acc_norm,none",
    "exact_match,flexible-extract",
    "exact_match,strict-match",
    "pass@1,create_test",
    "pass@1",
)


def _is_group_aggregate(task_name: str, data: dict[str, Any]) -> bool:
    gs = data.get("group_subtasks") or {}
    return task_name in gs and len(gs[task_name]) > 0


def _pick_metric(task_blob: dict[str, Any]) -> tuple[float, str]:
    for key in _METRIC_PRIORITY:
        if key in task_blob and task_blob[key] is not None:
            return float(task_blob[key]) * 100.0, key
    # Fallback: first float-like value that looks like a primary metric
    for key, val in sorted(task_blob.items()):
        if key in {"name", "alias", "sample_len"}:
            continue
        if isinstance(val, (int, float)) and not key.endswith("_stderr"):
            return float(val) * 100.0, key
    raise ValueError(f"No usable metric in task blob keys: {list(task_blob.keys())}")


def _latest_results_json(model_dir: Path) -> Path:
    paths = sorted(model_dir.glob("**/results_*.json"))
    if not paths:
        raise FileNotFoundError(f"No results_*.json under {model_dir}")
    return max(paths, key=lambda p: p.stat().st_mtime)


@dataclass
class BenchmarkTables:
    """Matrices and labels for LatentFactorProjectionEvaluator."""

    model_names: list[str]
    task_names: list[str]
    scores_0_100: np.ndarray  # (n_models, n_tasks)
    metric_key: dict[str, str] = field(default_factory=dict)
    source_paths: dict[str, str] = field(default_factory=dict)

    def to_npz_dict(self) -> dict[str, Any]:
        return {
            "scores_0_100": self.scores_0_100,
            "model_names": np.array(self.model_names, dtype=object),
            "task_names": np.array(self.task_names, dtype=object),
            "metric_key_json": json.dumps(self.metric_key),
            "source_paths_json": json.dumps(self.source_paths),
        }


def discover_model_dirs(benchmark_root: Path) -> list[Path]:
    """Return one directory per top-level model folder (direct children of benchmark_root)."""
    benchmark_root = benchmark_root.resolve()
    if not benchmark_root.is_dir():
        raise FileNotFoundError(benchmark_root)
    dirs = [p for p in benchmark_root.iterdir() if p.is_dir()]
    return sorted(dirs, key=lambda p: p.name.lower())


def load_benchmark_tables(benchmark_root: Path | str) -> BenchmarkTables:
    """
    Scan ``benchmark/*/.../results_*.json`` (latest per model), build a dense score matrix.

    Rows are models (sorted by top-level folder name). Columns are task names present in
    every model file. Group-aggregate tasks (e.g. ``mmlu_social_sciences`` when subtasks
    exist) are dropped to avoid double counting.
    """
    benchmark_root = Path(benchmark_root)
    model_dirs = discover_model_dirs(benchmark_root)
    if len(model_dirs) < 2:
        raise ValueError(
            f"Need at least two model folders under {benchmark_root} to run train/holdout splits."
        )

    per_model: list[tuple[str, Path, dict[str, Any]]] = []
    for md in model_dirs:
        rpath = _latest_results_json(md)
        data = json.loads(rpath.read_text(encoding="utf-8"))
        per_model.append((md.name, rpath, data))

    # Leaf task names: intersection across all models, excluding group aggregates.
    task_sets: list[set[str]] = []
    for _name, _path, data in per_model:
        results = data["results"]
        leaf = {t for t in results if not _is_group_aggregate(t, data)}
        task_sets.append(leaf)
    common = set.intersection(*task_sets) if task_sets else set()
    if not common:
        raise ValueError("No common leaf tasks across all benchmark result files.")
    task_names = sorted(common)

    model_names: list[str] = []
    scores: list[list[float]] = []
    source_paths: dict[str, str] = {}
    metric_key: dict[str, str] = {}

    for model_folder_name, rpath, data in per_model:
        results = data["results"]
        row: list[float] = []
        for task in task_names:
            if task not in results:
                raise ValueError(f"{model_folder_name}: missing task {task} in {rpath}")
            val, mkey = _pick_metric(results[task])
            row.append(val)
            if task not in metric_key:
                metric_key[task] = mkey
            elif metric_key[task] != mkey:
                # Same task should use same metric key across files; keep first.
                pass
        model_names.append(model_folder_name)
        scores.append(row)
        source_paths[model_folder_name] = str(rpath)

    mat = np.asarray(scores, dtype=float)
    return BenchmarkTables(
        model_names=model_names,
        task_names=task_names,
        scores_0_100=mat,
        metric_key=metric_key,
        source_paths=source_paths,
    )


def split_tasks(
    task_names: list[str],
    global_tasks: list[str] | None,
    item_tasks: list[str] | None,
    *,
    default_global: tuple[str, ...] = ("hellaswag", "arc_challenge", "gsm8k", "humaneval"),
) -> tuple[list[str], list[str]]:
    """
    Partition ``task_names`` into (global_benchmarks, evaluation_items).

    If ``global_tasks`` / ``item_tasks`` are omitted, uses ``default_global`` for globals
    and assigns every other common task to items.
    """
    available = set(task_names)
    if global_tasks is not None and item_tasks is not None:
        g = [t for t in global_tasks if t in available]
        it = [t for t in item_tasks if t in available]
        missing_g = set(global_tasks) - available
        missing_i = set(item_tasks) - available
        if missing_g or missing_i:
            raise ValueError(f"Unknown tasks. Missing global={missing_g} item={missing_i}")
        overlap = set(g) & set(it)
        if overlap:
            raise ValueError(f"global_tasks and item_tasks overlap: {overlap}")
        return g, it

    if global_tasks is not None:
        g = [t for t in global_tasks if t in available]
        rest = sorted(available - set(g))
        return g, rest

    if item_tasks is not None:
        it = [t for t in item_tasks if t in available]
        g = sorted(available - set(it))
        return g, it

    g = [t for t in default_global if t in available]
    if not g:
        raise ValueError(
            f"No default global tasks found in data. Available: {sorted(available)}. "
            "Pass --global-tasks and --item-tasks explicitly."
        )
    it = sorted(available - set(g))
    if not it:
        raise ValueError("After removing global tasks, no item tasks remain.")
    return g, it


def metadata_dict(tables: BenchmarkTables) -> dict[str, Any]:
    return {
        "model_names": tables.model_names,
        "task_names": tables.task_names,
        "metric_key": tables.metric_key,
        "source_paths": tables.source_paths,
        "scores_shape": list(tables.scores_0_100.shape),
    }


def save_tables_npz(tables: BenchmarkTables, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = tables.to_npz_dict()
    np.savez_compressed(out_path, **bundle)


def load_tables_npz(path: Path | str) -> BenchmarkTables:
    path = Path(path)
    raw = np.load(path, allow_pickle=True)
    metric_key = json.loads(str(raw["metric_key_json"]))
    source_paths = json.loads(str(raw["source_paths_json"]))
    return BenchmarkTables(
        model_names=[str(x) for x in raw["model_names"].tolist()],
        task_names=[str(x) for x in raw["task_names"].tolist()],
        scores_0_100=np.asarray(raw["scores_0_100"], dtype=float),
        metric_key=metric_key,
        source_paths=source_paths,
    )
