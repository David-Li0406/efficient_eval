#!/usr/bin/env python3
"""Scan ``benchmarks/`` for lm-eval ``results_*.json`` files and write a dense ``.npz`` bundle."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Load benchmark_io without importing global_aware_eval.__init__ (avoids sklearn at preprocess time).
_bi_path = _REPO_ROOT / "global_aware_eval" / "benchmark_io.py"
_spec = importlib.util.spec_from_file_location("benchmark_io", _bi_path)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Cannot load {_bi_path}")
_bi = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_io"] = _bi
_spec.loader.exec_module(_bi)
load_benchmark_tables = _bi.load_benchmark_tables
metadata_dict = _bi.metadata_dict
save_tables_npz = _bi.save_tables_npz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=_REPO_ROOT / "benchmarks",
        help="Directory containing one subfolder per model (default: <repo>/benchmarks).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=_REPO_ROOT / "artifacts" / "benchmark_tables.npz",
        help="Output path for compressed numpy bundle (default: artifacts/benchmark_tables.npz).",
    )
    args = parser.parse_args()

    tables = load_benchmark_tables(args.benchmark_root)
    save_tables_npz(tables, args.out)

    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(metadata_dict(tables), indent=2), encoding="utf-8")

    print(f"Wrote {args.out}")
    print(f"Wrote {meta_path}")
    print(f"Models ({len(tables.model_names)}): {', '.join(tables.model_names)}")
    print(f"Tasks ({len(tables.task_names)}): {', '.join(tables.task_names)}")


if __name__ == "__main__":
    main()
