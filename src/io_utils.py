"""Result serialization helpers."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from .paths import OUTPUT_DIR, ensure_project_dirs


def to_python_types(obj):
    """Recursively convert NumPy objects to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: to_python_types(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_python_types(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_python_types(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_all_results(final_summary, final_details, gen_results, gen_df, prefix: str = "final") -> None:
    """Save final evaluation and generalization results to disk."""
    ensure_project_dirs()
    summary_json_path = OUTPUT_DIR / f"{prefix}_results.json"
    with open(summary_json_path, "w") as f:
        json.dump(to_python_types(final_summary), f, indent=2)
    print(f"Saved: {summary_json_path}")

    summary_csv_path = OUTPUT_DIR / f"{prefix}_results.csv"
    pd.DataFrame(final_summary).T.to_csv(summary_csv_path)
    print(f"Saved: {summary_csv_path}")

    details_dir = OUTPUT_DIR / f"{prefix}_per_episode_details"
    details_dir.mkdir(parents=True, exist_ok=True)
    for model_name, df in final_details.items():
        path = details_dir / f"{model_name}.csv"
        df.to_csv(path, index=False)
    print(f"Saved per-episode details to: {details_dir}")

    gen_json_path = OUTPUT_DIR / f"{prefix}_generalization.json"
    with open(gen_json_path, "w") as f:
        json.dump(to_python_types(gen_results), f, indent=2)
    print(f"Saved: {gen_json_path}")

    gen_csv_path = OUTPUT_DIR / f"{prefix}_generalization.csv"
    gen_df.to_csv(gen_csv_path, index=False)
    print(f"Saved: {gen_csv_path}")
