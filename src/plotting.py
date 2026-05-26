"""Plotting utilities for training, final evaluation, and generalization."""

from __future__ import annotations

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .paths import CURVES_DIR, OUTPUT_DIR, ensure_project_dirs


def load_monitor_data(model_name: str, output_dir=None):
    """Load monitor CSVs for one model, supporting single and vectorized envs."""
    output_dir = output_dir or OUTPUT_DIR
    output_dir = str(output_dir)
    pattern_single = os.path.join(output_dir, f"{model_name}_monitor.monitor.csv")
    pattern_vec = os.path.join(output_dir, f"{model_name}_monitor.*.monitor.csv")

    files = []
    if os.path.exists(pattern_single):
        files.append(pattern_single)
    files.extend(sorted(glob.glob(pattern_vec)))

    if not files:
        print(f"  warning: no monitor files found for {model_name}")
        return None

    dfs = [pd.read_csv(f, skiprows=1) for f in files]
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values("t").reset_index(drop=True)
    combined["step"] = combined["l"].cumsum()
    return combined


def plot_dense_training_curves(
    model_names,
    output_dir=None,
    save_name: str = "dense_training_curves.png",
    smoothing_window: int = 100,
):
    """Plot monitor-based reward and collision curves over training episodes."""
    ensure_project_dirs()
    output_dir = output_dir or OUTPUT_DIR
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ax_reward, ax_coll = axes

    for model_name in model_names:
        df = load_monitor_data(model_name, output_dir=output_dir)
        if df is None or len(df) == 0:
            continue

        steps = df["step"].values
        rewards = df["r"].values
        collisions = df["crashed"].astype(float).values if "crashed" in df.columns else np.zeros(len(df))

        reward_smooth = pd.Series(rewards).rolling(smoothing_window, min_periods=1).mean().values
        coll_smooth = pd.Series(collisions).rolling(smoothing_window, min_periods=1).mean().values

        ax_reward.plot(steps, rewards, alpha=0.15, linewidth=0.5)
        line, = ax_reward.plot(steps, reward_smooth, label=model_name, linewidth=2)
        ax_coll.plot(steps, collisions, alpha=0.15, linewidth=0.5, color=line.get_color())
        ax_coll.plot(steps, coll_smooth, label=model_name, linewidth=2, color=line.get_color())

    ax_reward.set_title(f"Average Reward (rolling window = {smoothing_window})", fontsize=13)
    ax_reward.set_xlabel("Training Steps", fontsize=11)
    ax_reward.set_ylabel("Episode Reward", fontsize=11)
    ax_reward.grid(True, alpha=0.3)
    ax_reward.legend(fontsize=10, loc="best")

    ax_coll.set_title(f"Collision Rate (rolling window = {smoothing_window})", fontsize=13)
    ax_coll.set_xlabel("Training Steps", fontsize=11)
    ax_coll.set_ylabel("Collision Rate", fontsize=11)
    ax_coll.set_ylim(-0.05, 1.05)
    ax_coll.grid(True, alpha=0.3)
    ax_coll.legend(fontsize=10, loc="best")

    plt.tight_layout()
    save_path = CURVES_DIR / save_name
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path}")


def plot_learning_curves(csv_files: dict, save_name: str = "learning_curves.png"):
    """Plot reward, success, off-road rate, and lane deviation from callback CSVs."""
    ensure_project_dirs()
    dfs = {}
    for name, path in csv_files.items():
        if os.path.exists(path):
            dfs[name] = pd.read_csv(path)
        else:
            print(f"  warning: {path} not found, skipping {name}")

    if not dfs:
        print("No CSVs found. Nothing to plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = [
        ("train_average_episodic_reward", "Reward", axes[0, 0]),
        ("train_success_rate", "Success Rate", axes[0, 1]),
        ("train_offroad_rate", "Off-road Rate", axes[1, 0]),
        ("train_mean_lane_deviation", "Lane Deviation", axes[1, 1]),
    ]

    for col, title, ax in metrics:
        for name, df in dfs.items():
            if col in df.columns:
                ax.plot(df["timesteps"], df[col], label=name, marker="o", markersize=4)
        ax.set_title(title)
        ax.set_xlabel("Timesteps")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    save_path = CURVES_DIR / save_name
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path}")


def plot_final_metric_bars(results_dict: dict, save_prefix: str = "final"):
    """Create one bar plot per final metric."""
    ensure_project_dirs()
    if not results_dict:
        print("No results to plot.")
        return

    all_keys = set()
    for r in results_dict.values():
        all_keys.update(r.keys())
    common_keys = sorted(k for k in all_keys if all(k in r for r in results_dict.values()))

    metric_titles = {
        "average_episodic_reward": "Average Episodic Reward",
        "average_episode_length": "Average Episode Length",
        "collision_rate": "Collision Rate",
        "offroad_rate": "Off-road Rate",
        "success_rate": "Success Rate",
        "mean_action_variance": "Action Variance",
        "mean_steering_jerk": "Steering Jerk",
        "mean_lane_deviation": "Mean Lane Deviation",
        "mean_max_lane_deviation": "Mean Max Lane Deviation",
    }

    labels = list(results_dict.keys())
    for metric in common_keys:
        if metric not in metric_titles:
            continue
        values = [results_dict[k][metric] for k in labels]
        plt.figure(figsize=(8, 5))
        bars = plt.bar(labels, values)
        plt.title(metric_titles[metric])
        plt.ylabel(metric)
        plt.xticks(rotation=20, ha="right")
        plt.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.2f}" if abs(val) >= 0.01 else f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        plt.tight_layout()
        save_path = CURVES_DIR / f"{save_prefix}_{metric}.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.show()
        print(f"Saved: {save_path}")


def plot_generalization_grid(gen_df: pd.DataFrame, save_name: str = "generalization.png"):
    """Plot grouped bars for traffic-density generalization."""
    ensure_project_dirs()
    metrics_to_plot = [
        ("success_rate", "Success Rate"),
        ("collision_rate", "Collision Rate"),
        ("offroad_rate", "Off-road Rate"),
        ("mean_lane_deviation", "Mean Lane Deviation"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    models = sorted(gen_df["model"].unique())
    densities = sorted(gen_df["density"].unique())
    n_models = len(models)
    n_dens = len(densities)
    bar_width = 0.8 / n_dens

    for idx, (metric, title) in enumerate(metrics_to_plot):
        ax = axes[idx]
        x = np.arange(n_models)
        for di, density in enumerate(densities):
            values = []
            for model in models:
                row = gen_df[(gen_df["model"] == model) & (gen_df["density"] == density)]
                values.append(float(row[metric].iloc[0]) if len(row) > 0 else 0.0)
            offset = (di - (n_dens - 1) / 2) * bar_width
            ax.bar(x + offset, values, bar_width, label=density)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    save_path = CURVES_DIR / save_name
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path}")
