"""Training loops and callbacks for the TD3 experiment matrix."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from .envs import make_training_env, make_vectorized_training_env
from .evaluation import evaluate_model
from .models import TD3Config, FastTD3StyleConfig, build_td3_model, build_fasttd3_style_model
from .paths import OUTPUT_DIR, ensure_project_dirs
from .seeding import SEED, set_global_seed


class HighwayEvalCallback(BaseCallback):
    """Periodic evaluation callback with safety and behavior metrics."""

    def __init__(
        self,
        eval_freq: int,
        log_name: str,
        train_vehicles: int = 30,
        sparse_vehicles: int = 20,
        dense_vehicles: int = 40,
        n_eval_episodes: int = 5,
        use_safety_reward: bool = True,
        log_generalization: bool = True,
        base_eval_seed: int = 1042,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.log_name = log_name
        self.train_vehicles = train_vehicles
        self.sparse_vehicles = sparse_vehicles
        self.dense_vehicles = dense_vehicles
        self.n_eval_episodes = n_eval_episodes
        self.use_safety_reward = use_safety_reward
        self.log_generalization = log_generalization
        self.base_eval_seed = base_eval_seed
        self.history = []
        self.best_reward = -np.inf
        self._last_eval_step = 0

    def _on_step(self):
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True
        self._last_eval_step = self.num_timesteps

        row = {"timesteps": int(self.num_timesteps)}
        train_metrics = evaluate_model(
            self.model,
            n_vehicles=self.train_vehicles,
            n_eval_episodes=self.n_eval_episodes,
            base_eval_seed=self.base_eval_seed,
            use_safety_reward=self.use_safety_reward,
        )
        for k, v in train_metrics.items():
            row[f"train_{k}"] = v

        if self.log_generalization:
            for label, vehicles in (("sparse", self.sparse_vehicles), ("dense", self.dense_vehicles)):
                metrics = evaluate_model(
                    self.model,
                    n_vehicles=vehicles,
                    n_eval_episodes=self.n_eval_episodes,
                    base_eval_seed=self.base_eval_seed,
                    use_safety_reward=self.use_safety_reward,
                )
                for k, v in metrics.items():
                    row[f"{label}_{k}"] = v

        self.history.append(row)
        df = pd.DataFrame(self.history)
        df.to_csv(OUTPUT_DIR / f"{self.log_name}.csv", index=False)

        train_reward = row["train_average_episodic_reward"]
        if train_reward > self.best_reward:
            self.best_reward = train_reward
            self.model.save(OUTPUT_DIR / f"{self.log_name}_best_model")

        print(
            f"[{self.log_name}] step={self.num_timesteps:>7d} | "
            f"reward={row['train_average_episodic_reward']:+.2f} | "
            f"success={row['train_success_rate']:.2f} | "
            f"collision={row['train_collision_rate']:.2f} | "
            f"offroad={row['train_offroad_rate']:.2f} | "
            f"len={row['train_average_episode_length']:.1f} | "
            f"jerk={row['train_mean_steering_jerk']:.3f}"
        )
        return True


def train_td3(
    total_timesteps: int,
    seed: int = SEED,
    use_safety_reward: bool = True,
    eval_freq: int = 10_000,
    n_eval_episodes: int = 5,
    log_generalization: bool = True,
    model_name: str = "td3_model",
):
    """Train a single-environment TD3 model."""
    ensure_project_dirs()
    set_global_seed(seed)

    monitor_path = str(OUTPUT_DIR / f"{model_name}_monitor")
    env = make_training_env(
        seed=seed,
        use_safety_reward=use_safety_reward,
        n_vehicles=30,
        monitor_path=monitor_path,
    )
    config = TD3Config(seed=seed)
    model = build_td3_model(env, config=config)
    callback = HighwayEvalCallback(
        eval_freq=eval_freq,
        log_name=model_name,
        use_safety_reward=use_safety_reward,
        n_eval_episodes=n_eval_episodes,
        log_generalization=log_generalization,
        verbose=1,
    )

    print(f"\n=== Training {model_name} ===")
    print("  algorithm:          TD3 (single env)")
    print(f"  total_timesteps:    {total_timesteps}")
    print(f"  use_safety_reward:  {use_safety_reward}")
    print(f"  eval_freq:          {eval_freq}")

    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    model_path = OUTPUT_DIR / f"{model_name}.zip"
    model.save(model_path)
    env.close()
    print(f"=== {model_name} done. Final model: {model_path} ===")
    return model, pd.DataFrame(callback.history)


def train_fasttd3_style(
    total_timesteps: int,
    seed: int = SEED,
    use_safety_reward: bool = True,
    eval_freq: int = 10_000,
    n_eval_episodes: int = 5,
    log_generalization: bool = True,
    model_name: str = "fasttd3_model",
):
    """Train a vectorized TD3 model with FastTD3-style settings."""
    ensure_project_dirs()
    set_global_seed(seed)

    config = FastTD3StyleConfig(seed=seed)
    monitor_path_prefix = str(OUTPUT_DIR / f"{model_name}_monitor")
    env = make_vectorized_training_env(
        n_envs=config.n_envs,
        base_seed=seed,
        use_safety_reward=use_safety_reward,
        n_vehicles=30,
        monitor_path_prefix=monitor_path_prefix,
    )
    model = build_fasttd3_style_model(env, config=config)
    callback = HighwayEvalCallback(
        eval_freq=eval_freq,
        log_name=model_name,
        use_safety_reward=use_safety_reward,
        n_eval_episodes=n_eval_episodes,
        log_generalization=log_generalization,
        verbose=1,
    )

    print(f"\n=== Training {model_name} ===")
    print(f"  algorithm:          FastTD3-style (vectorized, n_envs={config.n_envs})")
    print(f"  total_timesteps:    {total_timesteps}")
    print(f"  use_safety_reward:  {use_safety_reward}")
    print(f"  eval_freq:          {eval_freq}")

    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    model_path = OUTPUT_DIR / f"{model_name}.zip"
    model.save(model_path)
    env.close()
    print(f"=== {model_name} done. Final model: {model_path} ===")
    return model, pd.DataFrame(callback.history)


def run_full_training_matrix(model_matrix, total_timesteps: int, eval_freq: int, n_eval_episodes: int):
    """Train all models, skipping checkpoints that already exist."""
    ensure_project_dirs()
    histories = {}
    completed, skipped, failed = [], [], []

    for i, entry in enumerate(model_matrix):
        model_name = entry["model_name"]
        algorithm = entry["algorithm"]
        use_safety_reward = entry["use_safety_reward"]
        checkpoint_path = OUTPUT_DIR / f"{model_name}.zip"
        csv_path = OUTPUT_DIR / f"{model_name}.csv"

        print("\n" + "=" * 70)
        print(f"MODEL {i + 1}/{len(model_matrix)}: {model_name}")
        print("=" * 70)

        if checkpoint_path.exists() and checkpoint_path.stat().st_size > 0:
            print(f"  SKIPPED: checkpoint already exists at {checkpoint_path}")
            if csv_path.exists():
                histories[model_name] = pd.read_csv(csv_path)
                print(f"  loaded existing history from {csv_path}")
            skipped.append(model_name)
            continue

        try:
            if algorithm == "td3":
                _, history_df = train_td3(
                    total_timesteps=total_timesteps,
                    seed=SEED,
                    use_safety_reward=use_safety_reward,
                    eval_freq=eval_freq,
                    n_eval_episodes=n_eval_episodes,
                    log_generalization=True,
                    model_name=model_name,
                )
            elif algorithm == "fasttd3_style":
                _, history_df = train_fasttd3_style(
                    total_timesteps=total_timesteps,
                    seed=SEED,
                    use_safety_reward=use_safety_reward,
                    eval_freq=eval_freq,
                    n_eval_episodes=n_eval_episodes,
                    log_generalization=True,
                    model_name=model_name,
                )
            else:
                raise ValueError(f"Unknown algorithm: {algorithm}")
            histories[model_name] = history_df
            completed.append(model_name)
            print(f"  COMPLETED: {model_name}")
        except Exception as exc:
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            failed.append((model_name, str(exc)))
            continue

    print("\n" + "=" * 70)
    print("TRAINING MATRIX SUMMARY")
    print("=" * 70)
    print(f"  completed: {len(completed)}")
    print(f"  skipped:   {len(skipped)}")
    print(f"  failed:    {len(failed)}")
    for name, err in failed:
        print(f"    - {name}: {err}")
    return histories, completed, skipped, failed
