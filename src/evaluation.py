"""Evaluation and generalization utilities."""

from __future__ import annotations

import pandas as pd
import numpy as np
from stable_baselines3 import TD3

from .envs import OffroadInfoWrapper, make_highway_env
from .rewards import SafetyAwareRewardWrapper
from .metrics import (
    compute_action_variance,
    compute_steering_jerk,
    compute_lane_deviation,
    compute_max_lane_deviation,
    get_lateral_offset,
    summarize_episode_metrics,
)


def evaluate_model(
    model,
    n_vehicles: int = 30,
    n_eval_episodes: int = 10,
    base_eval_seed: int = 1042,
    use_safety_reward: bool = True,
    return_episode_details: bool = False,
):
    """Evaluate a trained policy over deterministic episodes."""
    env = make_highway_env(
        n_vehicles=n_vehicles,
        episode_duration=60,
        policy_frequency=5,
        seed=base_eval_seed,
        render_mode=None,
        flatten_observation=True,
    )
    env = OffroadInfoWrapper(env)
    if use_safety_reward:
        env = SafetyAwareRewardWrapper(env)

    episode_rewards = []
    episode_lengths = []
    episode_collisions = []
    episode_offroads = []
    all_episode_actions = []
    all_episode_lane_deviations = []
    episode_details = []

    for ep in range(n_eval_episodes):
        obs, _ = env.reset(seed=base_eval_seed + ep)
        terminated = False
        truncated = False
        total_reward = 0.0
        step_count = 0
        collided = 0
        offroad = 0
        episode_actions = []
        episode_lane_deviations = []
        termination_reason = None

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            step_count += 1
            episode_actions.append(np.asarray(action, dtype=np.float32))
            episode_lane_deviations.append(get_lateral_offset(env))

            if info.get("crashed", False):
                collided = 1
            if info.get("offroad", False):
                offroad = 1

            if terminated or truncated:
                termination_reason = info.get("termination_reason", None)
                if termination_reason is None:
                    if collided:
                        termination_reason = "collision"
                    elif offroad:
                        termination_reason = "offroad"
                    elif truncated:
                        termination_reason = "timeout"
                    else:
                        termination_reason = "unknown"

        episode_rewards.append(total_reward)
        episode_lengths.append(step_count)
        episode_collisions.append(collided)
        episode_offroads.append(offroad)
        all_episode_actions.append(episode_actions)
        all_episode_lane_deviations.append(episode_lane_deviations)

        episode_details.append({
            "episode": ep,
            "reward": float(total_reward),
            "length": int(step_count),
            "collision": int(collided),
            "offroad": int(offroad),
            "mean_lane_deviation": compute_lane_deviation(episode_lane_deviations),
            "max_lane_deviation": compute_max_lane_deviation(episode_lane_deviations),
            "action_variance": compute_action_variance(episode_actions),
            "steering_jerk": compute_steering_jerk(episode_actions),
            "termination_reason": termination_reason,
        })

    env.close()
    summary = summarize_episode_metrics(
        episode_rewards,
        episode_lengths,
        episode_collisions,
        episode_offroads,
        all_episode_actions,
        all_episode_lane_deviations,
    )

    if return_episode_details:
        return summary, pd.DataFrame(episode_details)
    return summary


def evaluate_saved_model(
    model_path,
    n_vehicles: int = 30,
    n_eval_episodes: int = 10,
    base_eval_seed: int = 1042,
    use_safety_reward: bool = True,
    return_episode_details: bool = False,
):
    """Load a checkpoint and evaluate it in a matching environment."""
    placeholder_env = make_highway_env(
        n_vehicles=n_vehicles,
        episode_duration=60,
        policy_frequency=5,
        seed=base_eval_seed,
    )
    placeholder_env = OffroadInfoWrapper(placeholder_env)
    if use_safety_reward:
        placeholder_env = SafetyAwareRewardWrapper(placeholder_env)

    model = TD3.load(model_path, env=placeholder_env)
    result = evaluate_model(
        model=model,
        n_vehicles=n_vehicles,
        n_eval_episodes=n_eval_episodes,
        base_eval_seed=base_eval_seed,
        use_safety_reward=use_safety_reward,
        return_episode_details=return_episode_details,
    )
    placeholder_env.close()
    return result


def run_final_evaluation(model_configs: dict, n_eval_episodes: int = 10, base_eval_seed: int = 1042, n_vehicles: int = 30):
    """Evaluate every trained model at the training density."""
    summary = {}
    details = {}
    for model_name, cfg in model_configs.items():
        print(f"\n--- Final eval: {model_name} ---")
        result_summary, result_details = evaluate_saved_model(
            model_path=cfg["model_path"],
            n_vehicles=n_vehicles,
            n_eval_episodes=n_eval_episodes,
            base_eval_seed=base_eval_seed,
            use_safety_reward=cfg.get("use_safety_reward", True),
            return_episode_details=True,
        )
        summary[model_name] = result_summary
        details[model_name] = result_details
        print(
            f"  reward={result_summary['average_episodic_reward']:+.2f}  "
            f"success={result_summary['success_rate']:.2f}  "
            f"collision={result_summary['collision_rate']:.2f}  "
            f"offroad={result_summary['offroad_rate']:.2f}  "
            f"length={result_summary['average_episode_length']:.1f}  "
            f"jerk={result_summary['mean_steering_jerk']:.3f}"
        )
    return summary, details


def run_generalization_suite(
    model_configs: dict,
    traffic_densities=(20, 30, 40),
    n_eval_episodes: int = 10,
    base_eval_seed: int = 1042,
):
    """Evaluate trained models across traffic densities without retraining."""
    all_results = {}
    for model_name, cfg in model_configs.items():
        print(f"\n--- Generalization eval: {model_name} ---")
        density_results = {}
        for density in traffic_densities:
            print(f"  density: {density} vehicles ...", end=" ", flush=True)
            metrics = evaluate_saved_model(
                model_path=cfg["model_path"],
                n_vehicles=density,
                n_eval_episodes=n_eval_episodes,
                base_eval_seed=base_eval_seed,
                use_safety_reward=cfg.get("use_safety_reward", True),
            )
            density_results[f"vehicles_{density}"] = metrics
            print(
                f"success={metrics['success_rate']:.2f} "
                f"offroad={metrics['offroad_rate']:.2f} "
                f"collision={metrics['collision_rate']:.2f}"
            )
        all_results[model_name] = density_results
    return all_results


def flatten_generalization_results(gen_results: dict) -> pd.DataFrame:
    rows = []
    for model_name, density_dict in gen_results.items():
        for density_label, metrics in density_dict.items():
            row = {"model": model_name, "density": density_label}
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows)


def run_full_generalization(model_configs: dict, traffic_densities=(20, 30, 40), n_eval_episodes: int = 10):
    """Run and flatten the full generalization suite."""
    print("=" * 60)
    print("Running generalization suite")
    print(f"  models:    {list(model_configs.keys())}")
    print(f"  densities: {traffic_densities}")
    print(f"  episodes:  {n_eval_episodes} per (model, density) cell")
    print("=" * 60)
    gen_results = run_generalization_suite(
        model_configs=model_configs,
        traffic_densities=traffic_densities,
        n_eval_episodes=n_eval_episodes,
    )
    gen_df = flatten_generalization_results(gen_results)
    return gen_results, gen_df
