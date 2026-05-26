"""Reward-independent safety and behavior-quality metrics."""

from __future__ import annotations

import numpy as np

STEERING_INDEX = 1


def compute_action_variance(actions) -> float:
    actions = np.asarray(actions, dtype=np.float32)
    if len(actions) <= 1:
        return 0.0
    return float(np.var(actions, axis=0).mean())


def compute_steering_jerk(actions, steering_index: int = STEERING_INDEX) -> float:
    actions = np.asarray(actions, dtype=np.float32)
    if len(actions) < 3:
        return 0.0
    steering = actions[:, steering_index]
    jerk = np.diff(steering, n=2)
    return float(np.mean(np.abs(jerk)))


def compute_lane_deviation(lateral_offsets) -> float:
    lateral_offsets = np.asarray(lateral_offsets, dtype=np.float32)
    if len(lateral_offsets) == 0:
        return 0.0
    return float(np.mean(np.abs(lateral_offsets)))


def compute_max_lane_deviation(lateral_offsets) -> float:
    lateral_offsets = np.asarray(lateral_offsets, dtype=np.float32)
    if len(lateral_offsets) == 0:
        return 0.0
    return float(np.max(np.abs(lateral_offsets)))


def compute_success_rate(collisions, offroads) -> float:
    collisions = np.asarray(collisions, dtype=np.int32)
    offroads = np.asarray(offroads, dtype=np.int32)
    if len(collisions) == 0:
        return 0.0
    success = np.logical_and(collisions == 0, offroads == 0)
    return float(np.mean(success))


def get_lateral_offset(env) -> float:
    try:
        vehicle = env.unwrapped.vehicle
        lane = vehicle.lane
        _, lateral = lane.local_coordinates(vehicle.position)
        return float(lateral)
    except Exception:
        return 0.0


def summarize_episode_metrics(
    episode_rewards,
    episode_lengths,
    episode_collisions,
    episode_offroads,
    all_episode_actions,
    all_episode_lane_deviations,
) -> dict:
    """Aggregate per-episode raw data into final report metrics."""
    n = len(episode_rewards)
    if n == 0:
        return {k: 0.0 for k in [
            "average_episodic_reward", "average_episode_length",
            "collision_rate", "offroad_rate", "success_rate",
            "mean_action_variance", "mean_steering_jerk",
            "mean_lane_deviation", "mean_max_lane_deviation",
        ]}

    return {
        "average_episodic_reward": float(np.mean(episode_rewards)),
        "average_episode_length": float(np.mean(episode_lengths)),
        "collision_rate": float(np.mean(episode_collisions)),
        "offroad_rate": float(np.mean(episode_offroads)),
        "success_rate": compute_success_rate(episode_collisions, episode_offroads),
        "mean_action_variance": float(np.mean([compute_action_variance(a) for a in all_episode_actions])),
        "mean_steering_jerk": float(np.mean([compute_steering_jerk(a) for a in all_episode_actions])),
        "mean_lane_deviation": float(np.mean([compute_lane_deviation(d) for d in all_episode_lane_deviations])),
        "mean_max_lane_deviation": float(np.mean([compute_max_lane_deviation(d) for d in all_episode_lane_deviations])),
    }
