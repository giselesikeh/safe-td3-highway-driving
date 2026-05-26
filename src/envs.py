"""Environment construction for highway-env experiments."""

from __future__ import annotations

import gymnasium as gym
import highway_env  # noqa: F401  # Registers highway-env environments.
from gymnasium.wrappers import FlattenObservation
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .rewards import SafetyAwareRewardWrapper


def get_env_config(
    n_lanes: int = 4,
    n_vehicles: int = 30,
    episode_duration: int = 60,
    policy_frequency: int = 5,
    simulation_frequency: int = 15,
    vehicles_in_observation: int = 5,
) -> dict:
    """Return the highway-fast-v0 configuration used in the experiments."""
    return {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": vehicles_in_observation,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "normalize": True,
            "order": "sorted",
        },
        "action": {
            "type": "ContinuousAction",
            "longitudinal": True,
            "lateral": True,
            "dynamical": True,
        },
        "lanes_count": n_lanes,
        "vehicles_count": n_vehicles,
        "controlled_vehicles": 1,
        "duration": episode_duration,
        "policy_frequency": policy_frequency,
        "simulation_frequency": simulation_frequency,
        "collision_reward": -1.0,
        "right_lane_reward": 0.1,
        "high_speed_reward": 0.4,
        "lane_change_reward": 0.0,
        "reward_speed_range": [20, 30],
        "normalize_reward": True,
        "offroad_terminal": True,
        "screen_width": 900,
        "screen_height": 220,
        "show_trajectories": False,
    }


def make_highway_env(
    n_vehicles: int = 30,
    episode_duration: int = 60,
    policy_frequency: int = 5,
    seed: int | None = None,
    render_mode: str | None = None,
    flatten_observation: bool = True,
) -> gym.Env:
    """Create and configure a single highway-fast-v0 environment."""
    env = gym.make("highway-fast-v0", render_mode=render_mode)
    env.unwrapped.configure(
        get_env_config(
            n_vehicles=n_vehicles,
            episode_duration=episode_duration,
            policy_frequency=policy_frequency,
        )
    )

    if flatten_observation:
        env = FlattenObservation(env)

    if seed is not None:
        env.reset(seed=seed)
        try:
            env.action_space.seed(seed)
            env.observation_space.seed(seed)
        except Exception:
            pass

    return env


def describe_mdp() -> dict:
    """Describe the MDP in a compact dictionary for reports/notebooks."""
    return {
        "environment": "highway-fast-v0",
        "state_space": "Flattened kinematic observations (ego + 5 nearest vehicles)",
        "action_space": "Continuous [acceleration, steering]",
        "transition_dynamics": "highway-env simulator",
        "reward": "Baseline highway-env reward or safety-aware shaped reward",
        "objective": "Drive safely while avoiding collisions, off-road drift, and unstable control",
        "policy_frequency_hz": 5,
        "episode_duration_seconds": 60,
    }


class OffroadInfoWrapper(gym.Wrapper):
    """Guarantee comparable info keys for baseline and safety-aware environments."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["offroad"] = False
        info.setdefault("crashed", False)
        info["termination_reason"] = None
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        try:
            on_road = bool(self.env.unwrapped.vehicle.on_road)
        except Exception:
            on_road = True

        offroad = not on_road
        crashed = bool(info.get("crashed", False))

        if crashed:
            termination_reason = "collision"
        elif offroad:
            termination_reason = "offroad"
        elif truncated:
            termination_reason = "timeout"
        elif terminated:
            termination_reason = "terminated_other"
        else:
            termination_reason = None

        info["offroad"] = offroad
        info["crashed"] = crashed
        info["termination_reason"] = termination_reason

        return obs, reward, terminated, truncated, info


# Backward-compatible alias used in the original notebook.
_OffroadInfoWrapper = OffroadInfoWrapper


def make_training_env(
    seed: int,
    use_safety_reward: bool = True,
    n_vehicles: int = 30,
    monitor_path: str | None = None,
) -> gym.Env:
    """Create one training/evaluation environment."""
    env = make_highway_env(
        n_vehicles=n_vehicles,
        episode_duration=60,
        policy_frequency=5,
        seed=seed,
        render_mode=None,
        flatten_observation=True,
    )
    env = OffroadInfoWrapper(env)

    if use_safety_reward:
        env = SafetyAwareRewardWrapper(env)

    if monitor_path is not None:
        env = Monitor(env, filename=monitor_path, info_keywords=("crashed", "offroad"))

    return env


def make_training_env_fn(
    seed: int,
    use_safety_reward: bool = True,
    n_vehicles: int = 30,
    monitor_path: str | None = None,
):
    """Factory function for DummyVecEnv."""
    def _init():
        return make_training_env(
            seed=seed,
            use_safety_reward=use_safety_reward,
            n_vehicles=n_vehicles,
            monitor_path=monitor_path,
        )
    return _init


def make_vectorized_training_env(
    n_envs: int = 4,
    base_seed: int = 42,
    use_safety_reward: bool = True,
    n_vehicles: int = 30,
    monitor_path_prefix: str | None = None,
) -> DummyVecEnv:
    """Create a vectorized environment for FastTD3-style training."""
    env_fns = []
    for i in range(n_envs):
        sub_monitor_path = f"{monitor_path_prefix}.{i}" if monitor_path_prefix else None
        env_fns.append(
            make_training_env_fn(
                seed=base_seed + i,
                use_safety_reward=use_safety_reward,
                n_vehicles=n_vehicles,
                monitor_path=sub_monitor_path,
            )
        )
    return DummyVecEnv(env_fns)
