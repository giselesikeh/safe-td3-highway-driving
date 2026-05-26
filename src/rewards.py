"""Safety-aware reward shaping for highway driving."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def safe_array(x) -> np.ndarray:
    """Convert an action-like input to a float32 NumPy array."""
    return np.asarray(x, dtype=np.float32)


def compute_speed_reward(env: gym.Env, low: float = 20.0, high: float = 30.0) -> float:
    """Reward speeds inside the highway-appropriate range."""
    speed = float(env.unwrapped.vehicle.speed)
    if speed <= 0.0:
        return 0.0
    return float(np.clip((speed - low) / max(high - low, 1e-6), 0.0, 1.0))


def compute_lane_reward(env: gym.Env) -> float:
    """Reward staying close to the center of the current lane."""
    try:
        vehicle = env.unwrapped.vehicle
        _, lateral = vehicle.lane.local_coordinates(vehicle.position)
        return max(0.0, 1.0 - abs(float(lateral)) / 1.0)
    except Exception:
        return 0.0


def compute_lane_deviation_penalty(env: gym.Env, weight: float = 0.3) -> float:
    """Penalize lateral deviation from lane center."""
    try:
        vehicle = env.unwrapped.vehicle
        _, lateral = vehicle.lane.local_coordinates(vehicle.position)
        return -weight * abs(float(lateral))
    except Exception:
        return 0.0


def compute_collision_penalty(info: dict, penalty: float = -20.0) -> float:
    """Return the collision penalty if the simulator reports a crash."""
    return penalty if bool(info.get("crashed", False)) else 0.0


def compute_offroad_penalty(on_road: bool, penalty: float = -6.0) -> float:
    """Return the off-road penalty when the ego vehicle leaves the road."""
    return 0.0 if on_road else penalty


def compute_smoothness_penalty(action, prev_action, lam: float = 0.05) -> float:
    """Penalize abrupt changes in consecutive actions."""
    if prev_action is None:
        return 0.0
    return -lam * float(np.sum((safe_array(action) - safe_array(prev_action)) ** 2))


def compute_steering_penalty(action, weight: float = 0.03, steering_index: int = 1) -> float:
    """Penalize large steering magnitudes. Action order is [acceleration, steering]."""
    return -weight * float(action[steering_index] ** 2)


class SafetyAwareRewardWrapper(gym.Wrapper):
    """Replace the environment reward with a safety-aware shaped reward."""

    def __init__(
        self,
        env: gym.Env,
        lambda_smoothness: float = 0.05,
        speed_weight: float = 1.0,
        lane_weight: float = 1.5,
        collision_weight: float = 1.0,
        offroad_weight: float = 1.0,
        collision_penalty_value: float = -20.0,
        offroad_penalty_value: float = -6.0,
        lane_deviation_penalty_weight: float = 0.3,
        steering_penalty_weight: float = 0.03,
        steering_index: int = 1,
        alive_reward: float = 0.5,
    ):
        super().__init__(env)
        self.lambda_smoothness = lambda_smoothness
        self.speed_weight = speed_weight
        self.lane_weight = lane_weight
        self.collision_weight = collision_weight
        self.offroad_weight = offroad_weight
        self.collision_penalty_value = collision_penalty_value
        self.offroad_penalty_value = offroad_penalty_value
        self.lane_deviation_penalty_weight = lane_deviation_penalty_weight
        self.steering_penalty_weight = steering_penalty_weight
        self.steering_index = steering_index
        self.alive_reward = alive_reward
        self.prev_action = None

    def reset(self, **kwargs):
        self.prev_action = None
        obs, info = self.env.reset(**kwargs)
        info["offroad"] = False
        info.setdefault("crashed", False)
        info["termination_reason"] = None
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        try:
            on_road = bool(self.env.unwrapped.vehicle.on_road)
        except Exception:
            on_road = True

        r_alive = self.alive_reward
        r_speed = self.speed_weight * compute_speed_reward(self.env)
        r_lane = self.lane_weight * compute_lane_reward(self.env)
        r_lane_dev = compute_lane_deviation_penalty(
            self.env, weight=self.lane_deviation_penalty_weight
        )
        r_collision = self.collision_weight * compute_collision_penalty(
            info, self.collision_penalty_value
        )
        r_offroad = self.offroad_weight * compute_offroad_penalty(
            on_road, self.offroad_penalty_value
        )
        r_smooth = compute_smoothness_penalty(
            action, self.prev_action, lam=self.lambda_smoothness
        )
        r_steer = compute_steering_penalty(
            action, weight=self.steering_penalty_weight, steering_index=self.steering_index
        )

        shaped_reward = (
            r_alive + r_speed + r_lane + r_lane_dev
            + r_collision + r_offroad + r_smooth + r_steer
        )

        offroad = not on_road
        if bool(info.get("crashed", False)):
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
        info.setdefault("crashed", bool(info.get("crashed", False)))
        info["termination_reason"] = termination_reason
        info["reward_terms"] = {
            "alive_reward": r_alive,
            "speed_reward": r_speed,
            "lane_reward": r_lane,
            "lane_deviation_penalty": r_lane_dev,
            "collision_penalty": r_collision,
            "offroad_penalty": r_offroad,
            "smoothness_penalty": r_smooth,
            "steering_penalty": r_steer,
            "total_shaped_reward": shaped_reward,
        }

        self.prev_action = safe_array(action).copy()
        return obs, shaped_reward, terminated, truncated, info
