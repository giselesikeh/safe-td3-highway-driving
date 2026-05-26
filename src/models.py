"""TD3 and FastTD3-style model builders."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise

from .seeding import DEVICE, SEED


@dataclass
class TD3Config:
    learning_rate: float = 1e-4
    buffer_size: int = 200_000
    learning_starts: int = 10_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: tuple = (1, "step")
    gradient_steps: int = 1
    action_noise_sigma: float = 0.10
    policy_delay: int = 2
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    net_arch: tuple = (256, 256)
    seed: int = SEED
    device: str = DEVICE
    verbose: int = 1


@dataclass
class FastTD3StyleConfig:
    learning_rate: float = 1e-4
    buffer_size: int = 400_000
    learning_starts: int = 10_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: tuple = (1, "step")
    gradient_steps: int = 4
    action_noise_sigma: float = 0.15
    policy_delay: int = 2
    target_policy_noise: float = 0.1
    target_noise_clip: float = 0.3
    net_arch: tuple = (256, 256)
    n_envs: int = 4
    seed: int = SEED
    device: str = DEVICE
    verbose: int = 1


def make_action_noise(n_actions: int, sigma: float) -> NormalActionNoise:
    """Construct Gaussian exploration noise for TD3."""
    return NormalActionNoise(
        mean=np.zeros(n_actions, dtype=np.float32),
        sigma=sigma * np.ones(n_actions, dtype=np.float32),
    )


_make_action_noise = make_action_noise


def build_td3_model(env, config: TD3Config | None = None) -> TD3:
    """Build a standard single-environment TD3 model."""
    config = config or TD3Config()
    n_actions = env.action_space.shape[-1]
    action_noise = make_action_noise(n_actions, config.action_noise_sigma)

    return TD3(
        policy="MlpPolicy",
        env=env,
        learning_rate=config.learning_rate,
        buffer_size=config.buffer_size,
        learning_starts=config.learning_starts,
        batch_size=config.batch_size,
        tau=config.tau,
        gamma=config.gamma,
        train_freq=config.train_freq,
        gradient_steps=config.gradient_steps,
        action_noise=action_noise,
        policy_delay=config.policy_delay,
        target_policy_noise=config.target_policy_noise,
        target_noise_clip=config.target_noise_clip,
        policy_kwargs=dict(net_arch=list(config.net_arch)),
        verbose=config.verbose,
        seed=config.seed,
        device=config.device,
    )


def build_fasttd3_style_model(env, config: FastTD3StyleConfig | None = None) -> TD3:
    """Build a TD3 model with FastTD3-style throughput-oriented settings."""
    config = config or FastTD3StyleConfig()
    n_actions = env.action_space.shape[-1]
    action_noise = make_action_noise(n_actions, config.action_noise_sigma)

    return TD3(
        policy="MlpPolicy",
        env=env,
        learning_rate=config.learning_rate,
        buffer_size=config.buffer_size,
        learning_starts=config.learning_starts,
        batch_size=config.batch_size,
        tau=config.tau,
        gamma=config.gamma,
        train_freq=config.train_freq,
        gradient_steps=config.gradient_steps,
        action_noise=action_noise,
        policy_delay=config.policy_delay,
        target_policy_noise=config.target_policy_noise,
        target_noise_clip=config.target_noise_clip,
        policy_kwargs=dict(net_arch=list(config.net_arch)),
        verbose=config.verbose,
        seed=config.seed,
        device=config.device,
    )
