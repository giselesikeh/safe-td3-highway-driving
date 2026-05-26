"""Video recording utilities."""

from __future__ import annotations

import pandas as pd
import imageio
from stable_baselines3 import TD3

from .envs import OffroadInfoWrapper, make_highway_env
from .rewards import SafetyAwareRewardWrapper
from .paths import OUTPUT_DIR, VIDEOS_DIR, ensure_project_dirs
from .seeding import SEED


def record_multi_episode_video(
    model,
    filename: str,
    n_episodes: int = 5,
    n_vehicles: int = 30,
    use_safety_reward: bool = True,
    base_eval_seed: int = 1042,
    max_steps_per_episode: int = 300,
    fps: int = 15,
):
    """Record a multi-episode rollout video and CSV episode log."""
    ensure_project_dirs()
    env = make_highway_env(
        n_vehicles=n_vehicles,
        episode_duration=60,
        policy_frequency=5,
        seed=base_eval_seed,
        render_mode="rgb_array",
        flatten_observation=True,
    )
    # Important: apply this for both baseline and safety-aware videos so logs
    # match the evaluation pipeline.
    env = OffroadInfoWrapper(env)
    if use_safety_reward:
        env = SafetyAwareRewardWrapper(env)

    frames = []
    episode_log = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=base_eval_seed + ep)
        terminated, truncated = False, False
        step, collided, offroad = 0, 0, 0
        last_frame = None

        while not (terminated or truncated) and step < max_steps_per_episode:
            frame = env.render()
            frames.append(frame)
            last_frame = frame

            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)

            if info.get("crashed", False):
                collided = 1
            if info.get("offroad", False):
                offroad = 1
            step += 1

        termination_reason = info.get("termination_reason") or (
            "collision" if collided else
            "offroad" if offroad else
            "timeout" if truncated else
            "unknown"
        )
        episode_log.append({
            "episode": ep,
            "length": step,
            "collision": collided,
            "offroad": offroad,
            "termination_reason": termination_reason,
        })

        if last_frame is not None:
            for _ in range(10):
                frames.append(last_frame)

    video_path = VIDEOS_DIR / filename
    imageio.mimsave(video_path, frames, fps=fps, macro_block_size=1)

    log_path = OUTPUT_DIR / filename.replace(".mp4", "_episode_log.csv")
    pd.DataFrame(episode_log).to_csv(log_path, index=False)
    env.close()
    print(f"Saved video: {video_path}")
    return pd.DataFrame(episode_log)


def load_models_for_video(model_configs: dict):
    """Load all model checkpoints with matching placeholder environments."""
    loaded = {}
    for model_name, cfg in model_configs.items():
        model_path = cfg["model_path"]
        use_safety_reward = cfg.get("use_safety_reward", True)
        placeholder_env = make_highway_env(
            n_vehicles=30,
            episode_duration=60,
            policy_frequency=5,
            seed=SEED,
        )
        placeholder_env = OffroadInfoWrapper(placeholder_env)
        if use_safety_reward:
            placeholder_env = SafetyAwareRewardWrapper(placeholder_env)
        model = TD3.load(model_path, env=placeholder_env)
        loaded[model_name] = (model, use_safety_reward)
        placeholder_env.close()
        print(f"Loaded: {model_name}")
    return loaded


def record_all_final_videos(loaded_models: dict, n_episodes: int = 5, n_vehicles: int = 30):
    """Record one multi-episode video for each loaded model."""
    video_logs = {}
    for model_name, (model, use_safety_reward) in loaded_models.items():
        print(f"\nRecording video: {model_name}")
        log = record_multi_episode_video(
            model=model,
            filename=f"{model_name}_final.mp4",
            n_episodes=n_episodes,
            n_vehicles=n_vehicles,
            use_safety_reward=use_safety_reward,
        )
        video_logs[model_name] = log
        print(f"  episode lengths: {log['length'].tolist()}")
        print(f"  outcomes: {log['termination_reason'].value_counts().to_dict()}")
    return video_logs
