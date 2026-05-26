# Safe TD3 Highway Driving

Safety-aware continuous-control reinforcement learning for autonomous highway driving using **Twin Delayed Deep Deterministic Policy Gradient (TD3)** and a **FastTD3-style** training setup in `highway-env`.

This repository compares standard TD3 and a vectorized FastTD3-style variant under two reward settings:

1. the baseline `highway-env` reward, and
2. a safety-aware shaped reward designed to discourage collision, off-road drift, unstable steering, and poor lane keeping.

The main lesson is that reward-only evaluation can be misleading. In autonomous highway driving, an agent may appear successful by reducing collisions while still learning unsafe behavior such as drifting off-road. This project therefore evaluates policies using safety and behavior-quality metrics beyond episodic reward.

---

## Project overview

The project trains and evaluates four agents:

| Model | Algorithm setup | Reward setting |
|---|---|---|
| `TD3_safety_aware` | Standard TD3 | Safety-aware shaped reward |
| `FastTD3_style_safety_aware` | TD3 with vectorized rollouts and higher update ratio | Safety-aware shaped reward |
| `TD3_baseline` | Standard TD3 | Baseline `highway-env` reward |
| `FastTD3_style_baseline` | TD3 with vectorized rollouts and higher update ratio | Baseline `highway-env` reward |

The FastTD3-style variant keeps the same TD3 objective but changes the training setup: vectorized environments, more gradient steps, larger replay buffer, and adjusted target/action noise.

---

## Environment

The experiments use `highway-fast-v0` from `highway-env`.

Key configuration:

- observation: flattened kinematic features for the ego vehicle and nearest vehicles,
- action: continuous `[acceleration, steering]`,
- training traffic density: 30 vehicles,
- generalization densities: 20, 30, and 40 vehicles,
- control frequency: 5 Hz,
- episode duration: 60 seconds.

The 5 Hz control frequency is important because it allows the agent to make steering decisions frequently enough for stable lane keeping.

---

## Safety-aware reward

The safety-aware reward combines:

```text
alive reward
+ speed reward
+ lane-centering reward
- lane-deviation penalty
- collision penalty
- off-road penalty
- smoothness penalty
- steering penalty
```

This reward is implemented in `src/rewards.py`.

The goal is not only to maximize reward, but to learn driving behavior that is stable, on-road, collision-free, and smooth.

---

## Evaluation metrics

In addition to episodic reward, the project reports:

- collision rate,
- off-road rate,
- success rate,
- average episode length,
- action variance,
- steering jerk,
- mean lane deviation,
- maximum lane deviation.

These metrics are implemented in `src/metrics.py` and are used throughout final evaluation and generalization testing.

---

## Repository structure

```text
safe-td3-highway-driving/
├── README.md
├── requirements.txt
├── LICENSE
├── configs/
│   └── default_config.json
├── notebooks/
│   └── training_notebook.ipynb
├── src/
│   ├── envs.py
│   ├── rewards.py
│   ├── models.py
│   ├── metrics.py
│   ├── evaluation.py
│   ├── training.py
│   ├── plotting.py
│   ├── video.py
│   ├── io_utils.py
│   ├── paths.py
│   └── seeding.py
├── scripts/
│   ├── train_all.py
│   ├── evaluate_all.py
│   └── record_videos.py
├── outputs/
├── curves/
├── videos/
├── docs/
└── assets/
```

The demo notebook is intentionally not included. The repository is structured around reproducible training and evaluation.

---

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

For Colab, you can also run:

```bash
pip install highway-env stable-baselines3[extra] imageio pandas matplotlib tqdm
```

---

## Training

Train the full four-model matrix:

```bash
python scripts/train_all.py
```

For a shorter smoke test:

```bash
python scripts/train_all.py --timesteps 2000 --eval-freq 1000
```

By default, the full experiment trains each model for 150,000 steps.

Outputs are saved to:

```text
outputs/
```

---

## Evaluation

After training, run:

```bash
python scripts/evaluate_all.py
```

This produces:

```text
outputs/final_results.json
outputs/final_results.csv
outputs/final_generalization.json
outputs/final_generalization.csv
outputs/final_per_episode_details/
curves/
```

---

## Video recording

To record final multi-episode videos:

```bash
python scripts/record_videos.py
```

Videos are saved to:

```text
videos/
```

Video episode logs are saved to:

```text
outputs/
```

---

## Notebook workflow

A cleaned training notebook is provided at:

```text
notebooks/training_notebook.ipynb
```

It is intended for interactive reproduction and explanation. The command-line scripts are recommended for cleaner full runs.

---

## Key contribution

This project provides a reproducible TD3/FastTD3-style reinforcement learning pipeline for autonomous highway driving with:

- safety-aware reward shaping,
- behavior-level policy evaluation,
- traffic-density generalization tests,
- rollout video analysis,
- clean modular research-code structure.

The central finding is that standard reward and success metrics are not sufficient for safe RL evaluation. Policies should also be assessed using behavioral metrics such as off-road rate, lane deviation, steering jerk, and action variance.

---

## Authors

- Gisele Wiykiynyuy
- Tivdzua Lubem Noah
- Venera Bikbulatova

Reinforcement Learning Course Project, 2026.

---

## License

This project is released under the MIT License.
