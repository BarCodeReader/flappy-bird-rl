"""Hyperparameters for CNN-DQN (Off-Policy)."""

from dataclasses import asdict, dataclass


@dataclass
class DQNConfig:
    algo: str = "dqn"
    display_name: str = "CNN-DQN"
    category: str = "Off-Policy"
    description: str = (
        "Classic Nature Deep Q-Network with 3-layer CNN visual encoder (512-D features), "
        "uint8 Experience Replay Buffer, hard-synced Target Network, and Flappy-aware ε-greedy exploration."
    )
    seed: int = 42
    device: str = "auto"

    # Environment
    num_envs: int = 4
    frame_skip: int = 2
    train_score_limit: int = 400

    # Network
    in_channels: int = 12
    feature_dim: int = 512
    num_actions: int = 2

    # Training
    total_steps: int = 250_000
    buffer_size: int = 50_000
    batch_size: int = 64
    learning_starts: int = 8_000
    train_freq: int = 4
    target_update_freq: int = 2_000  # gradient steps
    lr: float = 1.5e-4
    lr_end: float = 3.0e-5
    gamma: float = 0.99
    max_grad_norm: float = 10.0

    # Exploration (Flappy-aware random flap prior)
    eps_start: float = 1.0
    eps_end: float = 0.04
    eps_decay_steps: int = 100_000
    explore_flap_prob: float = 0.12

    # Logging & Evaluation
    log_interval_steps: int = 2_000
    eval_interval_steps: int = 25_000
    eval_episodes: int = 6
    eval_score_limit: int = 250
    early_stop_eval_mean: float = 230.0
    early_stop_patience: int = 2

    def to_dict(self) -> dict:
        return asdict(self)
