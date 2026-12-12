"""Hyperparameters for CNN-D3QN (Double + Dueling DQN, Off-Policy)."""

from dataclasses import asdict, dataclass


@dataclass
class D3QNConfig:
    algo: str = "d3qn"
    display_name: str = "CNN-D3QN"
    category: str = "Off-Policy"
    description: str = (
        "Double + Dueling Deep Q-Network with 512-D CNN visual encoder, separate Value/Advantage "
        "streams, Double-Q target decoupling to prevent overestimation, and soft Polyak target updates."
    )
    seed: int = 108
    device: str = "auto"

    # Environment
    num_envs: int = 4
    frame_skip: int = 2
    train_score_limit: int = 400

    # Network
    in_channels: int = 12
    feature_dim: int = 512
    dueling_hidden: int = 256
    num_actions: int = 2

    # Training
    total_steps: int = 500_000
    buffer_size: int = 50_000
    batch_size: int = 64
    learning_starts: int = 8_000
    train_freq: int = 4
    tau: float = 0.005  # soft Polyak update
    lr: float = 1.5e-4
    gamma: float = 0.99
    max_grad_norm: float = 10.0

    # Exploration
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 120_000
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
