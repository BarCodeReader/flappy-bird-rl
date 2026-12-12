"""Hyperparameters for CNN-A2C (On-Policy Advantage Actor-Critic)."""

from dataclasses import asdict, dataclass


@dataclass
class A2CConfig:
    algo: str = "a2c"
    display_name: str = "CNN-A2C"
    category: str = "On-Policy"
    description: str = (
        "Synchronous Advantage Actor-Critic with 10 parallel vision environments, shared 512-D CNN "
        "backbone, Generalized Advantage Estimation (GAE), and entropy regularization."
    )
    seed: int = 2024
    device: str = "auto"

    # Environment
    num_envs: int = 10
    frame_skip: int = 2
    train_score_limit: int = 400

    # Network
    in_channels: int = 12
    feature_dim: int = 512
    num_actions: int = 2
    init_flap_bias: float = -1.2

    # Training
    total_steps: int = 800_000
    n_steps: int = 16  # batch = 10 * 16 = 160 transitions per sync update
    lr: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    ent_coef: float = 0.025
    ent_coef_end: float = 0.004
    max_grad_norm: float = 0.5

    # Logging & Evaluation
    log_interval_steps: int = 2_000
    eval_interval_steps: int = 25_000
    eval_episodes: int = 6
    eval_score_limit: int = 250
    early_stop_eval_mean: float = 230.0
    early_stop_patience: int = 2

    def to_dict(self) -> dict:
        return asdict(self)
