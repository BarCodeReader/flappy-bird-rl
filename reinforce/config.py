"""Hyperparameters for CNN-REINFORCE (On-Policy Monte Carlo Policy Gradient)."""

from dataclasses import asdict, dataclass


@dataclass
class REINFORCEConfig:
    algo: str = "reinforce"
    display_name: str = "CNN-REINFORCE"
    category: str = "On-Policy"
    description: str = (
        "Pure Monte Carlo Policy Gradient (REINFORCE with baseline & return normalization) "
        "using a 512-D CNN visual encoder — no value critic bootstrapping."
    )
    seed: int = 77
    device: str = "auto"

    # Environment
    num_envs: int = 8
    frame_skip: int = 2
    train_score_limit: int = 400

    # Network
    in_channels: int = 12
    feature_dim: int = 512
    num_actions: int = 2
    init_flap_bias: float = -1.2  # sets initial logits [+1.2, -1.2] (~8% flap prior)

    # Training
    total_steps: int = 400_000
    episodes_per_update: int = 12
    microbatch_size: int = 256
    lr: float = 1.5e-4
    gamma: float = 0.99
    ent_coef: float = 0.020
    baseline_momentum: float = 0.95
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
