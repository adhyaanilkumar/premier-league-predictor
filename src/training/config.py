"""
Hyperparameter configuration for the training pipeline.
"""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    # Data
    data_dir: str = "data"
    min_season: str = "2000-01"

    # Sequences & features
    sequence_length: int = 5

    # Optimization
    batch_size: int = 64
    epochs: int = 25
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0

    # Model
    team_emb_dim: int = 64
    lstm_hidden_dim: int = 128
    lstm_layers: int = 1
    mlp_hidden_dim: int = 256
    dropout: float = 0.3

    # Misc
    device: str = "cuda"
    checkpoint_dir: str = "models"
    early_stopping_patience: int = 5



