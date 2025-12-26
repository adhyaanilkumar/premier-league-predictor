"""
Training utilities for Premier League match prediction models.

Provides:
- Trainer: high-level training loop with validation and checkpointing
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class TrainerConfig:
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    grad_clip: float = 1.0
    checkpoint_dir: str = "models"
    early_stopping_patience: int = 5


class Trainer:
    """
    Generic trainer for match prediction models.

    Expects batches from SequenceMatchDataset:
      {
        'home_team_id': LongTensor (B,),
        'away_team_id': LongTensor (B,),
        'features': FloatTensor (B, F),
        'home_sequence': FloatTensor (B, L, D),
        'away_sequence': FloatTensor (B, L, D),
        'target': LongTensor (B,)
      }
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainerConfig,
        class_weights: Optional[torch.Tensor] = None,
        use_static_features: bool = True,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device(config.device)
        self.use_static_features = use_static_features

        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device) if class_weights is not None else None)
        self.optimizer = optim.Adam(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=2
        )

        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0

        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _step(self, batch: Dict[str, torch.Tensor], train: bool) -> float:
        self.model.train(train)

        home_id = batch["home_team_id"].to(self.device)
        away_id = batch["away_team_id"].to(self.device)
        features = batch["features"].to(self.device)
        home_seq = batch["home_sequence"].to(self.device)
        away_seq = batch["away_sequence"].to(self.device)
        target = batch["target"].to(self.device)

        if train:
            self.optimizer.zero_grad()

        if self.use_static_features:
            # Hybrid model
            logits = self.model(
                home_team_id=home_id,
                away_team_id=away_id,
                home_sequence=home_seq,
                away_sequence=away_seq,
                features=features,
            )
        else:
            # Sequence-only model
            logits = self.model(
                home_team_id=home_id,
                away_team_id=away_id,
                home_sequence=home_seq,
                away_sequence=away_seq,
            )

        loss = self.criterion(logits, target)

        if train:
            loss.backward()
            if self.config.grad_clip is not None and self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()

        return loss.item()

    def _run_epoch(self, train: bool) -> float:
        loader = self.train_loader if train else self.val_loader
        desc = "Train" if train else "Val"
        total_loss = 0.0
        n_batches = 0

        with torch.set_grad_enabled(train):
            for batch in tqdm(loader, desc=desc, leave=False):
                loss = self._step(batch, train=train)
                total_loss += loss
                n_batches += 1

        return total_loss / max(n_batches, 1)

    def fit(self) -> Dict[str, Any]:
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._run_epoch(train=True)
            val_loss = self._run_epoch(train=False)

            self.scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            print(
                f"Epoch {epoch}/{self.config.epochs} "
                f"- train_loss: {train_loss:.4f} val_loss: {val_loss:.4f}"
            )

            # Early stopping & checkpointing
            if val_loss < self.best_val_loss - 1e-4:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self._save_checkpoint()
            else:
                self.epochs_without_improvement += 1

            if (
                self.config.early_stopping_patience is not None
                and self.epochs_without_improvement >= self.config.early_stopping_patience
            ):
                print("Early stopping triggered.")
                break

        # Load best model weights
        self._load_checkpoint()
        return history

    def _checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "match_predictor.pt"

    def _save_checkpoint(self) -> None:
        torch.save(self.model.state_dict(), self._checkpoint_path())

    def _load_checkpoint(self) -> None:
        path = self._checkpoint_path()
        if path.exists():
            self.model.load_state_dict(torch.load(path, map_location=self.device))



