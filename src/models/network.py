"""
Neural network architectures for Premier League match prediction.

Implements:
- MatchPredictor: sequence-based BiLSTM with attention
- HybridMatchPredictor: combines sequence encoders with static context features
"""

from typing import Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """Simple self-attention over temporal sequences."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, hidden_dim)

        Returns:
            context: (batch, hidden_dim)
            attn_weights: (batch, seq_len)
        """
        # (batch, seq_len, 1)
        scores = self.proj(x)
        # (batch, seq_len)
        scores = scores.squeeze(-1)
        attn_weights = F.softmax(scores, dim=-1)
        # (batch, 1, seq_len)
        attn_weights_expanded = attn_weights.unsqueeze(1)
        # (batch, hidden_dim)
        context = torch.bmm(attn_weights_expanded, x).squeeze(1)
        return context, attn_weights


class TeamSequenceEncoder(nn.Module):
    """
    Encodes a sequence of matches for a single team using a BiLSTM + attention.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.attention = SelfAttention(hidden_dim * 2)

    def forward(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            seq: (batch, seq_len, input_dim)

        Returns:
            encoded: (batch, hidden_dim * 2)
            attn_weights: (batch, seq_len)
        """
        outputs, _ = self.lstm(seq)  # (batch, seq_len, hidden_dim * 2)
        context, attn = self.attention(outputs)
        return context, attn


class MatchPredictor(nn.Module):
    """
    Sequence-based match outcome predictor.

    Uses separate BiLSTM encoders for home and away team sequences, then
    combines them with learned team embeddings to classify the match outcome.
    """

    def __init__(
        self,
        num_teams: int,
        seq_input_dim: int,
        sequence_length: int,
        team_emb_dim: int = 64,
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 1,
        mlp_hidden_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_teams = num_teams
        self.sequence_length = sequence_length

        # Team embeddings
        self.team_embedding = nn.Embedding(num_embeddings=num_teams, embedding_dim=team_emb_dim)

        # Sequence encoders
        self.home_encoder = TeamSequenceEncoder(
            input_dim=seq_input_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_layers,
            dropout=dropout,
        )
        self.away_encoder = TeamSequenceEncoder(
            input_dim=seq_input_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_layers,
            dropout=dropout,
        )

        seq_rep_dim = lstm_hidden_dim * 2  # bidirectional

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(seq_rep_dim * 2 + team_emb_dim * 2, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, 3),  # 3-way classification: Home / Draw / Away
        )

    def forward(
        self,
        home_team_id: torch.Tensor,
        away_team_id: torch.Tensor,
        home_sequence: torch.Tensor,
        away_sequence: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            home_team_id: (batch,)
            away_team_id: (batch,)
            home_sequence: (batch, seq_len, seq_input_dim)
            away_sequence: (batch, seq_len, seq_input_dim)

        Returns:
            logits: (batch, 3)
        """
        # Team embeddings
        home_emb = self.team_embedding(home_team_id)  # (batch, team_emb_dim)
        away_emb = self.team_embedding(away_team_id)  # (batch, team_emb_dim)

        # Encode sequences
        home_seq_enc, _ = self.home_encoder(home_sequence)
        away_seq_enc, _ = self.away_encoder(away_sequence)

        # Concatenate representations
        x = torch.cat([home_emb, away_emb, home_seq_enc, away_seq_enc], dim=-1)
        logits = self.classifier(x)
        return logits


class HybridMatchPredictor(nn.Module):
    """
    Hybrid model that combines temporal sequences with static context features.

    This model extends MatchPredictor by concatenating engineered features
    (from FeatureBuilder) to the combined representation before classification.
    
    Uses pre-computed volatility values (based on historical result variance)
    to calibrate prediction confidence at inference time. Higher volatility
    teams get softer probability distributions.
    """

    def __init__(
        self,
        num_teams: int,
        seq_input_dim: int,
        static_feat_dim: int,
        sequence_length: int,
        team_emb_dim: int = 64,
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 1,
        mlp_hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_teams = num_teams
        self.sequence_length = sequence_length
        self.static_feat_dim = static_feat_dim

        # Team embeddings
        self.team_embedding = nn.Embedding(num_embeddings=num_teams, embedding_dim=team_emb_dim)

        # Sequence encoders
        self.home_encoder = TeamSequenceEncoder(
            input_dim=seq_input_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_layers,
            dropout=dropout,
        )
        self.away_encoder = TeamSequenceEncoder(
            input_dim=seq_input_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_layers,
            dropout=dropout,
        )

        seq_rep_dim = lstm_hidden_dim * 2  # bidirectional

        # Classifier combines team embeddings, sequence encodings, and static features
        self.classifier = nn.Sequential(
            nn.Linear(seq_rep_dim * 2 + team_emb_dim * 2 + static_feat_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, 3),
        )

    def forward(
        self,
        home_team_id: torch.Tensor,
        away_team_id: torch.Tensor,
        home_sequence: torch.Tensor,
        away_sequence: torch.Tensor,
        features: torch.Tensor,
        home_volatility: torch.Tensor = None,
        away_volatility: torch.Tensor = None,
        apply_volatility: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            home_team_id: (batch,)
            away_team_id: (batch,)
            home_sequence: (batch, seq_len, seq_input_dim)
            away_sequence: (batch, seq_len, seq_input_dim)
            features: (batch, static_feat_dim)
            home_volatility: (batch,) Pre-computed home team volatility (0-1)
            away_volatility: (batch,) Pre-computed away team volatility (0-1)
            apply_volatility: If True, apply volatility temperature scaling.
                              Should be False during training, True during inference.

        Returns:
            logits: (batch, 3) - optionally scaled by team volatility
        """
        home_emb = self.team_embedding(home_team_id)
        away_emb = self.team_embedding(away_team_id)

        home_seq_enc, _ = self.home_encoder(home_sequence)
        away_seq_enc, _ = self.away_encoder(away_sequence)

        x = torch.cat([home_emb, away_emb, home_seq_enc, away_seq_enc, features], dim=-1)
        logits = self.classifier(x)

        # Only apply volatility temperature scaling during inference, not training
        # This allows the model to learn sharp predictions while still
        # providing calibrated uncertainty estimates at inference time
        if apply_volatility and home_volatility is not None and away_volatility is not None:
            # Combined match volatility: base temperature of 1.0 + scaled volatilities
            # Volatility is 0-1, so max temperature is 1 + 0.5 + 0.5 = 2.0
            temperature = 1.0 + 0.5 * home_volatility + 0.5 * away_volatility
            
            # Scale logits by temperature (higher temp = softer probabilities)
            logits = logits / temperature.unsqueeze(-1)
        
        return logits



