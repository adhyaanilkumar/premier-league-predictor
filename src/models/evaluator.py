"""
Evaluation utilities for Premier League match prediction models.
"""

from typing import Dict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module, 
    loader: DataLoader, 
    device: str = "cpu",
    apply_volatility: bool = True,
) -> Dict[str, float]:
    """
    Evaluate a trained model on a dataset.

    Args:
        model: The trained model to evaluate
        loader: DataLoader with test/validation data
        device: Device to run evaluation on
        apply_volatility: Whether to apply volatility temperature scaling.
                          Should be True during inference for calibrated probabilities.

    Returns:
        Dictionary with accuracy, macro F1, and per-class metrics.
    """
    model.eval()
    device_t = torch.device(device)
    model.to(device_t)

    all_preds = []
    all_targets = []

    for batch in loader:
        home_id = batch["home_team_id"].to(device_t)
        away_id = batch["away_team_id"].to(device_t)
        features = batch["features"].to(device_t)
        home_seq = batch["home_sequence"].to(device_t)
        away_seq = batch["away_sequence"].to(device_t)
        target = batch["target"].to(device_t)
        
        # Get volatility values if available
        home_vol = batch.get("home_volatility")
        away_vol = batch.get("away_volatility")
        if home_vol is not None:
            home_vol = home_vol.to(device_t)
        if away_vol is not None:
            away_vol = away_vol.to(device_t)

        # Call model with volatility for temperature scaling
        try:
            logits = model(
                home_team_id=home_id,
                away_team_id=away_id,
                home_sequence=home_seq,
                away_sequence=away_seq,
                features=features,
                home_volatility=home_vol,
                away_volatility=away_vol,
                apply_volatility=apply_volatility,
            )
        except TypeError:
            # Fallback for models without volatility parameters
            try:
                logits = model(
                    home_team_id=home_id,
                    away_team_id=away_id,
                    home_sequence=home_seq,
                    away_sequence=away_seq,
                    features=features,
                )
            except TypeError:
                logits = model(
                    home_team_id=home_id,
                    away_team_id=away_id,
                    home_sequence=home_seq,
                    away_sequence=away_seq,
                )

        preds = torch.argmax(logits, dim=-1)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(target.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "cm_h_d_a_00": int(cm[0, 0]),
        "cm_h_d_a_01": int(cm[0, 1]),
        "cm_h_d_a_02": int(cm[0, 2]),
        "cm_h_d_a_10": int(cm[1, 0]),
        "cm_h_d_a_11": int(cm[1, 1]),
        "cm_h_d_a_12": int(cm[1, 2]),
        "cm_h_d_a_20": int(cm[2, 0]),
        "cm_h_d_a_21": int(cm[2, 1]),
        "cm_h_d_a_22": int(cm[2, 2]),
    }


def compute_team_volatility_from_data(feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute team volatility rankings from historical match data.
    
    This extracts the volatility values that were computed by the FeatureBuilder
    based on variance in team results. Higher volatility indicates more 
    unpredictable teams where factors like player mindset, fitness, motivation,
    and morale have greater impact on outcomes.
    
    Args:
        feature_df: DataFrame with computed features including volatility
        
    Returns:
        DataFrame with columns ['team', 'avg_volatility'] sorted descending
    """
    # Get unique teams from home and away
    home_vol = feature_df[['HomeTeam', 'home_volatility']].copy()
    home_vol.columns = ['team', 'volatility']
    
    away_vol = feature_df[['AwayTeam', 'away_volatility']].copy()
    away_vol.columns = ['team', 'volatility']
    
    # Combine and calculate average volatility per team
    all_vol = pd.concat([home_vol, away_vol], ignore_index=True)
    team_volatility = all_vol.groupby('team')['volatility'].mean().reset_index()
    team_volatility.columns = ['team', 'avg_volatility']
    team_volatility = team_volatility.sort_values('avg_volatility', ascending=False).reset_index(drop=True)
    
    return team_volatility
