"""
XGBoost-based match predictor for Premier League games.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import pickle
import logging

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import xgboost as xgb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Feature columns to use (same as LSTM version for consistency)
FEATURE_COLUMNS = [
    # Home team form
    'home_form_points', 'home_form_wins', 'home_form_draws', 'home_form_losses',
    'home_form_goals_scored', 'home_form_goals_conceded', 'home_form_goal_diff',
    'home_form_clean_sheets',
    # Home venue
    'home_venue_win_rate', 'home_venue_goals_per_game', 'home_venue_conceded_per_game',
    # Home momentum
    'home_win_streak', 'home_unbeaten_streak', 'home_loss_streak',
    # Home league position
    'home_league_position', 'home_points_total', 'home_matches_played',
    # Home volatility (unpredictability)
    'home_volatility',
    # Away team form
    'away_form_points', 'away_form_wins', 'away_form_draws', 'away_form_losses',
    'away_form_goals_scored', 'away_form_goals_conceded', 'away_form_goal_diff',
    'away_form_clean_sheets',
    # Away venue
    'away_venue_win_rate', 'away_venue_goals_per_game', 'away_venue_conceded_per_game',
    # Away momentum
    'away_win_streak', 'away_unbeaten_streak', 'away_loss_streak',
    # Away league position
    'away_league_position', 'away_points_total', 'away_matches_played',
    # Away volatility (unpredictability)
    'away_volatility',
    # Head-to-head
    'h2h_home_wins', 'h2h_draws', 'h2h_away_wins', 'h2h_home_goals', 'h2h_away_goals',
    # Derived
    'form_diff', 'position_diff', 'goals_diff', 'match_volatility',
    'home_attack_vs_away_defense', 'away_attack_vs_home_defense',
    # ELO ratings
    'home_elo', 'away_elo', 'elo_diff', 'elo_home_expected',
    # Betting odds implied probabilities
    'odds_home_prob', 'odds_draw_prob', 'odds_away_prob', 'odds_favorite_margin',
]


def compute_class_weights(y: np.ndarray) -> np.ndarray:
    """
    Compute sample weights to address class imbalance.
    
    Draws are typically underrepresented, so they get higher weights.
    
    Args:
        y: Target array with classes 0 (H), 1 (D), 2 (A)
        
    Returns:
        Array of sample weights
    """
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(y)
    class_weights = compute_class_weight('balanced', classes=classes, y=y)
    
    # Map class weights to sample weights
    weight_map = dict(zip(classes, class_weights))
    sample_weights = np.array([weight_map[yi] for yi in y])
    
    return sample_weights


class XGBoostMatchPredictor:
    """
    XGBoost-based match outcome predictor.
    
    Uses engineered features to predict match results:
    - 0: Home Win
    - 1: Draw  
    - 2: Away Win
    """
    
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        subsample: float = 0.7,
        colsample_bytree: float = 0.7,
        min_child_weight: int = 5,
        reg_alpha: float = 1.0,
        reg_lambda: float = 2.0,
        gamma: float = 0.1,
        random_state: int = 42,
        use_gpu: bool = False,
    ):
        """
        Initialize the XGBoost model with regularization-focused defaults.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth (lower = less overfitting)
            learning_rate: Boosting learning rate (lower = more regularization)
            subsample: Subsample ratio of training instances
            colsample_bytree: Subsample ratio of columns for each tree
            min_child_weight: Minimum sum of instance weight in a child (higher = less overfitting)
            reg_alpha: L1 regularization (higher = more regularization)
            reg_lambda: L2 regularization (higher = more regularization)
            gamma: Minimum loss reduction for split (higher = more regularization)
            random_state: Random seed
            use_gpu: Whether to use GPU acceleration
        """
        self.params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'min_child_weight': min_child_weight,
            'reg_alpha': reg_alpha,
            'reg_lambda': reg_lambda,
            'gamma': gamma,
            'random_state': random_state,
            'objective': 'multi:softprob',
            'num_class': 3,
            'eval_metric': 'mlogloss',
            'tree_method': 'hist',
            'device': 'cuda' if use_gpu else 'cpu',
        }
        
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_columns: List[str] = []
        self.team_encoder: Optional[LabelEncoder] = None
        
    def prepare_features(
        self, 
        feature_df: pd.DataFrame,
        team_to_id: Dict[str, int],
        feature_columns: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare feature matrix and target vector from feature DataFrame.
        
        Args:
            feature_df: DataFrame with computed features
            team_to_id: Team name to ID mapping
            feature_columns: Which columns to use as features
            
        Returns:
            Tuple of (X, y) arrays
        """
        feature_columns = feature_columns or FEATURE_COLUMNS
        
        # Filter to existing columns
        available_cols = [c for c in feature_columns if c in feature_df.columns]
        self.feature_columns = available_cols
        
        # Add team IDs as features (categorical)
        df = feature_df.copy()
        df['HomeTeamID'] = df['HomeTeam'].map(team_to_id).fillna(-1).astype(int)
        df['AwayTeamID'] = df['AwayTeam'].map(team_to_id).fillna(-1).astype(int)
        
        # Create feature matrix
        X = df[available_cols + ['HomeTeamID', 'AwayTeamID']].fillna(0).values.astype(np.float32)
        
        # Create target vector
        result_map = {'H': 0, 'D': 1, 'A': 2}
        y = df['FTR'].map(result_map).values.astype(int)
        
        logger.info(f"Prepared {len(X)} samples with {X.shape[1]} features")
        return X, y
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        early_stopping_rounds: int = 20,
        verbose: bool = True,
        use_class_weights: bool = True,
    ) -> Dict[str, Any]:
        """
        Train the XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            early_stopping_rounds: Stop if no improvement for this many rounds
            verbose: Whether to print training progress
            use_class_weights: Whether to use balanced class weights (helps with draws)
            
        Returns:
            Training history/metrics
        """
        self.model = xgb.XGBClassifier(**self.params)
        
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        # Compute sample weights for class imbalance (especially draws)
        sample_weight = None
        if use_class_weights:
            sample_weight = compute_class_weights(y_train)
        
        self.model.fit(
            X_train, y_train,
            sample_weight=sample_weight,
            eval_set=eval_set,
            verbose=verbose,
        )
        
        # Get training history
        history = {
            'train_loss': self.model.evals_result()['validation_0']['mlogloss'],
        }
        if X_val is not None:
            history['val_loss'] = self.model.evals_result()['validation_1']['mlogloss']
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict match outcomes.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of predicted classes (0=H, 1=D, 2=A)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict match outcome probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of shape (n_samples, 3) with probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        return self.model.predict_proba(X)
    
    def evaluate(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate model on a dataset.
        
        Args:
            X: Feature matrix
            y: True labels
            
        Returns:
            Dictionary with accuracy, F1, and confusion matrix
        """
        y_pred = self.predict(X)
        
        acc = accuracy_score(y, y_pred)
        f1_macro = f1_score(y, y_pred, average='macro')
        cm = confusion_matrix(y, y_pred, labels=[0, 1, 2])
        
        return {
            'accuracy': float(acc),
            'f1_macro': float(f1_macro),
            'cm_h_d_a_00': int(cm[0, 0]),
            'cm_h_d_a_01': int(cm[0, 1]),
            'cm_h_d_a_02': int(cm[0, 2]),
            'cm_h_d_a_10': int(cm[1, 0]),
            'cm_h_d_a_11': int(cm[1, 1]),
            'cm_h_d_a_12': int(cm[1, 2]),
            'cm_h_d_a_20': int(cm[2, 0]),
            'cm_h_d_a_21': int(cm[2, 1]),
            'cm_h_d_a_22': int(cm[2, 2]),
        }
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance scores.
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        feature_names = self.feature_columns + ['HomeTeamID', 'AwayTeamID']
        importance = self.model.feature_importances_
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        })
        df = df.sort_values('importance', ascending=False).reset_index(drop=True)
        return df
    
    def save(self, path: str) -> None:
        """Save model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'params': self.params,
                'feature_columns': self.feature_columns,
            }, f)
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'XGBoostMatchPredictor':
        """Load model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        predictor = cls()
        predictor.model = data['model']
        predictor.params = data['params']
        predictor.feature_columns = data['feature_columns']
        return predictor

