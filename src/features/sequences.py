"""
Sequence Builder for LSTM Model
Creates time-series sequences of team performance for the LSTM model.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
import torch
from torch.utils.data import Dataset, DataLoader
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MatchSequenceDataset(Dataset):
    """
    PyTorch Dataset for match prediction.
    
    Each sample contains:
    - Home team ID
    - Away team ID
    - Feature vector (form, h2h, momentum, etc.)
    - Target (0: Home Win, 1: Draw, 2: Away Win)
    """
    
    # Feature columns to use (excluding identifiers)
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
        # ELO ratings (added by pipeline)
        'home_elo', 'away_elo', 'elo_diff', 'elo_home_expected',
        # Betting odds implied probabilities (added by pipeline)
        'odds_home_prob', 'odds_draw_prob', 'odds_away_prob', 'odds_favorite_margin',
    ]
    
    def __init__(
        self,
        feature_df: pd.DataFrame,
        team_to_id: Dict[str, int],
        feature_columns: Optional[List[str]] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            feature_df: DataFrame with all features
            team_to_id: Mapping from team name to ID
            feature_columns: List of feature columns to use
        """
        self.feature_df = feature_df.copy()
        self.team_to_id = team_to_id
        self.feature_columns = feature_columns or self.FEATURE_COLUMNS
        
        # Filter to only existing columns
        self.feature_columns = [
            c for c in self.feature_columns if c in self.feature_df.columns
        ]
        
        # Encode teams
        self.feature_df['HomeTeamID'] = self.feature_df['HomeTeam'].map(team_to_id)
        self.feature_df['AwayTeamID'] = self.feature_df['AwayTeam'].map(team_to_id)
        
        # Encode results
        result_map = {'H': 0, 'D': 1, 'A': 2}
        self.feature_df['ResultID'] = self.feature_df['FTR'].map(result_map)
        
        # Remove rows with missing team IDs
        valid_mask = (
            self.feature_df['HomeTeamID'].notna() &
            self.feature_df['AwayTeamID'].notna() &
            self.feature_df['ResultID'].notna()
        )
        self.feature_df = self.feature_df[valid_mask].reset_index(drop=True)
        
        # Prepare feature matrix
        self.features = self.feature_df[self.feature_columns].fillna(0).values.astype(np.float32)
        self.home_teams = self.feature_df['HomeTeamID'].values.astype(np.int64)
        self.away_teams = self.feature_df['AwayTeamID'].values.astype(np.int64)
        self.targets = self.feature_df['ResultID'].values.astype(np.int64)
        
        logger.info(f"Dataset created with {len(self)} samples, {len(self.feature_columns)} features")
    
    def __len__(self) -> int:
        return len(self.feature_df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Tuple of (home_team_id, away_team_id, features, target)
        """
        return (
            torch.tensor(self.home_teams[idx], dtype=torch.long),
            torch.tensor(self.away_teams[idx], dtype=torch.long),
            torch.tensor(self.features[idx], dtype=torch.float32),
            torch.tensor(self.targets[idx], dtype=torch.long)
        )
    
    def get_feature_dim(self) -> int:
        """Get the dimension of the feature vector."""
        return len(self.feature_columns)
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate class weights for imbalanced classes.
        Draws are typically underrepresented.
        """
        class_counts = np.bincount(self.targets, minlength=3)
        total = len(self.targets)
        weights = total / (3 * class_counts + 1e-6)
        
        # Normalize
        weights = weights / weights.sum() * 3
        
        logger.info(f"Class distribution - H: {class_counts[0]}, D: {class_counts[1]}, A: {class_counts[2]}")
        logger.info(f"Class weights: {weights}")
        
        return torch.tensor(weights, dtype=torch.float32)


class SequenceBuilder:
    """
    Build sequences of team performance for LSTM input.
    
    Creates sequences of recent matches for both teams,
    capturing the temporal evolution of form.
    """
    
    def __init__(self, sequence_length: int = 5):
        """
        Initialize the sequence builder.
        
        Args:
            sequence_length: Number of recent matches to include in sequence
        """
        self.sequence_length = sequence_length
    
    def build_team_sequence(
        self,
        df: pd.DataFrame,
        team: str,
        before_date: pd.Timestamp
    ) -> np.ndarray:
        """
        Build a sequence of recent match results for a team.
        
        Returns:
            Array of shape (sequence_length, features_per_match)
        """
        team_matches = df[
            ((df['HomeTeam'] == team) | (df['AwayTeam'] == team)) &
            (df['Date'] < before_date)
        ].tail(self.sequence_length)
        
        sequence = []
        for _, row in team_matches.iterrows():
            is_home = row['HomeTeam'] == team
            
            if is_home:
                scored = row['FTHG']
                conceded = row['FTAG']
                result = 1 if row['FTR'] == 'H' else (0 if row['FTR'] == 'D' else -1)
            else:
                scored = row['FTAG']
                conceded = row['FTHG']
                result = 1 if row['FTR'] == 'A' else (0 if row['FTR'] == 'D' else -1)
            
            match_features = [
                float(is_home),
                float(scored),
                float(conceded),
                float(result),
            ]
            
            # Add match stats if available
            if 'HS' in row and pd.notna(row['HS']):
                if is_home:
                    match_features.extend([
                        float(row['HS']),
                        float(row['HST']),
                        float(row['HF']),
                    ])
                else:
                    match_features.extend([
                        float(row['AS']),
                        float(row['AST']),
                        float(row['AF']),
                    ])
            else:
                match_features.extend([0.0, 0.0, 0.0])
            
            sequence.append(match_features)
        
        # Pad if needed
        features_per_match = len(sequence[0]) if sequence else 7
        while len(sequence) < self.sequence_length:
            sequence.insert(0, [0.0] * features_per_match)
        
        return np.array(sequence, dtype=np.float32)


class SequenceMatchDataset(Dataset):
    """
    Dataset that includes both static features and temporal sequences.
    """
    
    def __init__(
        self,
        feature_df: pd.DataFrame,
        full_df: pd.DataFrame,
        team_to_id: Dict[str, int],
        sequence_length: int = 5
    ):
        """
        Initialize the sequence dataset.
        
        Args:
            feature_df: DataFrame with precomputed features
            full_df: Full match DataFrame for sequence building
            team_to_id: Mapping from team name to ID
            sequence_length: Length of match sequences
        """
        self.base_dataset = MatchSequenceDataset(feature_df, team_to_id)
        self.full_df = full_df
        self.sequence_builder = SequenceBuilder(sequence_length)
        self.sequence_length = sequence_length
        
        # Cache for sequences (optional optimization)
        self._sequence_cache = {}
    
    def __len__(self) -> int:
        return len(self.base_dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample with sequences.
        
        Returns:
            Dict containing:
            - home_team_id: Home team ID
            - away_team_id: Away team ID
            - features: Static feature vector
            - home_sequence: Recent home team matches
            - away_sequence: Recent away team matches
            - home_volatility: Home team volatility (unpredictability)
            - away_volatility: Away team volatility (unpredictability)
            - target: Match result
        """
        home_id, away_id, features, target = self.base_dataset[idx]
        
        # Get match info
        row = self.base_dataset.feature_df.iloc[idx]
        home_team = row['HomeTeam']
        away_team = row['AwayTeam']
        match_date = row['Date']
        
        # Get volatility values (default to 0.5 if not available)
        home_volatility = row.get('home_volatility', 0.5)
        away_volatility = row.get('away_volatility', 0.5)
        
        # Build sequences
        home_seq = self.sequence_builder.build_team_sequence(
            self.full_df, home_team, match_date
        )
        away_seq = self.sequence_builder.build_team_sequence(
            self.full_df, away_team, match_date
        )
        
        return {
            'home_team_id': home_id,
            'away_team_id': away_id,
            'features': features,
            'home_sequence': torch.tensor(home_seq, dtype=torch.float32),
            'away_sequence': torch.tensor(away_seq, dtype=torch.float32),
            'home_volatility': torch.tensor(home_volatility, dtype=torch.float32),
            'away_volatility': torch.tensor(away_volatility, dtype=torch.float32),
            'target': target
        }
    
    def get_feature_dim(self) -> int:
        return self.base_dataset.get_feature_dim()
    
    def get_sequence_dim(self) -> int:
        """Get the dimension of sequence features per match."""
        return 7  # is_home, scored, conceded, result, shots, sot, fouls
    
    def get_class_weights(self) -> torch.Tensor:
        return self.base_dataset.get_class_weights()


def create_data_loaders(
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    test_features: pd.DataFrame,
    team_to_id: Dict[str, int],
    batch_size: int = 64,
    num_workers: int = 0,
    train_full_df: Optional[pd.DataFrame] = None,
    val_full_df: Optional[pd.DataFrame] = None,
    test_full_df: Optional[pd.DataFrame] = None,
    sequence_length: int = 5,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for train/val/test sets.
    
    Args:
        train_features: Training feature DataFrame
        val_features: Validation feature DataFrame
        test_features: Test feature DataFrame
        team_to_id: Team name to ID mapping
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        train_full_df: Full training DataFrame for sequence building (optional)
        val_full_df: Full validation DataFrame for sequence building (optional)
        test_full_df: Full test DataFrame for sequence building (optional)
        sequence_length: Length of sequences for SequenceMatchDataset
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Use SequenceMatchDataset if full_df provided, else MatchSequenceDataset
    if train_full_df is not None:
        train_dataset = SequenceMatchDataset(train_features, train_full_df, team_to_id, sequence_length)
        val_dataset = SequenceMatchDataset(val_features, val_full_df if val_full_df is not None else train_full_df, team_to_id, sequence_length)
        test_dataset = SequenceMatchDataset(test_features, test_full_df if test_full_df is not None else train_full_df, team_to_id, sequence_length)
    else:
        train_dataset = MatchSequenceDataset(train_features, team_to_id)
        val_dataset = MatchSequenceDataset(val_features, team_to_id)
        test_dataset = MatchSequenceDataset(test_features, team_to_id)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader







