"""
Data Preprocessor for Premier League Match Data
Handles normalization, encoding, and prepares data for model training.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess match data for neural network training."""
    def __init__(self):
        """Initialize the preprocessor."""
        self.team_encoder = LabelEncoder()
        self.result_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.team_to_id: Dict[str, int] = {}
        self.id_to_team: Dict[int, str] = {}
        self.is_fitted = False
        
    def fit(self, df: pd.DataFrame) -> 'DataPreprocessor':
        """
        Fit the preprocessor on the training data.
        
        Args:
            df: DataFrame with match data
            
        Returns:
            self
        """
        # Combine all team names
        all_teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
        self.team_encoder.fit(all_teams)
        
        # Create team mappings
        for idx, team in enumerate(self.team_encoder.classes_):
            self.team_to_id[team] = idx
            self.id_to_team[idx] = team
        
        # Fit result encoder (H, D, A)
        self.result_encoder.fit(['H', 'D', 'A'])
        
        # Fit scaler on numeric columns
        numeric_cols = self._get_numeric_columns(df)
        if numeric_cols:
            self.scaler.fit(df[numeric_cols].fillna(0))
        
        self.is_fitted = True
        logger.info(f"Preprocessor fitted on {len(all_teams)} teams")
        
        return self
    
    def _get_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of numeric columns for scaling."""
        numeric_cols = []
        potential_cols = [
            'FTHG', 'FTAG', 'HTHG', 'HTAG',
            'HS', 'AS', 'HST', 'AST',
            'HF', 'AF', 'HC', 'AC',
            'HY', 'AY', 'HR', 'AR',
            'B365H', 'B365D', 'B365A',
        ]
        for col in potential_cols:
            if col in df.columns:
                numeric_cols.append(col)
        return numeric_cols
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data for model input.
        
        Args:
            df: DataFrame with match data
            
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        df = df.copy()
        
        # Encode team IDs
        df['HomeTeamID'] = df['HomeTeam'].apply(
            lambda x: self.team_to_id.get(x, -1)
        )
        df['AwayTeamID'] = df['AwayTeam'].apply(
            lambda x: self.team_to_id.get(x, -1)
        )
        
        # Handle unknown teams
        unknown_mask = (df['HomeTeamID'] == -1) | (df['AwayTeamID'] == -1)
        if unknown_mask.any():
            logger.warning(f"Found {unknown_mask.sum()} matches with unknown teams")
            df = df[~unknown_mask].copy()
        
        # Encode results
        df['ResultID'] = df['FTR'].apply(
            lambda x: self.result_encoder.transform([x])[0] if x in ['H', 'D', 'A'] else -1
        )
        
        # Scale numeric columns
        numeric_cols = self._get_numeric_columns(df)
        if numeric_cols:
            df[numeric_cols] = self.scaler.transform(df[numeric_cols].fillna(0))
        
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)
    
    def encode_team(self, team_name: str) -> int:
        """Encode a single team name to ID."""
        return self.team_to_id.get(team_name, -1)
    
    def decode_team(self, team_id: int) -> str:
        """Decode a team ID to name."""
        return self.id_to_team.get(team_id, 'Unknown')
    
    def encode_result(self, result: str) -> int:
        """Encode result (H/D/A) to ID."""
        mapping = {'H': 0, 'D': 1, 'A': 2}
        return mapping.get(result, -1)
    
    def decode_result(self, result_id: int) -> str:
        """Decode result ID to string."""
        mapping = {0: 'H', 1: 'D', 2: 'A'}
        return mapping.get(result_id, 'Unknown')
    
    def get_num_teams(self) -> int:
        """Get the number of unique teams."""
        return len(self.team_to_id)
    
    def get_all_teams(self) -> List[str]:
        """Get list of all team names."""
        return list(self.team_to_id.keys())
    
    def save(self, filepath: str) -> None:
        """Save the preprocessor to disk."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'team_encoder': self.team_encoder,
                'result_encoder': self.result_encoder,
                'scaler': self.scaler,
                'team_to_id': self.team_to_id,
                'id_to_team': self.id_to_team,
                'is_fitted': self.is_fitted
            }, f)
        logger.info(f"Preprocessor saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'DataPreprocessor':
        """Load a preprocessor from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        preprocessor = cls()
        preprocessor.team_encoder = data['team_encoder']
        preprocessor.result_encoder = data['result_encoder']
        preprocessor.scaler = data['scaler']
        preprocessor.team_to_id = data['team_to_id']
        preprocessor.id_to_team = data['id_to_team']
        preprocessor.is_fitted = data['is_fitted']
        
        logger.info(f"Preprocessor loaded from {filepath}")
        return preprocessor


def create_train_val_test_split(
    df: pd.DataFrame,
    val_seasons: int = 2,
    test_seasons: int = 1
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data by seasons to avoid data leakage.
    
    Args:
        df: DataFrame with 'Season' column
        val_seasons: Number of recent seasons for validation
        test_seasons: Number of most recent seasons for testing
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    seasons = sorted(df['Season'].unique())
    
    test_seasons_list = seasons[-test_seasons:]
    val_seasons_list = seasons[-(test_seasons + val_seasons):-test_seasons]
    train_seasons_list = seasons[:-(test_seasons + val_seasons)]
    
    train_df = df[df['Season'].isin(train_seasons_list)].copy()
    val_df = df[df['Season'].isin(val_seasons_list)].copy()
    test_df = df[df['Season'].isin(test_seasons_list)].copy()
    
    logger.info(f"Train seasons: {train_seasons_list[:3]}...{train_seasons_list[-3:]}")
    logger.info(f"Val seasons: {val_seasons_list}")
    logger.info(f"Test seasons: {test_seasons_list}")
    logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    return train_df, val_df, test_df


if __name__ == '__main__':
    from loader import DataLoader
    
    # Test the preprocessor
    loader = DataLoader('data')
    df = loader.load_all()
    
    # Create splits
    train_df, val_df, test_df = create_train_val_test_split(df)
    
    # Fit and transform
    preprocessor = DataPreprocessor()
    train_processed = preprocessor.fit_transform(train_df)
    val_processed = preprocessor.transform(val_df)
    test_processed = preprocessor.transform(test_df)
    
    print(f"\nNum teams: {preprocessor.get_num_teams()}")
    print(f"\nSample processed data:")
    print(train_processed[['HomeTeam', 'HomeTeamID', 'AwayTeam', 'AwayTeamID', 'FTR', 'ResultID']].tail())
    
    # Save preprocessor
    preprocessor.save('models/preprocessor.pkl')






