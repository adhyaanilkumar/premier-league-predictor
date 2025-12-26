"""
Data Loader for Premier League Match Data
Combines 33 seasons of CSV files (1993-2025) into a unified dataset.
"""

import os
import pandas as pd
from pathlib import Path
from typing import Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and combine Premier League match data from multiple season CSV files."""
    
    # Core columns that exist across all seasons
    CORE_COLUMNS = [
        'Div', 'Date', 'HomeTeam', 'AwayTeam', 
        'FTHG', 'FTAG', 'FTR'  # Full Time Home/Away Goals, Result
    ]
    
    # Extended columns available in newer seasons
    EXTENDED_COLUMNS = [
        'HTHG', 'HTAG', 'HTR',  # Half Time
        'Referee',
        'HS', 'AS',      # Shots
        'HST', 'AST',    # Shots on Target
        'HF', 'AF',      # Fouls
        'HC', 'AC',      # Corners
        'HY', 'AY',      # Yellow Cards
        'HR', 'AR',      # Red Cards
    ]
    
    # Betting odds columns (useful as implicit features)
    ODDS_COLUMNS = [
        'B365H', 'B365D', 'B365A',  # Bet365 odds
        'BWH', 'BWD', 'BWA',        # Betway odds
    ]
    
    def __init__(self, data_dir: str = 'data'):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Directory containing the CSV files
        """
        self.data_dir = Path(data_dir)
        self.all_data: Optional[pd.DataFrame] = None
        
    def get_csv_files(self) -> List[Path]:
        """Get all CSV files in the data directory."""
        csv_files = list(self.data_dir.glob('*.csv'))
        logger.info(f"Found {len(csv_files)} CSV files in {self.data_dir}")
        return csv_files
    
    def _parse_date(self, date_str: str) -> pd.Timestamp:
        """Parse date string handling multiple formats."""
        # Try different date formats
        formats = ['%d/%m/%Y', '%d/%m/%y', '%Y-%m-%d']
        for fmt in formats:
            try:
                return pd.to_datetime(date_str, format=fmt)
            except (ValueError, TypeError):
                continue
        # Fallback to pandas auto-detection
        return pd.to_datetime(date_str, dayfirst=True)
    
    def _extract_season_from_file(self, filepath: Path) -> str:
        """
        Extract season identifier from filename.
        E0.csv -> 1993-94
        E0 (1).csv -> 1994-95
        etc.
        """
        filename = filepath.stem
        if filename == 'E0':
            return '1993-94'
        
        # Extract number from "E0 (X)" format
        try:
            num = int(filename.split('(')[1].split(')')[0].strip())
            start_year = 1993 + num
            end_year = start_year + 1
            return f"{start_year}-{str(end_year)[-2:]}"
        except (IndexError, ValueError):
            return 'unknown'
    
    def load_single_file(self, filepath: Path) -> pd.DataFrame:
        """
        Load a single CSV file and standardize columns.
        
        Args:
            filepath: Path to the CSV file
            
        Returns:
            Standardized DataFrame
        """
        try:
            df = pd.read_csv(filepath, encoding='utf-8', on_bad_lines='skip')
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, encoding='latin-1', on_bad_lines='skip')
        
        # Remove empty rows
        df = df.dropna(subset=['HomeTeam', 'AwayTeam'], how='any')
        
        # Add season column
        season = self._extract_season_from_file(filepath)
        df['Season'] = season
        
        # Standardize date column
        if 'Date' in df.columns:
            df['Date'] = df['Date'].apply(self._parse_date)
        
        # Clean team names
        df['HomeTeam'] = df['HomeTeam'].str.strip()
        df['AwayTeam'] = df['AwayTeam'].str.strip()
        
        # Select available columns
        available_cols = ['Season']
        for col in self.CORE_COLUMNS + self.EXTENDED_COLUMNS + self.ODDS_COLUMNS:
            if col in df.columns:
                available_cols.append(col)
        
        df = df[available_cols].copy()
        
        logger.info(f"Loaded {filepath.name}: {len(df)} matches, Season: {season}")
        return df
    
    def load_all(self, min_season: Optional[str] = None) -> pd.DataFrame:
        """
        Load and combine all CSV files into a single DataFrame.
        
        Args:
            min_season: Optional minimum season to load (e.g., '2000-01')
            
        Returns:
            Combined DataFrame with all matches
        """
        csv_files = self.get_csv_files()
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")
        
        dfs = []
        for filepath in csv_files:
            try:
                df = self.load_single_file(filepath)
                dfs.append(df)
            except Exception as e:
                logger.warning(f"Failed to load {filepath.name}: {e}")
                continue
        
        # Combine all DataFrames
        self.all_data = pd.concat(dfs, ignore_index=True)
        
        # Sort by date
        self.all_data = self.all_data.sort_values('Date').reset_index(drop=True)
        
        # Filter by minimum season if specified
        if min_season:
            self.all_data = self.all_data[
                self.all_data['Season'] >= min_season
            ].reset_index(drop=True)
        
        logger.info(f"Total matches loaded: {len(self.all_data)}")
        logger.info(f"Date range: {self.all_data['Date'].min()} to {self.all_data['Date'].max()}")
        logger.info(f"Seasons: {self.all_data['Season'].nunique()}")
        
        return self.all_data
    
    def get_teams(self) -> List[str]:
        """Get list of all unique teams in the dataset."""
        if self.all_data is None:
            self.load_all()
        
        home_teams = set(self.all_data['HomeTeam'].unique())
        away_teams = set(self.all_data['AwayTeam'].unique())
        return sorted(home_teams | away_teams)
    
    def get_team_matches(self, team: str) -> pd.DataFrame:
        """Get all matches for a specific team."""
        if self.all_data is None:
            self.load_all()
        
        mask = (self.all_data['HomeTeam'] == team) | (self.all_data['AwayTeam'] == team)
        return self.all_data[mask].copy()
    
    def get_head_to_head(self, team1: str, team2: str) -> pd.DataFrame:
        """Get historical matches between two teams."""
        if self.all_data is None:
            self.load_all()
        
        mask = (
            ((self.all_data['HomeTeam'] == team1) & (self.all_data['AwayTeam'] == team2)) |
            ((self.all_data['HomeTeam'] == team2) & (self.all_data['AwayTeam'] == team1))
        )
        return self.all_data[mask].copy()


if __name__ == '__main__':
    # Test the loader
    loader = DataLoader('data')
    df = loader.load_all()
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nSample data:")
    print(df.tail(10))
    
    print(f"\nTotal unique teams: {len(loader.get_teams())}")
    print(f"Teams: {loader.get_teams()[:10]}...")

