"""
ELO Rating System for Premier League Teams.

Computes dynamic ELO ratings that update after each match,
providing a strong predictive signal for match outcomes.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EloRatingSystem:
    """
    Implements ELO rating system for football teams.
    
    Features:
    - Dynamic ratings that update after each match
    - Home advantage adjustment
    - Goal difference bonus
    - Season regression towards mean
    """
    
    def __init__(
        self,
        k_factor: float = 20.0,
        home_advantage: float = 65.0,
        initial_rating: float = 1500.0,
        goal_diff_factor: float = 0.5,
        season_regression: float = 0.1,
    ):
        """
        Initialize the ELO system.
        
        Args:
            k_factor: How much ratings change after each match (higher = more volatile)
            home_advantage: ELO points added for home team
            initial_rating: Starting ELO for new teams
            goal_diff_factor: Bonus multiplier based on goal difference
            season_regression: Fraction to regress towards mean at season start
        """
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.initial_rating = initial_rating
        self.goal_diff_factor = goal_diff_factor
        self.season_regression = season_regression
        
        # Team ratings storage
        self.ratings: Dict[str, float] = defaultdict(lambda: self.initial_rating)
        self.rating_history: Dict[str, list] = defaultdict(list)
        
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """
        Calculate expected score (probability of winning) for team A.
        
        Uses the standard ELO formula:
        E_A = 1 / (1 + 10^((R_B - R_A) / 400))
        """
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))
    
    def goal_diff_multiplier(self, goal_diff: int) -> float:
        """
        Calculate multiplier based on goal difference.
        
        Bigger wins lead to larger rating changes.
        """
        abs_diff = abs(goal_diff)
        if abs_diff <= 1:
            return 1.0
        elif abs_diff == 2:
            return 1.5
        else:
            return 1.75 + (abs_diff - 3) * 0.2
    
    def update_ratings(
        self,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
    ) -> Tuple[float, float]:
        """
        Update ratings after a match.
        
        Returns:
            Tuple of (new_home_rating, new_away_rating)
        """
        # Get current ratings
        home_rating = self.ratings[home_team] + self.home_advantage
        away_rating = self.ratings[away_team]
        
        # Calculate expected scores
        home_expected = self.expected_score(home_rating, away_rating)
        away_expected = 1.0 - home_expected
        
        # Determine actual scores
        if home_goals > away_goals:
            home_actual = 1.0
            away_actual = 0.0
        elif home_goals < away_goals:
            home_actual = 0.0
            away_actual = 1.0
        else:
            home_actual = 0.5
            away_actual = 0.5
        
        # Goal difference multiplier
        goal_diff = home_goals - away_goals
        multiplier = self.goal_diff_multiplier(goal_diff)
        
        # Update ratings
        k = self.k_factor * multiplier
        home_change = k * (home_actual - home_expected)
        away_change = k * (away_actual - away_expected)
        
        self.ratings[home_team] += home_change
        self.ratings[away_team] += away_change
        
        # Store history
        self.rating_history[home_team].append(self.ratings[home_team])
        self.rating_history[away_team].append(self.ratings[away_team])
        
        return self.ratings[home_team], self.ratings[away_team]
    
    def regress_to_mean(self):
        """
        Regress all ratings towards the mean at the start of a new season.
        
        This prevents ratings from becoming too extreme and accounts for
        squad changes during the transfer window.
        """
        mean_rating = np.mean(list(self.ratings.values()))
        
        for team in self.ratings:
            self.ratings[team] = (
                (1 - self.season_regression) * self.ratings[team] +
                self.season_regression * mean_rating
            )
    
    def get_rating(self, team: str) -> float:
        """Get current rating for a team."""
        return self.ratings[team]
    
    def get_match_elo_diff(self, home_team: str, away_team: str) -> float:
        """Get ELO difference including home advantage."""
        home_elo = self.ratings[home_team] + self.home_advantage
        away_elo = self.ratings[away_team]
        return home_elo - away_elo


def compute_elo_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute ELO ratings for all matches in a DataFrame.
    
    Args:
        df: DataFrame with match data, sorted by date
        
    Returns:
        DataFrame with added ELO columns for each match
    """
    # Initialize ELO system
    elo = EloRatingSystem()
    
    # Track ELO before each match
    home_elo_before = []
    away_elo_before = []
    elo_diff = []
    home_expected = []
    
    current_season = None
    
    for idx, row in df.iterrows():
        home_team = row['HomeTeam']
        away_team = row['AwayTeam']
        
        # Regress to mean at start of new season
        if current_season is not None and row.get('Season') != current_season:
            elo.regress_to_mean()
        current_season = row.get('Season')
        
        # Record ELO before this match
        home_rating = elo.get_rating(home_team)
        away_rating = elo.get_rating(away_team)
        
        home_elo_before.append(home_rating)
        away_elo_before.append(away_rating)
        elo_diff.append(home_rating + elo.home_advantage - away_rating)
        
        # Expected probability of home win (including home advantage)
        exp = elo.expected_score(
            home_rating + elo.home_advantage,
            away_rating
        )
        home_expected.append(exp)
        
        # Update ratings with match result
        try:
            home_goals = int(row['FTHG'])
            away_goals = int(row['FTAG'])
            elo.update_ratings(home_team, away_team, home_goals, away_goals)
        except (ValueError, KeyError):
            # Skip if goals not available
            pass
    
    # Add to DataFrame
    result_df = df.copy()
    result_df['home_elo'] = home_elo_before
    result_df['away_elo'] = away_elo_before
    result_df['elo_diff'] = elo_diff
    result_df['elo_home_expected'] = home_expected
    
    logger.info(f"Computed ELO ratings for {len(df)} matches")
    logger.info(f"ELO range: {min(home_elo_before + away_elo_before):.0f} - {max(home_elo_before + away_elo_before):.0f}")
    
    return result_df


def add_betting_odds_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert betting odds to implied probabilities.
    
    Args:
        df: DataFrame with betting odds columns
        
    Returns:
        DataFrame with added probability features
    """
    result_df = df.copy()
    
    # Check for Bet365 odds (most common)
    if all(col in df.columns for col in ['B365H', 'B365D', 'B365A']):
        # Convert odds to implied probabilities
        result_df['odds_home_prob'] = 1.0 / df['B365H'].replace(0, np.nan)
        result_df['odds_draw_prob'] = 1.0 / df['B365D'].replace(0, np.nan)
        result_df['odds_away_prob'] = 1.0 / df['B365A'].replace(0, np.nan)
        
        # Normalize to sum to 1 (removes bookmaker margin)
        total = result_df['odds_home_prob'] + result_df['odds_draw_prob'] + result_df['odds_away_prob']
        result_df['odds_home_prob'] = result_df['odds_home_prob'] / total
        result_df['odds_draw_prob'] = result_df['odds_draw_prob'] / total
        result_df['odds_away_prob'] = result_df['odds_away_prob'] / total
        
        # Additional derived features
        result_df['odds_favorite_margin'] = (
            result_df[['odds_home_prob', 'odds_away_prob']].max(axis=1) -
            result_df[['odds_home_prob', 'odds_away_prob']].min(axis=1)
        )
        
        # Fill NaN with 0.33 (equal probability)
        for col in ['odds_home_prob', 'odds_draw_prob', 'odds_away_prob', 'odds_favorite_margin']:
            result_df[col] = result_df[col].fillna(0.33 if 'margin' not in col else 0.0)
        
        logger.info("Added betting odds probability features")
    else:
        # No betting odds available - use defaults
        result_df['odds_home_prob'] = 0.45  # Typical home win probability
        result_df['odds_draw_prob'] = 0.27  # Typical draw probability
        result_df['odds_away_prob'] = 0.28  # Typical away win probability
        result_df['odds_favorite_margin'] = 0.0
        
        logger.warning("Betting odds not available - using default values")
    
    return result_df

