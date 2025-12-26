"""
Feature Builder for Premier League Match Prediction
Creates context-aware features: team form, head-to-head, momentum, and match stats.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureBuilder:
    """
    Build context-aware features for match prediction.
    
    Features include:
    - Team form (last N matches results, goals)
    - Head-to-head historical record
    - Home/Away performance splits
    - League position and points
    - Momentum (streaks, unbeaten runs)
    - Match stats trends (shots, corners, cards)
    """
    
    def __init__(self, form_window: int = 5, h2h_window: int = 10):
        """
        Initialize the feature builder.
        
        Args:
            form_window: Number of recent matches for form calculation
            h2h_window: Number of historical h2h matches to consider
        """
        self.form_window = form_window
        self.h2h_window = h2h_window
        
    def _get_team_result(self, row: pd.Series, team: str) -> str:
        """Get result from team's perspective."""
        if row['HomeTeam'] == team:
            return row['FTR']
        else:
            # Flip result for away team
            if row['FTR'] == 'H':
                return 'A'
            elif row['FTR'] == 'A':
                return 'H'
            return 'D'
    
    def _get_team_goals(self, row: pd.Series, team: str) -> Tuple[int, int]:
        """Get goals scored and conceded by team."""
        if row['HomeTeam'] == team:
            return int(row['FTHG']), int(row['FTAG'])
        else:
            return int(row['FTAG']), int(row['FTHG'])
    
    def _result_to_points(self, result: str) -> int:
        """Convert result to points."""
        return {'H': 3, 'D': 1, 'A': 0}.get(result, 0)
    
    def _calculate_form_features(
        self, 
        df: pd.DataFrame, 
        team: str, 
        before_date: pd.Timestamp,
        is_home: bool
    ) -> Dict[str, float]:
        """
        Calculate team form features based on recent matches.
        
        Returns dict with:
        - form_points: Points from last N games
        - form_wins/draws/losses: Count of each
        - form_goals_scored/conceded: Goals in last N
        - form_goal_diff: Goal difference
        - form_clean_sheets: Clean sheets in last N
        """
        # Get team's recent matches before this date
        team_matches = df[
            ((df['HomeTeam'] == team) | (df['AwayTeam'] == team)) &
            (df['Date'] < before_date)
        ].tail(self.form_window)
        
        if len(team_matches) == 0:
            return self._empty_form_features()
        
        features = {
            'form_points': 0.0,
            'form_wins': 0.0,
            'form_draws': 0.0,
            'form_losses': 0.0,
            'form_goals_scored': 0.0,
            'form_goals_conceded': 0.0,
            'form_clean_sheets': 0.0,
        }
        
        for _, row in team_matches.iterrows():
            result = self._get_team_result(row, team)
            scored, conceded = self._get_team_goals(row, team)
            
            features['form_points'] += self._result_to_points(result)
            features['form_wins'] += 1 if result == 'H' else 0
            features['form_draws'] += 1 if result == 'D' else 0
            features['form_losses'] += 1 if result == 'A' else 0
            features['form_goals_scored'] += scored
            features['form_goals_conceded'] += conceded
            features['form_clean_sheets'] += 1 if conceded == 0 else 0
        
        # Normalize by number of matches
        n = len(team_matches)
        features['form_points'] /= n
        features['form_wins'] /= n
        features['form_draws'] /= n
        features['form_losses'] /= n
        features['form_goals_scored'] /= n
        features['form_goals_conceded'] /= n
        features['form_clean_sheets'] /= n
        features['form_goal_diff'] = features['form_goals_scored'] - features['form_goals_conceded']
        
        return features
    
    def _empty_form_features(self) -> Dict[str, float]:
        """Return empty form features for teams with no history."""
        return {
            'form_points': 0.5,
            'form_wins': 0.33,
            'form_draws': 0.33,
            'form_losses': 0.33,
            'form_goals_scored': 1.0,
            'form_goals_conceded': 1.0,
            'form_goal_diff': 0.0,
            'form_clean_sheets': 0.33,
        }
    
    def _calculate_h2h_features(
        self,
        df: pd.DataFrame,
        home_team: str,
        away_team: str,
        before_date: pd.Timestamp
    ) -> Dict[str, float]:
        """
        Calculate head-to-head features between two teams.
        
        Returns features from home team's perspective.
        """
        h2h_matches = df[
            (
                ((df['HomeTeam'] == home_team) & (df['AwayTeam'] == away_team)) |
                ((df['HomeTeam'] == away_team) & (df['AwayTeam'] == home_team))
            ) &
            (df['Date'] < before_date)
        ].tail(self.h2h_window)
        
        if len(h2h_matches) == 0:
            return {
                'h2h_home_wins': 0.33,
                'h2h_draws': 0.33,
                'h2h_away_wins': 0.33,
                'h2h_home_goals': 1.0,
                'h2h_away_goals': 1.0,
            }
        
        home_wins = 0
        draws = 0
        away_wins = 0
        home_goals = 0
        away_goals = 0
        
        for _, row in h2h_matches.iterrows():
            result = self._get_team_result(row, home_team)
            scored, conceded = self._get_team_goals(row, home_team)
            
            if result == 'H':
                home_wins += 1
            elif result == 'D':
                draws += 1
            else:
                away_wins += 1
            
            home_goals += scored
            away_goals += conceded
        
        n = len(h2h_matches)
        return {
            'h2h_home_wins': home_wins / n,
            'h2h_draws': draws / n,
            'h2h_away_wins': away_wins / n,
            'h2h_home_goals': home_goals / n,
            'h2h_away_goals': away_goals / n,
        }
    
    def _calculate_venue_features(
        self,
        df: pd.DataFrame,
        team: str,
        before_date: pd.Timestamp,
        is_home: bool
    ) -> Dict[str, float]:
        """Calculate home/away specific performance."""
        if is_home:
            venue_matches = df[
                (df['HomeTeam'] == team) & (df['Date'] < before_date)
            ].tail(self.form_window * 2)
        else:
            venue_matches = df[
                (df['AwayTeam'] == team) & (df['Date'] < before_date)
            ].tail(self.form_window * 2)
        
        if len(venue_matches) == 0:
            return {
                'venue_win_rate': 0.33,
                'venue_goals_per_game': 1.0,
                'venue_conceded_per_game': 1.0,
            }
        
        wins = 0
        goals_scored = 0
        goals_conceded = 0
        
        for _, row in venue_matches.iterrows():
            result = self._get_team_result(row, team)
            scored, conceded = self._get_team_goals(row, team)
            
            wins += 1 if result == 'H' else 0
            goals_scored += scored
            goals_conceded += conceded
        
        n = len(venue_matches)
        return {
            'venue_win_rate': wins / n,
            'venue_goals_per_game': goals_scored / n,
            'venue_conceded_per_game': goals_conceded / n,
        }
    
    def _calculate_volatility(
        self,
        df: pd.DataFrame,
        team: str,
        before_date: pd.Timestamp,
        window: int = 10
    ) -> float:
        """
        Calculate team volatility based on variance in recent match results.
        
        Higher volatility indicates more unpredictable teams - those where
        unmeasurable factors like player mindset, fitness, and motivation
        have greater impact on outcomes.
        
        Args:
            df: DataFrame with match data
            team: Team name
            before_date: Only consider matches before this date
            window: Number of recent matches to consider
            
        Returns:
            Volatility score (0-1 range, higher = more unpredictable)
        """
        # Get team's recent matches
        team_matches = df[
            ((df['HomeTeam'] == team) | (df['AwayTeam'] == team)) &
            (df['Date'] < before_date)
        ].tail(window)
        
        if len(team_matches) < 3:
            # Not enough history - assume moderate volatility
            return 0.5
        
        # Calculate points for each match
        points = []
        for _, row in team_matches.iterrows():
            result = self._get_team_result(row, team)
            points.append(self._result_to_points(result))
        
        # Calculate variance in points
        points_array = np.array(points)
        variance = np.var(points_array)
        
        # Maximum possible variance for points (0, 1, 3) is about 2.0
        # Normalize to 0-1 range
        # Variance of [0,3,0,3...] alternating = 2.25
        # Variance of [3,3,3,3...] all wins = 0
        # Variance of [1,1,1,1...] all draws = 0
        max_variance = 2.25
        volatility = min(variance / max_variance, 1.0)
        
        return float(volatility)

    def _calculate_momentum_features(
        self,
        df: pd.DataFrame,
        team: str,
        before_date: pd.Timestamp
    ) -> Dict[str, float]:
        """
        Calculate momentum/streak features.
        
        - Current win/unbeaten streak
        - Recent trend (improving/declining)
        """
        recent_matches = df[
            ((df['HomeTeam'] == team) | (df['AwayTeam'] == team)) &
            (df['Date'] < before_date)
        ].tail(10)
        
        if len(recent_matches) == 0:
            return {
                'win_streak': 0.0,
                'unbeaten_streak': 0.0,
                'loss_streak': 0.0,
            }
        
        # Calculate current streaks (from most recent)
        win_streak = 0
        unbeaten_streak = 0
        loss_streak = 0
        
        for _, row in recent_matches.iloc[::-1].iterrows():
            result = self._get_team_result(row, team)
            
            if result == 'H':  # Win
                if loss_streak == 0:
                    win_streak += 1
                    unbeaten_streak += 1
                else:
                    break
            elif result == 'D':  # Draw
                if loss_streak == 0:
                    unbeaten_streak += 1
                    win_streak = 0  # Reset win streak on draw
                else:
                    break
            else:  # Loss
                if win_streak == 0 and unbeaten_streak == 0:
                    loss_streak += 1
                else:
                    break
        
        # Normalize streaks
        return {
            'win_streak': min(win_streak / 5, 1.0),
            'unbeaten_streak': min(unbeaten_streak / 10, 1.0),
            'loss_streak': min(loss_streak / 5, 1.0),
        }
    
    def _calculate_league_position(
        self,
        df: pd.DataFrame,
        team: str,
        season: str,
        before_date: pd.Timestamp
    ) -> Dict[str, float]:
        """
        Estimate league position based on current season standings.
        """
        season_matches = df[
            (df['Season'] == season) & (df['Date'] < before_date)
        ]
        
        if len(season_matches) == 0:
            return {'league_position': 0.5, 'points_total': 0.0, 'matches_played': 0.0}
        
        # Calculate standings
        standings = defaultdict(lambda: {'points': 0, 'gd': 0, 'played': 0})
        
        for _, row in season_matches.iterrows():
            home = row['HomeTeam']
            away = row['AwayTeam']
            result = row['FTR']
            home_goals = int(row['FTHG'])
            away_goals = int(row['FTAG'])
            
            standings[home]['played'] += 1
            standings[away]['played'] += 1
            standings[home]['gd'] += home_goals - away_goals
            standings[away]['gd'] += away_goals - home_goals
            
            if result == 'H':
                standings[home]['points'] += 3
            elif result == 'D':
                standings[home]['points'] += 1
                standings[away]['points'] += 1
            else:
                standings[away]['points'] += 3
        
        # Sort by points, then goal difference
        sorted_teams = sorted(
            standings.keys(),
            key=lambda t: (standings[t]['points'], standings[t]['gd']),
            reverse=True
        )
        
        if team not in standings:
            return {'league_position': 0.5, 'points_total': 0.0, 'matches_played': 0.0}
        
        position = sorted_teams.index(team) + 1
        num_teams = len(sorted_teams)
        
        return {
            'league_position': 1 - (position - 1) / max(num_teams - 1, 1),  # 1 = top, 0 = bottom
            'points_total': standings[team]['points'] / max(standings[team]['played'] * 3, 1),
            'matches_played': standings[team]['played'] / 38,  # Normalized
        }
    
    def build_match_features(
        self,
        df: pd.DataFrame,
        home_team: str,
        away_team: str,
        match_date: pd.Timestamp,
        season: str
    ) -> Dict[str, float]:
        """
        Build all features for a single match.
        
        Args:
            df: Full DataFrame with all historical matches
            home_team: Name of home team
            away_team: Name of away team
            match_date: Date of the match
            season: Season identifier
            
        Returns:
            Dictionary of all features
        """
        features = {}
        
        # Home team features
        home_form = self._calculate_form_features(df, home_team, match_date, is_home=True)
        for k, v in home_form.items():
            features[f'home_{k}'] = v
        
        home_venue = self._calculate_venue_features(df, home_team, match_date, is_home=True)
        for k, v in home_venue.items():
            features[f'home_{k}'] = v
        
        home_momentum = self._calculate_momentum_features(df, home_team, match_date)
        for k, v in home_momentum.items():
            features[f'home_{k}'] = v
        
        home_league = self._calculate_league_position(df, home_team, season, match_date)
        for k, v in home_league.items():
            features[f'home_{k}'] = v
        
        # Away team features
        away_form = self._calculate_form_features(df, away_team, match_date, is_home=False)
        for k, v in away_form.items():
            features[f'away_{k}'] = v
        
        away_venue = self._calculate_venue_features(df, away_team, match_date, is_home=False)
        for k, v in away_venue.items():
            features[f'away_{k}'] = v
        
        away_momentum = self._calculate_momentum_features(df, away_team, match_date)
        for k, v in away_momentum.items():
            features[f'away_{k}'] = v
        
        away_league = self._calculate_league_position(df, away_team, season, match_date)
        for k, v in away_league.items():
            features[f'away_{k}'] = v
        
        # Head-to-head features
        h2h = self._calculate_h2h_features(df, home_team, away_team, match_date)
        features.update(h2h)
        
        # Volatility features (unpredictability based on result variance)
        features['home_volatility'] = self._calculate_volatility(df, home_team, match_date)
        features['away_volatility'] = self._calculate_volatility(df, away_team, match_date)
        
        # Derived features
        features['form_diff'] = features['home_form_points'] - features['away_form_points']
        features['position_diff'] = features['home_league_position'] - features['away_league_position']
        features['goals_diff'] = (
            features['home_form_goals_scored'] - features['away_form_goals_scored']
        )
        # Combined match volatility (high when either team is unpredictable)
        features['match_volatility'] = (features['home_volatility'] + features['away_volatility']) / 2
        
        # Attack vs Defense features
        features['home_attack_vs_away_defense'] = (
            features['home_form_goals_scored'] - features['away_form_goals_conceded']
        )
        features['away_attack_vs_home_defense'] = (
            features['away_form_goals_scored'] - features['home_form_goals_conceded']
        )
        
        return features
    
    def build_dataset(self, df: pd.DataFrame, show_progress: bool = True) -> pd.DataFrame:
        """
        Build features for all matches in the dataset.
        
        Args:
            df: DataFrame with match data
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with all features
        """
        from tqdm import tqdm
        
        all_features = []
        iterator = tqdm(df.iterrows(), total=len(df)) if show_progress else df.iterrows()
        
        for idx, row in iterator:
            try:
                features = self.build_match_features(
                    df=df,
                    home_team=row['HomeTeam'],
                    away_team=row['AwayTeam'],
                    match_date=row['Date'],
                    season=row['Season']
                )
                
                # Add identifiers
                features['match_idx'] = idx
                features['HomeTeam'] = row['HomeTeam']
                features['AwayTeam'] = row['AwayTeam']
                features['Date'] = row['Date']
                features['Season'] = row['Season']
                features['FTR'] = row['FTR']
                features['FTHG'] = row['FTHG']
                features['FTAG'] = row['FTAG']
                
                all_features.append(features)
                
            except Exception as e:
                logger.warning(f"Failed to build features for match {idx}: {e}")
                continue
        
        feature_df = pd.DataFrame(all_features)
        logger.info(f"Built features for {len(feature_df)} matches")
        logger.info(f"Feature columns: {len([c for c in feature_df.columns if c not in ['match_idx', 'HomeTeam', 'AwayTeam', 'Date', 'Season', 'FTR', 'FTHG', 'FTAG']])}")
        
        return feature_df


if __name__ == '__main__':
    import sys
    sys.path.append('src')
    from data.loader import DataLoader
    
    # Test feature building
    loader = DataLoader('data')
    df = loader.load_all()
    
    builder = FeatureBuilder()
    
    # Test on a single match
    sample_match = df.iloc[-1]
    features = builder.build_match_features(
        df=df,
        home_team=sample_match['HomeTeam'],
        away_team=sample_match['AwayTeam'],
        match_date=sample_match['Date'],
        season=sample_match['Season']
    )
    
    print("Sample match features:")
    for k, v in sorted(features.items()):
        print(f"  {k}: {v:.3f}")






