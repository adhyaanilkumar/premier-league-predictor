"""
High-level predictor wrapper for use by the FastAPI app or other clients.
"""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict

import torch

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.features.builder import FeatureBuilder
from src.features.sequences import SequenceMatchDataset
from src.models.network import HybridMatchPredictor


@dataclass
class PredictorConfig:
    data_dir: str = "data"
    models_dir: str = "models"


class PredictorService:
    def __init__(self, config: PredictorConfig = PredictorConfig()):
        self.config = config
        self.models_dir = Path(config.models_dir)

        # Load artifacts
        self.preprocessor = DataPreprocessor.load(str(self.models_dir / "preprocessor.pkl"))
        metadata = torch.load(self.models_dir / "metadata.pt", map_location="cpu")

        self.num_teams = metadata["num_teams"]
        self.static_feat_dim = metadata["static_feat_dim"]
        self.seq_input_dim = metadata["seq_input_dim"]
        self.sequence_length = metadata["sequence_length"]

        self.model = HybridMatchPredictor(
            num_teams=self.num_teams,
            seq_input_dim=self.seq_input_dim,
            static_feat_dim=self.static_feat_dim,
            sequence_length=self.sequence_length,
        )
        state = torch.load(self.models_dir / "match_predictor_final.pt", map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()

        loader = DataLoader(config.data_dir)
        self.full_df = loader.load_all()
        self.feature_builder = FeatureBuilder()

    def predict(self, home_team: str, away_team: str) -> Dict[str, float]:
        """
        Predict outcome probabilities for a given match-up.

        Returns dict with keys: home_win, draw, away_win
        """
        if home_team == away_team:
            raise ValueError("Home and away teams must be different.")

        if (
            home_team not in self.preprocessor.team_to_id
            or away_team not in self.preprocessor.team_to_id
        ):
            raise ValueError("Unknown team name.")

        last_row = self.full_df.iloc[-1]
        match_date = last_row["Date"] + timedelta(days=1)
        season = last_row["Season"]

        feat = self.feature_builder.build_match_features(
            df=self.full_df,
            home_team=home_team,
            away_team=away_team,
            match_date=match_date,
            season=season,
        )

        import pandas as pd

        feat["HomeTeam"] = home_team
        feat["AwayTeam"] = away_team
        feat["Date"] = match_date
        feat["Season"] = season
        feat["FTR"] = "D"

        feat_df = pd.DataFrame([feat])

        seq_dataset = SequenceMatchDataset(
            feature_df=feat_df,
            full_df=self.full_df,
            team_to_id=self.preprocessor.team_to_id,
            sequence_length=self.sequence_length,
        )

        sample = seq_dataset[0]
        home_id = sample["home_team_id"].unsqueeze(0)
        away_id = sample["away_team_id"].unsqueeze(0)
        features = sample["features"].unsqueeze(0)
        home_seq = sample["home_sequence"].unsqueeze(0)
        away_seq = sample["away_sequence"].unsqueeze(0)

        with torch.no_grad():
            logits = self.model(
                home_team_id=home_id,
                away_team_id=away_id,
                home_sequence=home_seq,
                away_sequence=away_seq,
                features=features,
            )
            probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()

        return {
            "home_win": float(probs[0]),
            "draw": float(probs[1]),
            "away_win": float(probs[2]),
        }



