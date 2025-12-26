"""
FastAPI backend for the Premier League match outcome predictor.
"""

from datetime import timedelta
from pathlib import Path
from typing import List, Dict

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.features.builder import FeatureBuilder
from src.features.sequences import SequenceMatchDataset
from src.models.network import HybridMatchPredictor


MODELS_DIR = Path("models")


class PredictRequest(BaseModel):
    home_team: str
    away_team: str


class PredictResponse(BaseModel):
    home_team: str
    away_team: str
    probabilities: Dict[str, float]


def _load_artifacts():
    if not MODELS_DIR.exists():
        raise RuntimeError("Models directory not found. Run the training pipeline first.")

    # Load preprocessor
    preprocessor = DataPreprocessor.load(str(MODELS_DIR / "preprocessor.pkl"))

    # Load metadata
    metadata = torch.load(MODELS_DIR / "metadata.pt", map_location="cpu")

    num_teams = metadata["num_teams"]
    static_feat_dim = metadata["static_feat_dim"]
    seq_input_dim = metadata["seq_input_dim"]
    sequence_length = metadata["sequence_length"]

    model = HybridMatchPredictor(
        num_teams=num_teams,
        seq_input_dim=seq_input_dim,
        static_feat_dim=static_feat_dim,
        sequence_length=sequence_length,
    )
    state_dict = torch.load(MODELS_DIR / "match_predictor_final.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    # Load full historical data for feature building
    loader = DataLoader("data")
    full_df = loader.load_all()

    feature_builder = FeatureBuilder()

    return model, preprocessor, full_df, feature_builder


app = FastAPI(title="Premier League Match Predictor")

model, preprocessor, full_df, feature_builder = _load_artifacts()


@app.get("/teams", response_model=List[str])
def get_teams():
    """List all available team names."""
    return sorted(preprocessor.get_all_teams())


@app.get("/history/{team}")
def get_team_history(team: str):
    """Return recent matches for a team."""
    loader = DataLoader("data")
    df = loader.load_all()
    team_df = loader.get_team_matches(team).tail(20)
    if team_df.empty:
        raise HTTPException(status_code=404, detail="Team not found or no matches.")
    return team_df.to_dict(orient="records")


@app.post("/predict", response_model=PredictResponse)
def predict_match(req: PredictRequest):
    """Predict outcome probabilities for a given fixture."""
    if req.home_team == req.away_team:
        raise HTTPException(status_code=400, detail="Home and away teams must be different.")

    if req.home_team not in preprocessor.team_to_id or req.away_team not in preprocessor.team_to_id:
        raise HTTPException(status_code=400, detail="Unknown team name.")

    # Use last known date + 1 day and last season for context
    last_row = full_df.iloc[-1]
    match_date = last_row["Date"] + timedelta(days=1)
    season = last_row["Season"]

    # Build feature dict for this hypothetical match
    feat_dict = feature_builder.build_match_features(
        df=full_df,
        home_team=req.home_team,
        away_team=req.away_team,
        match_date=match_date,
        season=season,
    )

    # Wrap into a DataFrame to be compatible with SequenceMatchDataset
    import pandas as pd

    feat_dict["HomeTeam"] = req.home_team
    feat_dict["AwayTeam"] = req.away_team
    feat_dict["Date"] = match_date
    feat_dict["Season"] = season
    # Dummy result to satisfy dataset schema (not used at inference)
    feat_dict["FTR"] = "D"

    feat_df = pd.DataFrame([feat_dict])

    # Build a tiny dataset just for this sample
    seq_dataset = SequenceMatchDataset(
        feature_df=feat_df,
        full_df=full_df,
        team_to_id=preprocessor.team_to_id,
        sequence_length=model.sequence_length,
    )

    sample = seq_dataset[0]
    home_id = sample["home_team_id"].unsqueeze(0)
    away_id = sample["away_team_id"].unsqueeze(0)
    features = sample["features"].unsqueeze(0)
    home_seq = sample["home_sequence"].unsqueeze(0)
    away_seq = sample["away_sequence"].unsqueeze(0)

    with torch.no_grad():
        logits = model(
            home_team_id=home_id,
            away_team_id=away_id,
            home_sequence=home_seq,
            away_sequence=away_seq,
            features=features,
        )
        probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()

    result = PredictResponse(
        home_team=req.home_team,
        away_team=req.away_team,
        probabilities={
            "home_win": float(probs[0]),
            "draw": float(probs[1]),
            "away_win": float(probs[2]),
        },
    )
    return result



