"""
End-to-end training pipeline for the Premier League match predictor.

Usage (from project root):
    python -m src.training.pipeline
"""

from pathlib import Path
from typing import Dict, Any

import torch

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor, create_train_val_test_split
from src.features.builder import FeatureBuilder
from src.features.sequences import SequenceMatchDataset, create_data_loaders
from src.models.network import HybridMatchPredictor
from src.models.trainer import Trainer, TrainerConfig
from src.models.evaluator import evaluate_model, compute_team_volatility_from_data
from .config import TrainingConfig


def run_training(config: TrainingConfig) -> Dict[str, Any]:
    # 1. Load raw data
    loader = DataLoader(config.data_dir)
    df = loader.load_all(min_season=config.min_season)

    # 2. Train/val/test split by season
    train_df, val_df, test_df = create_train_val_test_split(df)

    # 3. Preprocess (encode teams / scale stats)
    preprocessor = DataPreprocessor()
    train_proc = preprocessor.fit_transform(train_df)
    val_proc = preprocessor.transform(val_df)
    test_proc = preprocessor.transform(test_df)

    # 4. Build context-aware features
    feature_builder = FeatureBuilder()
    train_features = feature_builder.build_dataset(train_proc)
    val_features = feature_builder.build_dataset(val_proc)
    test_features = feature_builder.build_dataset(test_proc)

    # 5. Sequence datasets & dataloaders
    team_to_id = preprocessor.team_to_id
    train_dataset = SequenceMatchDataset(
        feature_df=train_features,
        full_df=train_proc,
        team_to_id=team_to_id,
        sequence_length=config.sequence_length,
    )
    val_dataset = SequenceMatchDataset(
        feature_df=val_features,
        full_df=val_proc,
        team_to_id=team_to_id,
        sequence_length=config.sequence_length,
    )
    test_dataset = SequenceMatchDataset(
        feature_df=test_features,
        full_df=test_proc,
        team_to_id=team_to_id,
        sequence_length=config.sequence_length,
    )

    train_loader, val_loader, test_loader = create_data_loaders(
        train_features=train_features,
        val_features=val_features,
        test_features=test_features,
        team_to_id=team_to_id,
        batch_size=config.batch_size,
        num_workers=0,
        train_full_df=train_proc,
        val_full_df=val_proc,
        test_full_df=test_proc,
        sequence_length=config.sequence_length,
    )

    # 6. Build model
    num_teams = preprocessor.get_num_teams()
    static_feat_dim = train_dataset.get_feature_dim()
    seq_input_dim = train_dataset.get_sequence_dim()

    model = HybridMatchPredictor(
        num_teams=num_teams,
        seq_input_dim=seq_input_dim,
        static_feat_dim=static_feat_dim,
        sequence_length=config.sequence_length,
        team_emb_dim=config.team_emb_dim,
        lstm_hidden_dim=config.lstm_hidden_dim,
        lstm_layers=config.lstm_layers,
        mlp_hidden_dim=config.mlp_hidden_dim,
        dropout=config.dropout,
    )

    # 7. Trainer
    class_weights = train_dataset.get_class_weights()
    trainer_cfg = TrainerConfig(
        epochs=config.epochs,
        lr=config.lr,
        weight_decay=config.weight_decay,
        device=config.device if torch.cuda.is_available() else "cpu",
        grad_clip=config.grad_clip,
        checkpoint_dir=config.checkpoint_dir,
        early_stopping_patience=config.early_stopping_patience,
    )
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=trainer_cfg,
        class_weights=class_weights,
        use_static_features=True,
    )

    history = trainer.fit()

    # 8. Final evaluation on test set
    metrics = evaluate_model(model, test_loader, device=trainer_cfg.device)

    # 9. Persist artifacts
    models_dir = Path(config.checkpoint_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save final model (best weights already loaded by trainer)
    torch.save(model.state_dict(), models_dir / "match_predictor_final.pt")

    # Save preprocessor
    preprocessor.save(str(models_dir / "preprocessor.pkl"))

    # Save metadata
    metadata = {
        "num_teams": num_teams,
        "static_feat_dim": static_feat_dim,
        "seq_input_dim": seq_input_dim,
        "sequence_length": config.sequence_length,
        "feature_columns": train_dataset.base_dataset.feature_columns,
    }
    torch.save(metadata, models_dir / "metadata.pt")

    # 10. Extract team volatility rankings from historical data
    # Combine all features for comprehensive volatility calculation
    import pandas as pd
    all_features = pd.concat([train_features, val_features, test_features], ignore_index=True)
    volatility_df = compute_team_volatility_from_data(all_features)

    return {
        "history": history,
        "metrics": metrics,
        "metadata": metadata,
        "volatility_ranking": volatility_df,
    }


if __name__ == "__main__":
    cfg = TrainingConfig()
    results = run_training(cfg)
    print("Training complete.")
    print("Test metrics:", results["metrics"])
    
    # Display team volatility rankings
    print("\n" + "="*60)
    print("TEAM VOLATILITY RANKINGS (Based on Historical Result Variance)")
    print("="*60)
    print("Higher volatility = more unpredictable results over time")
    print("(Teams with inconsistent results - sometimes winning big, sometimes losing)")
    print("-"*60)
    volatility_df = results["volatility_ranking"]
    print("\nTop 10 Most Unpredictable Teams:")
    print(volatility_df.head(10).to_string(index=False))
    print("\nTop 10 Most Predictable Teams:")
    print(volatility_df.tail(10).to_string(index=False))


