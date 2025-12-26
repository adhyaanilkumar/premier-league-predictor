"""
XGBoost training pipeline for the Premier League match predictor.

Usage (from project root):
    python -m src.training.pipeline_xgboost

Improvements over baseline:
    - ELO ratings for team strength
    - Betting odds as implied probabilities
    - Class weights to address draw imbalance
"""

from pathlib import Path
from typing import Dict, Any
import pandas as pd
import numpy as np

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor, create_train_val_test_split
from src.features.builder import FeatureBuilder
from src.features.elo import compute_elo_ratings, add_betting_odds_features
from src.models.xgboost_model import XGBoostMatchPredictor, compute_class_weights
from src.models.evaluator import compute_team_volatility_from_data


def tune_xgboost_hyperparameters(
    X_train, y_train, X_val, y_val
) -> Dict[str, Any]:
    """
    Tune XGBoost hyperparameters using grid search on validation set.
    
    Focus on reducing overfitting through:
    - Shallower trees (max_depth)
    - Higher regularization (reg_alpha, reg_lambda, gamma)
    - More aggressive subsampling
    - Higher min_child_weight
    """
    from sklearn.metrics import accuracy_score
    import xgboost as xgb
    
    # Parameter grid focused on regularization
    param_grid = {
        'max_depth': [2, 3, 4],
        'learning_rate': [0.01, 0.05, 0.1],
        'min_child_weight': [5, 10, 20],
        'subsample': [0.6, 0.7, 0.8],
        'colsample_bytree': [0.6, 0.7, 0.8],
        'reg_alpha': [0.5, 1.0, 2.0],
        'reg_lambda': [1.0, 2.0, 5.0],
        'gamma': [0, 0.1, 0.5],
    }
    
    # Use a smaller subset for faster tuning
    best_val_acc = 0
    best_params = {}
    
    # Simplified search: test key combinations
    test_configs = [
        # Conservative - strong regularization
        {'max_depth': 2, 'learning_rate': 0.05, 'min_child_weight': 10, 
         'subsample': 0.6, 'colsample_bytree': 0.6, 'reg_alpha': 1.0, 'reg_lambda': 2.0, 'gamma': 0.1},
        # Moderate
        {'max_depth': 3, 'learning_rate': 0.05, 'min_child_weight': 5, 
         'subsample': 0.7, 'colsample_bytree': 0.7, 'reg_alpha': 0.5, 'reg_lambda': 1.0, 'gamma': 0.1},
        # Slightly deeper
        {'max_depth': 4, 'learning_rate': 0.03, 'min_child_weight': 10, 
         'subsample': 0.6, 'colsample_bytree': 0.6, 'reg_alpha': 1.0, 'reg_lambda': 2.0, 'gamma': 0.5},
        # Very shallow
        {'max_depth': 2, 'learning_rate': 0.1, 'min_child_weight': 20, 
         'subsample': 0.5, 'colsample_bytree': 0.5, 'reg_alpha': 2.0, 'reg_lambda': 5.0, 'gamma': 0.5},
        # Balanced
        {'max_depth': 3, 'learning_rate': 0.03, 'min_child_weight': 15, 
         'subsample': 0.65, 'colsample_bytree': 0.65, 'reg_alpha': 1.5, 'reg_lambda': 3.0, 'gamma': 0.2},
    ]
    
    print(f"    Testing {len(test_configs)} configurations...")
    
    for i, params in enumerate(test_configs):
        model = xgb.XGBClassifier(
            n_estimators=200,
            objective='multi:softprob',
            num_class=3,
            eval_metric='mlogloss',
            tree_method='hist',
            random_state=42,
            early_stopping_rounds=20,
            **params
        )
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        
        y_pred = model.predict(X_val)
        val_acc = accuracy_score(y_val, y_pred)
        
        y_train_pred = model.predict(X_train)
        train_acc = accuracy_score(y_train, y_train_pred)
        
        overfit_gap = train_acc - val_acc
        
        print(f"    Config {i+1}: train={train_acc:.3f}, val={val_acc:.3f}, gap={overfit_gap:.3f}")
        
        # Prefer configs with good val_acc and low overfit gap
        score = val_acc - 0.2 * overfit_gap  # Penalize overfitting
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = params.copy()
            best_params['n_estimators'] = model.best_iteration + 1
    
    print(f"    Best validation accuracy: {best_val_acc:.4f}")
    return best_params


def run_xgboost_training(
    data_dir: str = "data",
    min_season: str = "2015-16",
    checkpoint_dir: str = "models",
    tune_hyperparams: bool = True,
) -> Dict[str, Any]:
    """
    Run the complete XGBoost training pipeline.
    
    Args:
        data_dir: Directory with data files
        min_season: Minimum season to include
        checkpoint_dir: Directory to save model
        tune_hyperparams: Whether to run hyperparameter tuning
        
    Returns:
        Dictionary with metrics and artifacts
    """
    print("=" * 60)
    print("XGBOOST TRAINING PIPELINE (Enhanced)")
    print("=" * 60)
    print("Features: ELO ratings, Betting odds, Class weights")
    
    # 1. Load raw data
    print("\n[1/7] Loading data...")
    loader = DataLoader(data_dir)
    df = loader.load_all(min_season=min_season)
    print(f"    Loaded {len(df)} matches")
    
    # 2. Compute ELO ratings (must be done on full dataset before split)
    print("\n[2/7] Computing ELO ratings...")
    df = compute_elo_ratings(df)
    print(f"    ELO range: {df['home_elo'].min():.0f} - {df['home_elo'].max():.0f}")
    
    # 3. Add betting odds as implied probabilities
    print("\n[3/7] Adding betting odds features...")
    df = add_betting_odds_features(df)
    has_odds = 'B365H' in df.columns
    print(f"    Betting odds available: {has_odds}")

    # 4. Train/val/test split by season
    print("\n[4/7] Splitting data by season...")
    train_df, val_df, test_df = create_train_val_test_split(df)
    print(f"    Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # 5. Preprocess (encode teams)
    print("\n[5/7] Preprocessing...")
    preprocessor = DataPreprocessor()
    train_proc = preprocessor.fit_transform(train_df)
    val_proc = preprocessor.transform(val_df)
    test_proc = preprocessor.transform(test_df)
    print(f"    {preprocessor.get_num_teams()} teams encoded")

    # 6. Build context-aware features
    print("\n[6/7] Building features...")
    feature_builder = FeatureBuilder()
    train_features = feature_builder.build_dataset(train_proc)
    val_features = feature_builder.build_dataset(val_proc)
    test_features = feature_builder.build_dataset(test_proc)
    
    # Merge ELO and betting odds features from original data
    elo_odds_cols = ['home_elo', 'away_elo', 'elo_diff', 'elo_home_expected',
                     'odds_home_prob', 'odds_draw_prob', 'odds_away_prob', 'odds_favorite_margin']
    
    # For train
    train_features = train_features.reset_index(drop=True)
    train_proc_reset = train_proc.reset_index(drop=True)
    for col in elo_odds_cols:
        if col in train_proc_reset.columns:
            train_features[col] = train_proc_reset[col].values
    
    # For val
    val_features = val_features.reset_index(drop=True)
    val_proc_reset = val_proc.reset_index(drop=True)
    for col in elo_odds_cols:
        if col in val_proc_reset.columns:
            val_features[col] = val_proc_reset[col].values
    
    # For test
    test_features = test_features.reset_index(drop=True)
    test_proc_reset = test_proc.reset_index(drop=True)
    for col in elo_odds_cols:
        if col in test_proc_reset.columns:
            test_features[col] = test_proc_reset[col].values
    
    n_features = len([c for c in train_features.columns if c not in ['HomeTeam', 'AwayTeam', 'Date', 'Season', 'FTR', 'FTHG', 'FTAG', 'match_idx']])
    print(f"    Total features: {n_features} columns")

    # 7. Prepare data for XGBoost
    print("\n[7/7] Training XGBoost model...")
    team_to_id = preprocessor.team_to_id
    
    # Prepare feature matrices first for hyperparameter tuning
    temp_model = XGBoostMatchPredictor()
    X_train, y_train = temp_model.prepare_features(train_features, team_to_id)
    X_val, y_val = temp_model.prepare_features(val_features, team_to_id)
    X_test, y_test = temp_model.prepare_features(test_features, team_to_id)
    
    if tune_hyperparams:
        print("\n    Running hyperparameter tuning...")
        best_params = tune_xgboost_hyperparameters(X_train, y_train, X_val, y_val)
        print(f"    Best params: {best_params}")
    else:
        # Conservative defaults to prevent overfitting
        best_params = {
            'n_estimators': 100,
            'max_depth': 3,
            'learning_rate': 0.05,
            'subsample': 0.7,
            'colsample_bytree': 0.7,
            'min_child_weight': 5,
            'reg_alpha': 1.0,
            'reg_lambda': 2.0,
            'gamma': 0.1,
        }
    
    model = XGBoostMatchPredictor(**best_params)
    model.feature_columns = temp_model.feature_columns  # Copy feature columns
    
    # Show class distribution
    unique, counts = np.unique(y_train, return_counts=True)
    class_names = {0: 'Home', 1: 'Draw', 2: 'Away'}
    print("\n    Class distribution (train):")
    for c, n in zip(unique, counts):
        print(f"      {class_names[c]}: {n} ({100*n/len(y_train):.1f}%)")
    print("    Using balanced class weights to address draw imbalance...")
    
    # Train with the prepared data (class weights enabled by default)
    history = model.fit(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        early_stopping_rounds=20,
        verbose=True,
        use_class_weights=True,  # Address draw imbalance
    )

    # 8. Evaluate
    print("\n    Evaluating on test set...")
    train_metrics = model.evaluate(X_train, y_train)
    val_metrics = model.evaluate(X_val, y_val)
    test_metrics = model.evaluate(X_test, y_test)
    
    print(f"\n    Train Accuracy: {train_metrics['accuracy']:.4f}")
    print(f"    Val Accuracy:   {val_metrics['accuracy']:.4f}")
    print(f"    Test Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"    Test F1 Macro:  {test_metrics['f1_macro']:.4f}")

    # Save artifacts
    models_dir = Path(checkpoint_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    
    model.save(str(models_dir / "xgboost_predictor.pkl"))
    preprocessor.save(str(models_dir / "preprocessor.pkl"))
    
    # Get feature importance
    importance_df = model.get_feature_importance()
    
    # Get volatility rankings
    all_features = pd.concat([train_features, val_features, test_features], ignore_index=True)
    volatility_df = compute_team_volatility_from_data(all_features)

    return {
        "history": history,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "feature_importance": importance_df,
        "volatility_ranking": volatility_df,
    }


def print_confusion_matrix(metrics: Dict[str, Any]) -> None:
    """Print a formatted confusion matrix."""
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print("              Home    Draw    Away")
    print(f"  Home Win:   {metrics['cm_h_d_a_00']:4d}    {metrics['cm_h_d_a_01']:4d}    {metrics['cm_h_d_a_02']:4d}")
    print(f"  Draw:       {metrics['cm_h_d_a_10']:4d}    {metrics['cm_h_d_a_11']:4d}    {metrics['cm_h_d_a_12']:4d}")
    print(f"  Away Win:   {metrics['cm_h_d_a_20']:4d}    {metrics['cm_h_d_a_21']:4d}    {metrics['cm_h_d_a_22']:4d}")


if __name__ == "__main__":
    results = run_xgboost_training()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    # Test metrics summary
    print("\nTEST SET RESULTS:")
    print(f"  Accuracy: {results['test_metrics']['accuracy']:.4f}")
    print(f"  F1 Macro: {results['test_metrics']['f1_macro']:.4f}")
    print_confusion_matrix(results['test_metrics'])
    
    # Feature importance
    print("\n" + "=" * 60)
    print("TOP 15 MOST IMPORTANT FEATURES")
    print("=" * 60)
    print(results['feature_importance'].head(15).to_string(index=False))
    
    # Team volatility
    print("\n" + "=" * 60)
    print("TEAM VOLATILITY RANKINGS (Based on Historical Result Variance)")
    print("=" * 60)
    print("Higher volatility = more unpredictable results over time")
    print("-" * 60)
    print("\nTop 10 Most Unpredictable Teams:")
    print(results['volatility_ranking'].head(10).to_string(index=False))
    print("\nTop 10 Most Predictable Teams:")
    print(results['volatility_ranking'].tail(10).to_string(index=False))

