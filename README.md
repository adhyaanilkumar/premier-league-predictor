# ⚽ Premier League Match Predictor

A machine learning system that predicts Premier League match outcomes using neural networks and XGBoost, combining historical match data with dynamic ELO ratings.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Features

- **Hybrid Neural Network**: BiLSTM with self-attention for encoding team match sequences
- **XGBoost Ensemble**: Gradient boosting model for robust predictions
- **ELO Rating System**: Dynamic ratings with home advantage, goal difference bonus, and season regression
- **REST API**: FastAPI backend for real-time predictions
- **React Frontend**: Modern UI for match predictions
- **30+ Seasons of Data**: Historical Premier League data from multiple seasons

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    HybridMatchPredictor                      │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Team         │  │ BiLSTM +     │  │ Static Features  │  │
│  │ Embeddings   │  │ Attention    │  │ (ELO, Form, etc) │  │
│  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘  │
│         │                 │                    │            │
│         └─────────────────┼────────────────────┘            │
│                           ▼                                 │
│                   ┌───────────────┐                         │
│                   │   MLP Head    │                         │
│                   │  (256 → 3)    │                         │
│                   └───────────────┘                         │
│                           │                                 │
│                           ▼                                 │
│              [Home Win, Draw, Away Win]                     │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
premier-league-predictor/
├── backend/
│   ├── main.py              # FastAPI application
│   └── predictor.py         # Prediction utilities
├── frontend/
│   ├── src/
│   │   ├── App.jsx          # Main React component
│   │   └── main.jsx         # Entry point
│   ├── index.html
│   └── package.json
├── src/
│   ├── data/
│   │   ├── loader.py        # Data loading utilities
│   │   ├── preprocessor.py  # Feature preprocessing
│   │   └── scraper.py       # Data scraping tools
│   ├── features/
│   │   ├── builder.py       # Feature engineering
│   │   ├── elo.py           # ELO rating system
│   │   └── sequences.py     # Sequence dataset creation
│   ├── models/
│   │   ├── network.py       # Neural network architectures
│   │   ├── trainer.py       # Training loop
│   │   ├── evaluator.py     # Model evaluation
│   │   └── xgboost_model.py # XGBoost implementation
│   └── training/
│       ├── config.py        # Training configuration
│       ├── pipeline.py      # Neural network pipeline
│       └── pipeline_xgboost.py  # XGBoost pipeline
├── data/                    # Historical match CSVs
├── models/                  # Saved model weights
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+ (for frontend)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/premier-league-predictor.git
   cd premier-league-predictor
   ```

2. **Set up Python environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # source venv/bin/activate  # Linux/Mac
   pip install -r requirements.txt
   ```

3. **Install frontend dependencies**
   ```bash
   cd frontend
   npm install
   ```

### Running the Application

1. **Start the API server**
   ```bash
   uvicorn backend.main:app --reload
   ```

2. **Start the frontend** (in a new terminal)
   ```bash
   cd frontend
   npm run dev
   ```

3. **Access the application**
   - API: http://localhost:8000
   - API Docs: http://localhost:8000/docs
   - Frontend: http://localhost:5173

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/teams` | List all available teams |
| `GET` | `/history/{team}` | Get recent matches for a team |
| `POST` | `/predict` | Predict match outcome |

### Example Prediction Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"home_team": "Arsenal", "away_team": "Chelsea"}'
```

### Response

```json
{
  "home_team": "Arsenal",
  "away_team": "Chelsea",
  "probabilities": {
    "home_win": 0.45,
    "draw": 0.28,
    "away_win": 0.27
  }
}
```

## 🧠 Model Details

### ELO Rating System

The ELO system tracks team strength over time with:
- **K-factor**: 20 (rating volatility)
- **Home advantage**: 65 ELO points
- **Goal difference multiplier**: Bigger wins = larger rating changes
- **Season regression**: 10% regression to mean between seasons

### Neural Network Architecture

- **Team Embeddings**: 64-dimensional learned representations
- **Sequence Encoder**: BiLSTM (128 hidden units) with self-attention
- **Sequence Length**: Last N matches per team
- **MLP Classifier**: 256 → 3 (with dropout 0.3)
- **Output**: 3-way classification (Home/Draw/Away)

### Features Used

- ELO ratings and differential
- Recent form (goals scored/conceded)
- Head-to-head statistics
- Home/away performance
- Betting odds implied probabilities (when available)

## 📈 Training

To train the model from scratch:

```bash
# Neural Network
python -m src.training.pipeline

# XGBoost
python -m src.training.pipeline_xgboost
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Historical match data from [football-data.co.uk](https://www.football-data.co.uk/)
- Inspired by ELO rating systems used in chess and other sports

---

**Disclaimer**: This tool is for educational purposes only. Sports betting involves risk and should be done responsibly.
