# ML Prediction Module

Advanced multimodal stock prediction system for Stock Analyzer, integrating FinBERT embeddings, LSTM fusion models, XGBoost baselines, and Temporal Fusion Transformers.

## 🎯 Features

- **FinBERT Integration**: Financial-domain BERT for news sentiment and embeddings
- **XGBoost Baseline**: Fast, interpretable baseline with feature importance
- **LSTM Fusion**: Deep learning model combining price time series + sentiment
- **Multimodal**: Fuses price technicals with news/sentiment signals
- **Production-Ready**: FastAPI endpoints with caching and monitoring
- **Realistic Backtesting**: Transaction costs, slippage, position sizing
- **Interpretability**: Feature importance, attention weights, SHAP values

## 📁 Architecture

```
ml_prediction/
├── backtest/              # Backtesting engine
│   └── engine.py          # Transaction costs, slippage, position sizing
├── config.py              # Centralized configuration
├── data/                  # Data collection & processing
│   ├── collector.py       # OHLCV + news data fetching
│   └── features.py        # Feature engineering (technicals, returns, etc.)
├── features/              # Additional feature modules
│   ├── microstructure.py  # Intraday liquidity / order-flow features
│   └── sentiment_decay.py # Time-decayed FinBERT sentiment features
├── models/                # ML model implementations
│   ├── baseline.py        # XGBoost baseline (3 feature modes)
│   └── lstm_fusion.py     # LSTM with multimodal fusion
├── nlp/                   # NLP and text processing
│   └── finbert.py         # FinBERT embeddings & aggregation
├── serving/               # Model serving
│   └── predictor.py       # Unified prediction service with caching
├── targets/               # Target engineering
│   └── multi_horizon.py   # 3d/5d/10d & risk-adjusted targets
├── tests/                 # Test package (no test files added yet)
├── training/              # Training scripts
│   └── train_example.py   # Example training pipeline
└── requirements.txt       # Dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd /Users/khushpithva/Documents/Projects/Stock-analyzer
pip install -r ml_prediction/requirements.txt
```

**Core dependencies:**
- `torch` - PyTorch for LSTM models
- `transformers` - HuggingFace for FinBERT
- `xgboost` - Gradient boosting baseline
- `scikit-learn` - PCA, metrics, preprocessing
- `shap` - Model interpretability

### 2. Train Models

Train XGBoost and LSTM models for a stock:

```bash
# Train all models for RELIANCE
python ml_prediction/training/train_example.py --ticker RELIANCE.NS --model all

# Train only XGBoost
python ml_prediction/training/train_example.py --ticker RELIANCE.NS --model xgboost

# Train only LSTM
python ml_prediction/training/train_example.py --ticker TCS.NS --model lstm
```

**What happens:**
1. Fetches 3+ years of OHLCV data from yfinance
2. Engineers 40+ technical features (MA, RSI, MACD, BB, ATR, etc.)
3. Aligns news sentiment (using existing sentiment analyzer)
4. Trains XGBoost with 3 feature modes: price-only → price+VADER → price+FinBERT
5. Trains LSTM on 60-day sequences
6. Evaluates on test set (chronological split)
7. Saves models to `ml_prediction/models/checkpoints/`

### 3. Use API Endpoints

Start the Stock Analyzer server:

```bash
python -m uvicorn main:app --reload
```

#### Get ML Predictions

```bash
# Ensemble prediction from all models
curl -X POST "http://localhost:8000/api/ml/predict?ticker=RELIANCE"

# Specific model
curl -X POST "http://localhost:8000/api/ml/predict?ticker=TCS&model=lstm"
```

**Response:**
```json
{
  "ticker": "RELIANCE.NS",
  "timestamp": "2026-01-11T13:30:00",
  "current_price": 2850.50,
  "predictions": {
    "xgboost_price_only": {
      "predicted_return": 0.012,
      "confidence": 0.65,
      "model_type": "xgboost"
    },
    "lstm": {
      "predicted_return": 0.018,
      "confidence": 0.72,
      "model_type": "lstm"
    },
    "ensemble": {
      "predicted_return": 0.015,
      "confidence": 0.70,
      "model_type": "ensemble",
      "num_models": 2
    }
  },
  "data_points": 756
}
```

#### Check Model Status

```bash
curl "http://localhost:8000/api/ml/health"
curl "http://localhost:8000/api/ml/models/info"
```

## 🔬 Model Details

### XGBoost Baseline

**Three feature modes for ablation study:**

1. **price_only**: Technicals only (SMA, EMA, RSI, MACD, BB, ATR, Volume, Returns)
2. **price_vader**: Technicals + VADER sentiment scores  
3. **price_finbert**: Technicals + FinBERT embeddings (32-dim PCA)

**Hyperparameters** (see `config.py`):
- n_estimators: 100
- max_depth: 5
- learning_rate: 0.1
- Early stopping: 10 rounds

### LSTM Fusion

**Architecture:**
```
Input: [Batch, 60 timesteps, Features]
  ├─ Price features (20+ dimensions)
  ├─ Sentiment scores (VADER)
  └─ FinBERT embeddings (32-dim PCA)

LSTM(hidden=128, layers=2, dropout=0.2)
  ↓
Dense(64) → ReLU → Dropout
  ↓
Output: Next-day return prediction
```

**Training:**
- Optimizer: AdamW (lr=1e-3, weight decay=1e-5)
- Loss: MSE
- Early stopping: 15 epochs patience
- Learning rate scheduler: ReduceLROnPlateau
- Gradient clipping: 1.0

### Metrics Tracked

- **RMSE**: Root mean squared error
- **MAE**: Mean absolute error
- **R²**: Coefficient of determination
- **Directional Accuracy**: % of correct sign predictions (most important for trading!)

## 📊 Usage Examples

### Python API

```python
from ml_prediction.serving.predictor import get_predictor

# Get predictor instance
predictor = get_predictor()

# Load trained models
predictor.load_models()

# Get predictions
result = predictor.predict_single("RELIANCE.NS")

print(f"Ensemble return prediction: {result['predictions']['ensemble']['predicted_return']:.2%}")
```

### Training Custom Model

```python
from ml_prediction.data.collector import DataCollector, get_train_val_test_split
from ml_prediction.models.baseline import XGBoostBaseline

# Collect data
collector = DataCollector("TCS.NS", start_date="2021-01-01", end_date="2024-12-31")
data = collector.collect_full_dataset()

# Split
train_df, val_df, test_df = get_train_val_test_split(data)

X_train = train_df.drop(columns=['target'])
y_train = train_df['target']

X_val = val_df.drop(columns=['target'])
y_val = val_df['target']

# Train model
model = XGBoostBaseline(feature_mode="price_finbert")
metrics = model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    early_stopping_rounds=10
)

# Evaluate
test_metrics = model.evaluate(X_test, y_test)
print(f"Test directional accuracy: {test_metrics['eval_directional_accuracy']:.2%}")

# Save
model.save()
```

## ⚙️ Configuration

Edit `ml_prediction/config.py` to customize:

```python
# Data collection
config.data.default_start_date = "2021-01-01"
config.data.news_lookback_days = 30

# Model hyperparameters
config.model.sequence_length = 60  # LSTM lookback period
config.model.lstm_params['hidden_size'] = 128
config.model.lstm_params['learning_rate'] = 1e-3

# FinBERT settings
config.nlp.reduce_dim = True
config.nlp.reduced_dim = 32  # PCA target dimension

# Serving
config.serving.cache_ttl_seconds = 300  # 5 minutes
config.serving.ensemble_weights = {
    "xgboost": 0.3,
    "lstm": 0.7
}
```

## 🧪 Testing

```bash
# No test files exist in ml_prediction/tests/ yet (package contains only __init__.py).
# Once tests are added:
pytest ml_prediction/tests/
```

> Note: `ml_prediction/models/checkpoints/` is currently empty; run `train_example.py` first before calling `/api/ml/predict`.

## 🔄 Integration with Existing App

**Non-Breaking Design**: This module is **completely isolated** and does NOT modify core analytics code.

**Integration points:**
1. ✅ Uses existing `yfinance` data fetching from `main.py`
2. ✅ Enhances existing `analytics/sentiment_analyzer.py` (doesn't replace)
3. ✅ New API endpoints added to `main.py` (existing routes unchanged)
4. ✅ Optional FinBERT - falls back to VADER if not installed

## 📈 Performance Expectations

**Realistic expectations** (based on literature):

- **Directional Accuracy**: 52-58% (>50% is above random; >55% is excellent)
- **RMSE**: Depends on stock volatility; compare to naive baselines
- **Sharpe Ratio** (backtest): 0.5-1.5 after costs (>0.5 is good)

**Remember:**
- Stock prediction is inherently difficult
- News helps most around event days (earnings, announcements)
- Transaction costs significantly impact profitability
- Always backtest before real trading!

## 🚧 Roadmap

- [x] XGBoost baseline
- [x] LSTM fusion
- [x] FinBERT integration
- [x] API endpoints
- [ ] Temporal Fusion Transformer (TFT)
- [x] Backtesting engine module (`backtest/engine.py`)
- [ ] SHAP interpretability
- [ ] Frontend UI components
- [x] Multi-horizon target module (`targets/multi_horizon.py`)
- [ ] Ensemble with uncertainty (quantile predictions)

## 📚 References

- **FinBERT**: [HuggingFace Model](https://huggingface.co/yiyanghkust/finbert-tone)
- **Temporal Fusion Transformer**: [Lim et al., 2021](https://arxiv.org/abs/1912.09363)
- **Modern Portfolio Theory**: Markowitz (1952)

## ⚠️ Disclaimer

This ML prediction system is for **educational and research purposes only**.

- **No guarantee of profit**: Markets are non-stationary and adversarial
- **Past performance ≠ future results**
- **Test thoroughly**: Use paper trading before real money
- **Understand limitations**: Models can overfit, data can have biases
- **Regulatory compliance**: Follow all applicable trading regulations

## 🆘 Troubleshooting

### "ML prediction module not available"

**Solution**: Install dependencies
```bash
pip install torch transformers xgboost scikit-learn
```

### "No models loaded"

**Solution**: Train models first
```bash
python ml_prediction/training/train_example.py --ticker RELIANCE.NS
```

### "FinBERT not available"

**Solution**: FinBERT is optional. Models will use VADER sentiment instead.
To enable FinBERT:
```bash
pip install transformers torch
```

### "Insufficient data for sequences"

**Solution**: LSTM needs 60+ days of data. Increase date range in data collection.

## 📞 Support

For issues or questions:
1. Check the root [README.md](../README.md)
2. Review `ml_prediction/config.py` for settings
3. Enable debug logging: `logging.basicConfig(level=logging.DEBUG)`

---

**Built to enhance prediction capabilities while maintaining code integrity**
