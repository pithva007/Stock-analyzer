"""
LSTM Fusion Model (PyTorch 2.x compatible)
Implements train-only feature & target scaling, safe best-weight deepcopy,
batch-size-1-safe prediction output, and `weights_only=True` atomic checkpoints.
"""

import copy
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    if sys.platform == "darwin":
        # Avoid macOS dual-libomp deadlock when XGBoost is used in the same process
        torch.set_num_threads(1)
    TORCH_AVAILABLE = True
    TORCH_VERSION = str(getattr(torch, "__version__", "unknown"))
except ImportError:
    TORCH_AVAILABLE = False
    TORCH_VERSION = None
    logger.warning("PyTorch not available. Install with: pip install torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config


if TORCH_AVAILABLE:
    class StockSequenceDataset(Dataset):
        """PyTorch Dataset for stock sequences."""

        def __init__(self, X: np.ndarray, y: np.ndarray):
            self.X = torch.tensor(X, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32)

        def __len__(self):
            return len(self.X)

        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]


    class LSTMFusionModel(nn.Module):
        """LSTM network for multivariate time-series return prediction."""

        def __init__(
            self,
            input_dim: int,
            hidden_size: int = 64,
            num_layers: int = 2,
            dropout: float = 0.2,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            last_output = lstm_out[:, -1, :]
            return self.fc(last_output)


class LSTMPredictor:
    """
    Wrapper class for PyTorch 2.x LSTM training, scaling, evaluation, and checkpointing.
    Feature and target scalers are fitted strictly on training data ONLY (zero leakage)
    and stored as primitive float lists so `torch.load(..., weights_only=True)` works safely.
    """

    SCHEMA_VERSION = 2

    def __init__(
        self,
        input_dim: Optional[int] = None,
        sequence_length: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
        random_seed: Optional[int] = None,
        **lstm_params,
    ):
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not installed, LSTM will not work")
            self.model = None
            return

        params = {**config.model.lstm_params, **lstm_params}
        self.input_dim = input_dim
        self.sequence_length = sequence_length or config.model.sequence_length
        self.feature_names: Optional[List[str]] = list(feature_names) if feature_names else None
        self.random_seed = config.model.random_seed if random_seed is None else int(random_seed)

        self.hidden_size = int(params.get('hidden_size', 64))
        self.num_layers = int(params.get('num_layers', 2))
        self.dropout = float(params.get('dropout', 0.2))
        self.batch_size = int(params.get('batch_size', 32))
        self.learning_rate = float(params.get('learning_rate', 1e-3))
        self.weight_decay = float(params.get('weight_decay', 1e-4))
        self.max_epochs = int(params.get('max_epochs', 40))
        self.patience = int(params.get('patience', 8))

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.feature_scaler: Optional[StandardScaler] = None
        self.target_scaler: Optional[StandardScaler] = None
        self.history: Dict[str, List[float]] = {'train_loss': [], 'val_loss': []}
        self.best_model_state = None
        self.metadata: Dict = {}

    def _init_model(self):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        if self.input_dim is None or self.input_dim <= 0:
            raise ValueError("input_dim must be a positive integer")

        self.model = LSTMFusionModel(
            input_dim=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

    @staticmethod
    def _build_scaler_from_stats(mean: List[float], scale: List[float]) -> StandardScaler:
        scaler = StandardScaler()
        scaler.mean_ = np.asarray(mean, dtype=np.float64)
        scaler.scale_ = np.asarray(scale, dtype=np.float64)
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(mean)
        return scaler

    def _fit_scalers(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Fit StandardScalers strictly on training data (never val/test)."""
        n_samples, seq_len, n_features = X_train.shape
        X_flat = np.nan_to_num(X_train.reshape(-1, n_features), nan=0.0, posinf=0.0, neginf=0.0)
        self.feature_scaler = StandardScaler()
        self.feature_scaler.fit(X_flat)

        y_col = np.nan_to_num(y_train.reshape(-1, 1), nan=0.0, posinf=0.0, neginf=0.0)
        self.target_scaler = StandardScaler()
        self.target_scaler.fit(y_col)

    def _transform_X(self, X: np.ndarray) -> np.ndarray:
        if X.ndim != 3:
            raise ValueError(f"Expected 3D sequence array (n, seq_len, n_features), got shape {X.shape}")
        if self.input_dim is not None and X.shape[2] != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} features per timestep, got {X.shape[2]}")
        if self.feature_scaler is None:
            raise RuntimeError("Feature scaler is not fitted or loaded")
        n, s, f = X.shape
        if not np.isfinite(X).all():
            raise ValueError("Input sequence contains NaN or Inf values")
        scaled = self.feature_scaler.transform(X.reshape(-1, f)).reshape(n, s, f)
        return np.clip(scaled, -10.0, 10.0).astype(np.float32)

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        if self.target_scaler is None:
            raise RuntimeError("Target scaler is not fitted or loaded")
        return self.target_scaler.transform(np.asarray(y, dtype=np.float64).reshape(-1, 1)).reshape(-1).astype(np.float32)

    def _inverse_transform_y(self, y_scaled: np.ndarray) -> np.ndarray:
        if self.target_scaler is None:
            raise RuntimeError("Target scaler is not fitted or loaded")
        return self.target_scaler.inverse_transform(
            np.asarray(y_scaled, dtype=np.float64).reshape(-1, 1)
        ).reshape(-1)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
    ) -> Dict[str, List[float]]:
        """Train LSTM with reproducible seeding, train-only scaling, and PyTorch 2.x API."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("Cannot train: PyTorch is not installed")
        if X_train.ndim != 3 or len(X_train) == 0:
            raise ValueError("X_train must be a non-empty 3D array (n_samples, seq_len, n_features)")
        if not np.isfinite(X_train).all() or not np.isfinite(y_train).all():
            raise ValueError("Training arrays contain NaN or Inf values")

        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        self.input_dim = int(X_train.shape[2])
        self.sequence_length = int(X_train.shape[1])
        self.history = {'train_loss': [], 'val_loss': []}
        self.best_model_state = None

        # Fit scalers on TRAIN split ONLY
        self._fit_scalers(X_train, y_train)
        X_train_scaled = self._transform_X(X_train)
        y_train_scaled = self._transform_y(y_train)

        self._init_model()

        train_loader = DataLoader(
            StockSequenceDataset(X_train_scaled, y_train_scaled),
            batch_size=self.batch_size,
            shuffle=True,
        )

        val_loader = None
        if X_val is not None and y_val is not None and len(X_val) > 0:
            X_val_scaled = self._transform_X(X_val)
            y_val_scaled = self._transform_y(y_val)
            val_loader = DataLoader(
                StockSequenceDataset(X_val_scaled, y_val_scaled),
                batch_size=self.batch_size,
                shuffle=False,
            )

        criterion = nn.MSELoss()
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        # PyTorch 2.x compatible: `verbose` arg was removed
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=max(2, self.patience // 2),
        )

        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0

        for epoch in range(self.max_epochs):
            self.model.train()
            train_losses = []

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device).unsqueeze(1)

                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(float(loss.item()))

            avg_train_loss = float(np.mean(train_losses))
            self.history['train_loss'].append(avg_train_loss)

            if val_loader is not None:
                self.model.eval()
                val_losses = []
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device)
                        batch_y = batch_y.to(self.device).unsqueeze(1)
                        outputs = self.model(batch_X)
                        val_losses.append(float(criterion(outputs, batch_y).item()))

                avg_val_loss = float(np.mean(val_losses))
                self.history['val_loss'].append(avg_val_loss)
                scheduler.step(avg_val_loss)

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_epoch = epoch + 1
                    patience_counter = 0
                    # Deep-copy weights so later epochs do not mutate the saved best state!
                    self.best_model_state = copy.deepcopy(self.model.state_dict())
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        logger.info(f"LSTM early stopping at epoch {epoch + 1} (best epoch {best_epoch})")
                        break

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        self.model.eval()
        self.metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "model_version": config.model.model_version,
            "model_type": "lstm",
            "input_dim": self.input_dim,
            "sequence_length": self.sequence_length,
            "feature_names": list(self.feature_names) if self.feature_names else None,
            "prediction_horizon": config.model.prediction_horizon,
            "random_seed": self.random_seed,
            "torch_version": TORCH_VERSION,
            "epochs_trained": len(self.history['train_loss']),
            "best_epoch": best_epoch if val_loader is not None else len(self.history['train_loss']),
            "best_val_loss_scaled": round(float(best_val_loss), 6) if math.isfinite(best_val_loss) else None,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "metrics": {},
        }
        if metadata:
            self.metadata.update(metadata)

        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict forward returns in original unscaled units.
        Always returns a 1D numpy array of shape `(n_samples,)` (even when n_samples == 1).
        """
        if not TORCH_AVAILABLE or self.model is None:
            raise RuntimeError("LSTM model is not trained or loaded")
        if X.ndim != 3 or len(X) == 0:
            raise ValueError(f"Expected non-empty 3D sequence array, got shape {X.shape}")

        X_scaled = self._transform_X(X)
        self.model.eval()
        loader = DataLoader(
            StockSequenceDataset(X_scaled, np.zeros(len(X_scaled), dtype=np.float32)),
            batch_size=self.batch_size,
            shuffle=False,
        )

        scaled_preds = []
        with torch.no_grad():
            for batch_X, _ in loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                scaled_preds.append(outputs.cpu().numpy().reshape(-1))

        flat_scaled = np.concatenate(scaled_preds, axis=0)
        return self._inverse_transform_y(flat_scaled).reshape(-1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate on held-out sequences in original return units."""
        y_true = np.asarray(y, dtype=float).reshape(-1)
        y_pred = self.predict(X)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        if len(y_true) == 0:
            return {}

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.std(y_true) > 0 else 0.0
        direction_accuracy = float((np.sign(y_true) == np.sign(y_pred)).mean())
        baseline_up_rate = float((y_true > 0).mean())

        return {
            'eval_rmse': round(rmse, 6) if math.isfinite(rmse) else None,
            'eval_mae': round(mae, 6) if math.isfinite(mae) else None,
            'eval_r2': round(r2, 4) if math.isfinite(r2) else None,
            'eval_directional_accuracy': round(direction_accuracy, 4),
            'eval_baseline_up_rate': round(baseline_up_rate, 4),
            'eval_samples': int(len(y_true)),
        }

    def save(self, filepath: Optional[Path] = None) -> Path:
        """Atomically save model weights, primitive scaler stats, and metadata."""
        if not TORCH_AVAILABLE or self.model is None:
            raise RuntimeError("No trained LSTM model to save")
        if self.feature_scaler is None or self.target_scaler is None:
            raise RuntimeError("Cannot save LSTM without fitted feature and target scalers")

        if filepath is None:
            filepath = config.model.checkpoint_dir / "lstm_fusion.pt"
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = filepath.with_suffix(filepath.suffix + ".tmp")

        payload = {
            'schema_version': self.SCHEMA_VERSION,
            'model_state_dict': {k: v.cpu() for k, v in self.model.state_dict().items()},
            'input_dim': int(self.input_dim),
            'sequence_length': int(self.sequence_length),
            'hidden_size': int(self.hidden_size),
            'num_layers': int(self.num_layers),
            'dropout': float(self.dropout),
            'feature_names': list(self.feature_names) if self.feature_names else None,
            'feature_scaler_mean': [float(x) for x in self.feature_scaler.mean_],
            'feature_scaler_scale': [float(x) for x in self.feature_scaler.scale_],
            'target_scaler_mean': [float(x) for x in self.target_scaler.mean_],
            'target_scaler_scale': [float(x) for x in self.target_scaler.scale_],
            'history': {
                k: [float(v) for v in vals]
                for k, vals in self.history.items()
            },
            'metadata': dict(self.metadata),
        }
        torch.save(payload, tmp_path)
        tmp_path.replace(filepath)
        logger.info(f"LSTM model saved atomically to {filepath}")
        return filepath

    def load(self, filepath: Path) -> None:
        """Load and validate an LSTM checkpoint safely with `weights_only=True`."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")

        checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Invalid LSTM checkpoint format: {filepath}")

        required = (
            'model_state_dict', 'input_dim',
            'feature_scaler_mean', 'feature_scaler_scale',
            'target_scaler_mean', 'target_scaler_scale',
        )
        for key in required:
            if key not in checkpoint or checkpoint[key] is None:
                raise ValueError(f"LSTM checkpoint missing required key '{key}': {filepath}")

        self.input_dim = int(checkpoint['input_dim'])
        self.sequence_length = int(checkpoint.get('sequence_length', config.model.sequence_length))
        self.hidden_size = int(checkpoint.get('hidden_size', 64))
        self.num_layers = int(checkpoint.get('num_layers', 2))
        self.dropout = float(checkpoint.get('dropout', 0.2))
        self.feature_names = checkpoint.get('feature_names')
        self.history = checkpoint.get('history', {})
        self.metadata = checkpoint.get('metadata', {})

        self.feature_scaler = self._build_scaler_from_stats(
            checkpoint['feature_scaler_mean'],
            checkpoint['feature_scaler_scale'],
        )
        self.target_scaler = self._build_scaler_from_stats(
            checkpoint['target_scaler_mean'],
            checkpoint['target_scaler_scale'],
        )

        self._init_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        logger.info(
            f"LSTM model loaded safely from {filepath} "
            f"(version={self.metadata.get('model_version')}, input_dim={self.input_dim})"
        )
