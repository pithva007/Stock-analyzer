"""
LSTM Fusion Model
Combines price time series with sentiment/text embeddings
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List
import logging
from pathlib import Path
import pickle

logger = logging.getLogger(__name__)

# Check if PyTorch is available
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. Install with: pip install torch")

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config


if TORCH_AVAILABLE:
    class StockSequenceDataset(Dataset):
        """PyTorch Dataset for stock sequences"""
        
        def __init__(self, X: np.ndarray, y: np.ndarray):
            """
            Args:
                X: Array of shape (n_samples, sequence_length, n_features)
                y: Array of shape (n_samples,)
            """
            self.X = torch.FloatTensor(X)
            self.y = torch.FloatTensor(y)
        
        def __len__(self):
            return len(self.X)
        
        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]
    
    
    class LSTMFusionModel(nn.Module):
        """
        LSTM model with multimodal fusion.
        Combines price features with sentiment/embedding features.
        """
        
        def __init__(self, input_dim: int, hidden_size: int = 128,
                     num_layers: int = 2, dropout: float = 0.2):
            """
            Args:
                input_dim: Number of input features per timestep
                hidden_size: LSTM hidden size
                num_layers: Number of LSTM layers
                dropout: Dropout probability
            """
            super(LSTMFusionModel, self).__init__()
            
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            
            # LSTM layers
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0
            )
            
            # Fully connected layers
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1)
            )
        
        def forward(self, x):
            """
            Forward pass.
            
            Args:
                x: Input tensor of shape (batch_size, sequence_length, input_dim)
            
            Returns:
                Output tensor of shape (batch_size, 1)
            """
            # LSTM forward
            lstm_out, _ = self.lstm(x)
            
            # Use the last timestep output
            last_output = lstm_out[:, -1, :]
            
            # Fully connected layers
            out = self.fc(last_output)
            
            return out


class LSTMPredictor:
    """
    Wrapper class for LSTM training and prediction.
    """
    
    def __init__(self, input_dim: int = None, **lstm_params):
        """
        Args:
            input_dim: Number of input features
            **lstm_params: LSTM parameters (overrides config)
        """
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not installed, LSTM will not work")
            self.model = None
            return
        
        # Merge config params with custom params
        params = {**config.model.lstm_params, **lstm_params}
        
        self.input_dim = input_dim
        self.hidden_size = params.get('hidden_size', 128)
        self.num_layers = params.get('num_layers', 2)
        self.dropout = params.get('dropout', 0.2)
        self.batch_size = params.get('batch_size', 32)
        self.learning_rate = params.get('learning_rate', 1e-3)
        self.weight_decay = params.get('weight_decay', 1e-5)
        self.max_epochs = params.get('max_epochs', 100)
        self.patience = params.get('patience', 15)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self.model = None
        self.feature_scaler = None
        self.target_scaler = None
        self.history = {'train_loss': [], 'val_loss': []}
    
    def _init_model(self):
        """Initialize the LSTM model"""
        if not TORCH_AVAILABLE:
            return
        
        self.model = LSTMFusionModel(
            input_dim=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(self.device)
        
        logger.info(f"LSTM Model initialized: {self.input_dim} features → {self.hidden_size} hidden")
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train the LSTM model.
        
        Args:
            X_train: Training sequences (n_samples, seq_len, n_features)
            y_train: Training targets (n_samples,)
            X_val: Validation sequences
            y_val: Validation targets
        
        Returns:
            Training history dictionary
        """
        if not TORCH_AVAILABLE:
            logger.error("Cannot train: PyTorch not available")
            return {}
        
        # Set input_dim if not already set
        if self.input_dim is None:
            self.input_dim = X_train.shape[2]
        
        # Initialize model
        self._init_model()
        
        # Create datasets
        train_dataset = StockSequenceDataset(X_train, y_train)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = StockSequenceDataset(X_val, y_val)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False
            )
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        logger.info(f"Starting training for up to {self.max_epochs} epochs...")
        
        for epoch in range(self.max_epochs):
            # Training phase
            self.model.train()
            train_losses = []
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device).unsqueeze(1)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                
                train_losses.append(loss.item())
            
            avg_train_loss = np.mean(train_losses)
            self.history['train_loss'].append(avg_train_loss)
            
            # Validation phase
            if val_loader is not None:
                self.model.eval()
                val_losses = []
                
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device)
                        batch_y = batch_y.to(self.device).unsqueeze(1)
                        
                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)
                        
                        val_losses.append(loss.item())
                
                avg_val_loss = np.mean(val_losses)
                self.history['val_loss'].append(avg_val_loss)
                
                # Learning rate scheduling
                scheduler.step(avg_val_loss)
                
                # Early stopping
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    # Save best model
                    self.best_model_state = self.model.state_dict()
                else:
                    patience_counter += 1
                
                # Log progress
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    logger.info(f"Epoch {epoch+1}/{self.max_epochs}: "
                              f"Train Loss={avg_train_loss:.6f}, "
                              f"Val Loss={avg_val_loss:.6f}")
                
                # Early stopping check
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    # Restore best model
                    self.model.load_state_dict(self.best_model_state)
                    break
            else:
                # No validation set
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    logger.info(f"Epoch {epoch+1}/{self.max_epochs}: "
                              f"Train Loss={avg_train_loss:.6f}")
        
        logger.info("Training complete!")
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input sequences (n_samples, seq_len, n_features)
        
        Returns:
            Predictions array
        """
        if not TORCH_AVAILABLE or self.model is None:
            logger.error("Model not available")
            return np.zeros(len(X))
        
        self.model.eval()
        
        dataset = StockSequenceDataset(X, np.zeros(len(X)))  # Dummy y
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        predictions = []
        
        with torch.no_grad():
            for batch_X, _ in loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                predictions.append(outputs.cpu().numpy())
        
        predictions = np.vstack(predictions).squeeze()
        
        return predictions
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Evaluate model performance.
        
        Args:
            X: Input sequences
            y: True targets
        
        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X)
        
        # Metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        # Directional accuracy
        direction_correct = (np.sign(y) == np.sign(y_pred)).sum()
        direction_accuracy = direction_correct / len(y)
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'directional_accuracy': direction_accuracy,
            'samples': len(y)
        }
        
        logger.info(f"Evaluation: RMSE={rmse:.6f}, DirectionalAcc={direction_accuracy:.4f}")
        
        return metrics
    
    def save(self, filepath: Optional[Path] = None):
        """Save model to disk"""
        if self.model is None:
            logger.error("No model to save")
            return
        
        if filepath is None:
            filepath = config.model.checkpoint_dir / "lstm_fusion.pt"
        
        try:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'input_dim': self.input_dim,
                'hidden_size': self.hidden_size,
                'num_layers': self.num_layers,
                'dropout': self.dropout,
                'history': self.history
            }, filepath)
            
            logger.info(f"Model saved to {filepath}")
        
        except Exception as e:
            logger.error(f"Error saving model: {e}")
    
    def load(self, filepath: Path):
        """Load model from disk"""
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available")
            return
        
        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            
            self.input_dim = checkpoint['input_dim']
            self.hidden_size = checkpoint.get('hidden_size', 128)
            self.num_layers = checkpoint.get('num_layers', 2)
            self.dropout = checkpoint.get('dropout', 0.2)
            self.history = checkpoint.get('history', {})
            
            # Initialize and load model
            self._init_model()
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            logger.info(f"Model loaded from {filepath}")
        
        except Exception as e:
            logger.error(f"Error loading model: {e}")
