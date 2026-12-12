"""
LSTM Autoencoder for Sequential Anomaly Detection

Deep learning model for sequence-based anomaly detection.
Learns normal behavior patterns from event sequences.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class LSTMAEConfig:
    input_dim: int = 128
    hidden_dim: int = 64
    latent_dim: int = 32
    num_layers: int = 2
    dropout: float = 0.2
    sequence_length: int = 50
    batch_size: int = 256
    learning_rate: float = 0.001
    epochs: int = 50
    early_stopping_patience: int = 10
    device: str = "cpu"  # cpu or cuda
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0


class LSTMAutoencoder(nn.Module):
    """LSTM-based Autoencoder for sequence reconstruction"""

    def __init__(self, config: LSTMAEConfig):
        super().__init__()
        self.config = config
        self.input_dim = config.input_dim
        self.hidden_dim = config.hidden_dim
        self.latent_dim = config.latent_dim
        self.num_layers = config.num_layers
        self.sequence_length = config.sequence_length

        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=False
        )

        # Latent projection
        self.to_latent = nn.Linear(config.hidden_dim, config.latent_dim)

        # Decoder
        self.from_latent = nn.Linear(config.latent_dim, config.hidden_dim)

        self.decoder_lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=False
        )

        # Output projection
        self.output_proj = nn.Linear(config.hidden_dim, config.input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode sequence to latent representation"""
        # x: (batch, seq_len, input_dim)
        _, (hidden, _) = self.encoder_lstm(x)
        # Use last layer hidden state
        latent = self.to_latent(hidden[-1])  # (batch, latent_dim)
        return latent

    def decode(self, latent: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Decode latent to sequence reconstruction"""
        # latent: (batch, latent_dim)
        batch_size = latent.size(0)

        # Project to hidden
        hidden = self.from_latent(latent).unsqueeze(0).repeat(self.num_layers, 1, 1)
        cell = torch.zeros_like(hidden)

        # Initialize decoder input (zeros)
        decoder_input = torch.zeros(batch_size, seq_len, self.hidden_dim, device=latent.device)

        # Decode
        output, _ = self.decoder_lstm(decoder_input, (hidden, cell))
        reconstruction = self.output_proj(output)
        return reconstruction

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: encode -> decode"""
        latent = self.encode(x)
        reconstruction = self.decode(latent, x.size(1))
        return reconstruction, latent


class LSTMAutoencoderModel:
    """
    Wrapper for LSTM Autoencoder with training loop and anomaly detection.

    Features:
    - Configurable architecture
    - Early stopping
    - Reconstruction error as anomaly score
    - Latency tracking
    - Model persistence
    """

    def __init__(self, config: Optional[LSTMAEConfig] = None):
        self.config = config or LSTMAEConfig()
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.model: Optional[LSTMAutoencoder] = None
        self.optimizer: Optional[optim.Adam] = None
        self.criterion = nn.MSELoss()
        self.is_fitted = False
        self.training_history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        self.training_time: float = 0.0
        self.inference_times: List[float] = []
        self.threshold: float = 0.0

    def build_model(self, input_dim: int) -> LSTMAutoencoder:
        """Build model with actual input dimension"""
        config = LSTMAEConfig(
            input_dim=input_dim,
            hidden_dim=self.config.hidden_dim,
            latent_dim=self.config.latent_dim,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
            sequence_length=self.config.sequence_length,
            batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            epochs=self.config.epochs,
            early_stopping_patience=self.config.early_stopping_patience,
            device=str(self.device),
            weight_decay=self.config.weight_decay,
            gradient_clip=self.config.gradient_clip
        )
        return LSTMAutoencoder(config).to(self.device)

    def fit(
        self,
        X_sequences: np.ndarray,
        val_sequences: Optional[np.ndarray] = None,
        verbose: bool = True
    ) -> "LSTMAutoencoderModel":
        """
        Train the autoencoder on normal sequences.

        Args:
            X_sequences: (n_samples, seq_len, input_dim) - normal behavior sequences
            val_sequences: Optional validation set for early stopping
        """
        start = time.perf_counter()

        n_samples, seq_len, input_dim = X_sequences.shape
        self.config.sequence_length = seq_len
        self.config.input_dim = input_dim

        self.model = self.build_model(input_dim)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )

        # Data loaders
        train_tensor = torch.FloatTensor(X_sequences).to(self.device)
        train_dataset = TensorDataset(train_tensor)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=False
        )

        val_loader = None
        if val_sequences is not None:
            val_tensor = torch.FloatTensor(val_sequences).to(self.device)
            val_dataset = TensorDataset(val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)

        # Training loop
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.config.epochs):
            # Training
            self.model.train()
            train_losses = []

            for batch in train_loader:
                x = batch[0]
                self.optimizer.zero_grad()

                recon, _ = self.model(x)
                loss = self.criterion(recon, x)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.optimizer.step()

                train_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)
            self.training_history["train_loss"].append(avg_train_loss)

            # Validation
            val_loss = 0.0
            if val_loader is not None:
                self.model.eval()
                val_losses = []
                with torch.no_grad():
                    for batch in val_loader:
                        x = batch[0]
                        recon, _ = self.model(x)
                        loss = self.criterion(recon, x)
                        val_losses.append(loss.item())
                val_loss = np.mean(val_losses)
                self.training_history["val_loss"].append(val_loss)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best model state
                    self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self.config.early_stopping_patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch+1}")
                        break
            else:
                self.training_history["val_loss"].append(0.0)

            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.config.epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}")

        # Load best model
        if hasattr(self, "best_state"):
            self.model.load_state_dict({k: v.to(self.device) for k, v in self.best_state.items()})

        self.is_fitted = True
        self.training_time = time.perf_counter() - start

        # Compute anomaly threshold on training data (95th percentile)
        self._compute_threshold(X_sequences)

        return self

    def _compute_threshold(self, X_sequences: np.ndarray, percentile: float = 95) -> None:
        """Compute anomaly threshold from training reconstruction errors"""
        self.model.eval()
        with torch.no_grad():
            tensor = torch.FloatTensor(X_sequences).to(self.device)
            recon, _ = self.model(tensor)
            errors = torch.mean((recon - tensor) ** 2, dim=(1, 2)).cpu().numpy()
        self.threshold = float(np.percentile(errors, percentile))

    def reconstruct(self, X_sequences: np.ndarray) -> np.ndarray:
        """Get reconstructions for sequences"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        self.model.eval()
        with torch.no_grad():
            tensor = torch.FloatTensor(X_sequences).to(self.device)
            recon, _ = self.model(tensor)
        return recon.cpu().numpy()

    def anomaly_score(self, X_sequences: np.ndarray) -> np.ndarray:
        """Compute anomaly scores (reconstruction MSE per sequence)"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        self.model.eval()
        with torch.no_grad():
            tensor = torch.FloatTensor(X_sequences).to(self.device)
            recon, _ = self.model(tensor)
            # MSE per sequence
            errors = torch.mean((recon - tensor) ** 2, dim=(1, 2)).cpu().numpy()
        return errors

    def predict(self, X_sequences: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict anomaly labels (1=normal, 0=anomaly)"""
        scores = self.anomaly_score(X_sequences)
        thresh = self.threshold if threshold is None else threshold
        return (scores <= thresh).astype(int)

    def predict_with_timing(self, X_sequences: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict with latency measurement"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        self.model.eval()
        predictions = np.zeros(len(X_sequences), dtype=int)
        latencies = np.zeros(len(X_sequences), dtype=float)

        with torch.no_grad():
            for i in range(len(X_sequences)):
                start = time.perf_counter_ns()
                tensor = torch.FloatTensor(X_sequences[i:i+1]).to(self.device)
                recon, _ = self.model(tensor)
                error = torch.mean((recon - tensor) ** 2).item()
                latency_ns = time.perf_counter_ns() - start

                predictions[i] = 1 if error <= self.threshold else 0
                latencies[i] = latency_ns / 1_000_000  # ms

        self.inference_times.extend(latencies)
        return predictions, latencies

    def get_latent(self, X_sequences: np.ndarray) -> np.ndarray:
        """Extract latent representations"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        self.model.eval()
        with torch.no_grad():
            tensor = torch.FloatTensor(X_sequences).to(self.device)
            latent = self.model.encode(tensor)
        return latent.cpu().numpy()

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters and stats"""
        return {
            "model_type": "LSTMAutoencoder",
            "config": self.config.__dict__,
            "training_time_sec": self.training_time,
            "avg_inference_ms": np.mean(self.inference_times) if self.inference_times else 0,
            "threshold": self.threshold,
            "training_history": self.training_history,
            "device": str(self.device),
        }

    def save(self, path: str) -> None:
        """Save model to disk"""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted model")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "config": asdict(self.config),
            "threshold": self.threshold,
            "training_history": {key: list(map(float, values))
                                 for key, values in self.training_history.items()},
            "training_time": float(self.training_time),
            "inference_times": list(map(float, self.inference_times))
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "LSTMAutoencoderModel":
        """Load model from disk"""
        data = torch.load(path, map_location=device, weights_only=True)
        config = LSTMAEConfig(**(data["config"] | {"device": device}))
        model = cls(config=config)
        model.model = model.build_model(config.input_dim)
        model.model.load_state_dict(data["model_state"])
        model.model.to(model.device)
        model.threshold = data["threshold"]
        model.training_history = data["training_history"]
        model.training_time = data["training_time"]
        model.inference_times = data["inference_times"]
        model.is_fitted = True
        return model


def train_lstm_ae(
    X_sequences: np.ndarray,
    config: Optional[LSTMAEConfig] = None,
    val_sequences: Optional[np.ndarray] = None,
    verbose: bool = True
) -> LSTMAutoencoderModel:
    """Convenience function to train LSTM Autoencoder"""
    model = LSTMAutoencoderModel(config)
    return model.fit(X_sequences, val_sequences, verbose)