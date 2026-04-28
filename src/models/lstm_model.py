"""
LSTM model for weekly beverage sales forecasting.

Architecture: LSTM(64) → Dropout(0.2) → Dense(1)
Input is normalized with MinMaxScaler; predictions are denormalized
before being returned.  Future forecasts use recursive one-step-ahead
prediction (each prediction becomes the next step's input).
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEQ_LEN: int = 12   # weeks of lookback
EPOCHS: int = 50
BATCH_SIZE: int = 16
PATIENCE: int = 10


class LSTMModel:
    """Keras LSTM with MinMaxScaler normalization and recursive forecasting."""

    def __init__(self) -> None:
        self._model = None
        self._scaler = None
        self.seq_len: int = SEQ_LEN
        self.fitted: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_model(self) -> None:
        import tensorflow as tf
        from tensorflow.keras.layers import Dense, Dropout, LSTM
        from tensorflow.keras.models import Sequential

        tf.random.set_seed(42)

        self._model = Sequential(
            [
                LSTM(64, input_shape=(self.seq_len, 1)),
                Dropout(0.2),
                Dense(1),
            ]
        )
        self._model.compile(optimizer="adam", loss="mse")

    def _make_sequences(
        self, scaled: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Slice *scaled* into (X, y) sequences of length seq_len."""
        X, y = [], []
        for i in range(self.seq_len, len(scaled)):
            X.append(scaled[i - self.seq_len : i])
            y.append(scaled[i])
        return (
            np.array(X).reshape(-1, self.seq_len, 1),
            np.array(y),
        )

    def _fit(self, y: np.ndarray) -> None:
        """Scale, build, and train the LSTM on the provided y array."""
        from sklearn.preprocessing import MinMaxScaler
        from tensorflow.keras.callbacks import EarlyStopping

        self._scaler = MinMaxScaler()
        scaled = self._scaler.fit_transform(y.reshape(-1, 1)).flatten()

        X, y_seq = self._make_sequences(scaled)
        self._build_model()

        self._model.fit(
            X,
            y_seq,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[
                EarlyStopping(
                    patience=PATIENCE,
                    restore_best_weights=True,
                    monitor="loss",
                )
            ],
            verbose=0,
        )
        self.fitted = True

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_val_predictions(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame
    ) -> List[float]:
        """Fit on training data; predict validation using actual history sequences.

        Each val prediction uses the real (non-recursive) preceding seq_len
        values, so error does not compound and model comparison is fair.

        Args:
            train_df: Training DataFrame with [ds, y].
            val_df:   Validation DataFrame with [ds, y].

        Returns:
            List of len(val_df) predicted values.
        """
        self._fit(train_df["y"].values)

        full_y = np.concatenate([train_df["y"].values, val_df["y"].values])
        scaled_full = self._scaler.transform(full_y.reshape(-1, 1)).flatten()

        train_len = len(train_df)
        predictions: List[float] = []

        for i in range(len(val_df)):
            idx = train_len + i
            if idx < self.seq_len:
                # Not enough history yet — use zeros as padding
                seq = np.zeros(self.seq_len)
                seq[self.seq_len - idx :] = scaled_full[:idx]
            else:
                seq = scaled_full[idx - self.seq_len : idx]

            X = seq.reshape(1, self.seq_len, 1)
            pred_scaled = float(self._model.predict(X, verbose=0)[0, 0])
            pred = float(self._scaler.inverse_transform([[pred_scaled]])[0, 0])
            predictions.append(pred)

        return predictions

    def fit_and_forecast(
        self, full_df: pd.DataFrame, n_weeks: int = 8
    ) -> List[float]:
        """Fit on all data then recursively forecast *n_weeks* ahead.

        Args:
            full_df: Full state DataFrame with [ds, y].
            n_weeks: Number of future weeks to forecast.

        Returns:
            List of n_weeks forecasted values.
        """
        self._fit(full_df["y"].values)

        scaled = self._scaler.transform(
            full_df["y"].values.reshape(-1, 1)
        ).flatten()
        seq_buffer: List[float] = list(scaled[-self.seq_len :])

        predictions: List[float] = []
        for _ in range(n_weeks):
            X = np.array(seq_buffer[-self.seq_len :]).reshape(1, self.seq_len, 1)
            pred_scaled = float(self._model.predict(X, verbose=0)[0, 0])
            pred = float(self._scaler.inverse_transform([[pred_scaled]])[0, 0])
            predictions.append(pred)
            seq_buffer.append(pred_scaled)  # carry the scaled value forward

        return predictions
