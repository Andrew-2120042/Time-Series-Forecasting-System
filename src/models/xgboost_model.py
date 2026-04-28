"""
XGBoost regressor trained on lag / rolling / calendar features.

Validation predictions use real feature values (no recursion) so model
comparison is fair.  Future forecasts use recursive one-step-ahead
prediction to avoid needing unknown future lags.
"""

import logging
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from src.feature_engineering import (
    FEATURE_COLS,
    build_future_feature_row,
    create_features,
)

logger = logging.getLogger(__name__)


class XGBoostModel:
    """XGBoost with feature engineering and recursive future forecasting."""

    def __init__(self) -> None:
        self._model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        self.fitted: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit_features(self, feature_df: pd.DataFrame) -> None:
        """Fit the XGBRegressor on a feature DataFrame.

        Uses TimeSeriesSplit to validate training structure; the final
        model is fitted on the entire feature_df.
        """
        X = feature_df[FEATURE_COLS]
        y = feature_df["y"]

        tscv = TimeSeriesSplit(n_splits=3)
        cv_maes = []
        for tr_idx, va_idx in tscv.split(X):
            self._model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            preds = self._model.predict(X.iloc[va_idx])
            cv_maes.append(float(np.mean(np.abs(y.iloc[va_idx].values - preds))))

        logger.debug(f"XGBoost CV MAEs: {[f'{m:.0f}' for m in cv_maes]}")

        # Final fit on all provided training data
        self._model.fit(X, y)
        self.fitted = True

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_val_predictions(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame
    ) -> List[float]:
        """Fit on training features; predict validation using real lag values.

        Features are built on the combined (train + val) series so that
        the lag and rolling columns for the val window have correct history.
        Fitting uses only the training portion.

        Args:
            train_df: Training DataFrame with [ds, y].
            val_df:   Validation DataFrame with [ds, y].

        Returns:
            List of len(val_df) predicted values.
        """
        full = pd.concat([train_df, val_df]).reset_index(drop=True)
        all_features = create_features(full)

        train_end = train_df["ds"].max()
        train_feat = all_features[all_features["ds"] <= train_end]
        val_feat = all_features[all_features["ds"] > train_end]

        self._fit_features(train_feat)
        return self._model.predict(val_feat[FEATURE_COLS]).tolist()

    def fit_and_forecast(
        self, full_df: pd.DataFrame, n_weeks: int = 8
    ) -> List[float]:
        """Fit on all data then recursively forecast *n_weeks* ahead.

        Each step: predict t+1, append to history, use as lag for t+2.

        Args:
            full_df: Full state DataFrame with [ds, y].
            n_weeks: Number of future weeks to forecast.

        Returns:
            List of n_weeks forecasted values.
        """
        all_features = create_features(full_df)
        self._fit_features(all_features)

        history_y: List[float] = full_df["y"].tolist()
        last_date: pd.Timestamp = full_df["ds"].max()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1), periods=n_weeks, freq="W"
        )

        predictions: List[float] = []
        for fdate in future_dates:
            row = build_future_feature_row(history_y, fdate)
            pred = float(self._model.predict(row[FEATURE_COLS])[0])
            predictions.append(pred)
            history_y.append(pred)

        return predictions
