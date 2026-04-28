"""
SARIMA model using pmdarima's auto_arima for automatic (p,d,q)(P,D,Q) selection.
Yearly seasonality is captured with m=52 (weekly data).
"""

import logging
from typing import List

from typing import Optional

import numpy as np
import pandas as pd
import pmdarima as pm

logger = logging.getLogger(__name__)


class ARIMAModel:
    """Auto-ARIMA / SARIMA wrapper with seasonal period m=52."""

    def __init__(self) -> None:
        self._model: Optional[pm.ARIMA] = None
        self.fitted: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit(self, y: np.ndarray) -> None:
        """Fit auto_arima on a 1-D array of weekly sales values."""
        self._model = pm.auto_arima(
            y,
            seasonal=True,
            m=52,
            stepwise=True,
            information_criterion="aic",
            max_p=2,
            max_q=2,
            max_P=1,
            max_Q=1,
            max_d=2,
            max_D=1,
            suppress_warnings=True,
            error_action="ignore",
            random_state=42,
            n_jobs=1,
        )
        self.fitted = True
        logger.debug(f"ARIMA order: {self._model.order}  seasonal: {self._model.seasonal_order}")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_val_predictions(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame
    ) -> List[float]:
        """Fit on *train_df* and predict the validation period.

        Args:
            train_df: DataFrame with column [y] — training portion.
            val_df:   DataFrame with column [y] — validation portion (not used for fitting).

        Returns:
            List of len(val_df) predicted values.
        """
        self._fit(train_df["y"].values)
        return self._model.predict(n_periods=len(val_df)).tolist()

    def fit_and_forecast(
        self, full_df: pd.DataFrame, n_weeks: int = 8
    ) -> List[float]:
        """Fit on all available data and forecast *n_weeks* ahead.

        Args:
            full_df: Full state DataFrame with column [y].
            n_weeks: Number of future weekly periods to predict.

        Returns:
            List of n_weeks forecasted values.
        """
        self._fit(full_df["y"].values)
        return self._model.predict(n_periods=n_weeks).tolist()
