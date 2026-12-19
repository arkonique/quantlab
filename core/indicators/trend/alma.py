from .._study import PriceTrend
import pandas as pd
import numpy as np


class ALMA(PriceTrend):
    """Arnaud Legoux average with normalized Gaussian weights.
    The center is offset * (window - 1), measured from the oldest bar.
    The standard deviation is window / sigma."""
    slug = "alma"
    name = "Arnaud Legoux Moving Average"

    def __init__(
        self,
        window: int = 20,
        column: str = "close",
        offset: float = 0.85,
        sigma: float = 6.0,
        min_periods: int | None = None,
    ):
        if window <= 1:
            raise ValueError("ALMA: window must be ≥ 2")
        if not (0.0 <= offset <= 1.0):
            raise ValueError("ALMA: offset must be within [0, 1]")
        if sigma <= 0:
            raise ValueError("ALMA: sigma must be > 0")

        super().__init__(window, column)
        self.offset = float(offset)
        self.sigma = float(sigma)
        self.min_periods = window if min_periods is None else int(min_periods)

        # Pre-compute normalized Gaussian weights
        n = self.window
        m = self.offset * (n - 1)
        s = n / self.sigma
        i = np.arange(n, dtype=float)
        w = np.exp(-((i - m) ** 2) / (2.0 * (s ** 2)))
        w /= w.sum()
        self._weights = w.astype(float)

    def compute(self, df: pd.DataFrame) -> pd.Series:
        from .wma import weighted
        s = df[self.column].astype(float)
        if self.min_periods == self.window:
            alma = weighted(s, self._weights)
        else:
            alma = s.rolling(self.window, min_periods=self.min_periods).apply(
                np.dot, args=(self._weights,), raw=True)
        alma.name = f"ALMA({self.window},{self.offset},{self.sigma})"
        return alma
