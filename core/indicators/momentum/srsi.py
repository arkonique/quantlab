from .sto import STO
from .rsi import RSI
import pandas as pd


class SRSI(STO):
    """Stochastic oscillator on Wilder RSI, with a combined RSI and K warmup."""
    slug = "srsi"
    name = "Stochastic RSI"

    def __init__(self, rsi_window: int = 14, k_window: int = 14, k_smooth: int = 3,
                 d_window: int = 3, method: str = "sma", column: str = "close",
                 min_periods: int | None = None, adjust: bool = False):
        if min(rsi_window,k_window,k_smooth,d_window) <= 0:
            raise ValueError("All windows must be > 0")
        self.column = column
        self.rsi_window = int(rsi_window)
        if min_periods is None:
            min_periods = max(self.rsi_window+int(k_window),int(k_smooth),int(d_window))
        super().__init__(k_window,k_smooth,d_window,method,min_periods=min_periods,adjust=adjust)

    def required_columns(self):
        return [self.column]

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        rsi = RSI(self.rsi_window, self.column).compute(df)
        return self._oscillator(rsi,rsi,rsi,df[self.column].astype(float))
