from ..base import Indicator, IndicatorType, smooth
import pandas as pd


class PEV(Indicator):
    """
    Price Envelope (PEV)

    Classic moving-average envelope:
        mid   = SMA/EMA(column, window)
        upper = mid * (1 + up_pct)
        lower = mid * (1 - dn_pct)

    Notes:
    - Use symmetric `percent` OR asymmetric `up_percent` / `down_percent`.
    - If `method='close'`, the mid is the raw price (no smoothing).
    """
    category = "price"
    slug = "pev"
    name = "Price Envelope"
    indicator_type = IndicatorType.BANDS
    plot_row = 0  # typically plotted on price chart

    def __init__(
        self,
        window: int = 20,
        column: str = "close",
        method: str = "sma",          # 'sma' | 'ema' | 'close'
        percent: float | None = 0.02, # 2% symmetric default
        up_percent: float | None = None,
        down_percent: float | None = None,
        min_periods: int | None = None,
        adjust: bool = False,         # for EMA
    ):
        self.window = int(window)
        self.column = column
        self.method = method.lower()
        if self.method not in {"sma", "ema", "close"}:
            raise ValueError(self.slug.upper()+": method must be one of {'sma','ema','close'}.")

        # Resolve symmetric/asymmetric percentages
        if up_percent is None and down_percent is None:
            if percent is None:
                raise ValueError("Provide either percent or up/down_percent.")
            up_percent = down_percent = float(percent)
        self.up_percent = float(up_percent if up_percent is not None else percent)
        self.down_percent = float(down_percent if down_percent is not None else percent)

        self.adjust = bool(adjust)
        default_mp = self.window if self.method in {"sma", "ema"} else 1
        self.min_periods = default_mp if min_periods is None else int(min_periods)

    def required_columns(self):
        return [self.column]

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._bands(df[self.column], self.up_percent, self.down_percent)

    def _bands(self, series, up, down):
        s = series.astype(float)
        mid = smooth(s, self.window, self.method, self.adjust, self.min_periods or self.window)
        if self.min_periods > 0:
            mid = mid.where(s.notna().cumsum() >= self.min_periods)
        return pd.DataFrame({"mid":mid,"upper":mid*(1+up),"lower":mid*(1-down)}, index=s.index)
