from ..base import Indicator, IndicatorType
import pandas as pd
import numpy as np


class PHL(Indicator):
    """
    Pivot High / Pivot Low (swing points)

    A Pivot High at index i occurs when:
        high[i] is strictly greater than highs of the preceding `left` bars
        AND strictly greater than highs of the following `right` bars.

    Pivot Low analogously with lows and strict less-than.

    Outputs:
        DataFrame with columns:
          - 'ph' : pivot-high value at pivot bars, NaN elsewhere
          - 'pl' : pivot-low  value at pivot bars, NaN elsewhere
    """
    category = "price"
    slug = "phl"
    name = "Pivot High-Low"
    indicator_type = IndicatorType.MARKERS  # discrete swing markers
    plot_row = 0  # typically plotted on price chart

    def __init__(
        self,
        left: int = 2,
        right: int = 2,
        high_col: str = "high",
        low_col: str = "low",
        min_periods: int | None = None,
    ):
        if left < 1 or right < 1:
            raise ValueError("PHL: 'left' and 'right' must be >= 1.")
        self.left = int(left)
        self.right = int(right)
        self.high_col = high_col
        self.low_col = low_col
        # by default, emit after we have enough bars to evaluate a full window
        default_mp = left + right + 1
        self.min_periods = default_mp if min_periods is None else int(min_periods)

    def required_columns(self):
        return [self.high_col, self.low_col]

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        left, right = self.left, self.right
        def pivots(series, compare, extreme):
            values = series.to_numpy(dtype=float, na_value=np.nan)
            out = np.full(len(values), np.nan)
            if len(values) <= left + right:
                return out
            centers = values[left:-right]
            if max(left, right) <= 16:
                valid = np.ones(len(centers), dtype=bool)
                for i in range(left + right + 1):
                    if i != left:
                        valid &= compare(centers, values[i:i+len(centers)])
            else:
                roll = pd.Series(values)
                before = extreme(roll.rolling(left)).to_numpy()[left-1:-right-1]
                after = extreme(roll.rolling(right)).to_numpy()[left+right:]
                valid = compare(centers, before) & compare(centers, after)
            np.copyto(out[left:-right], centers, where=valid)
            return out

        high, low = df[self.high_col], df[self.low_col]
        ph = pivots(high, np.greater, lambda r: r.max())
        pl = pivots(low, np.less, lambda r: r.min())
        if self.min_periods > 0:
            early = np.cumsum(high.notna().to_numpy()) < self.min_periods
            ph[early] = pl[early] = np.nan
        return pd.DataFrame({"high": ph, "low": pl}, index=df.index)
