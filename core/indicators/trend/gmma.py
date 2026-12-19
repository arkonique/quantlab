from .._study import PriceTrend
from ..base import smooth
import pandas as pd


class GMMA(PriceTrend):
    """Daryl Guppy's short (s) and long (l) EMA groups.
    Each line starts after its own window. Setting min_periods also
    masks all lines until that many prices have been observed."""
    slug = "gmma"
    name = "Guppy Multiple Moving Average"

    def __init__(
        self,
        column: str = "close",
        short_windows: list[int] | None = None,
        long_windows: list[int] | None = None,
        adjust: bool = False,
        min_periods: int | None = None,
    ):
        self.column = column
        self.short_windows = short_windows or [3, 5, 8, 10, 12, 15]
        self.long_windows = long_windows or [30, 35, 40, 45, 50, 60]
        self.adjust = bool(adjust)
        self.min_periods = min_periods  # global mask; per-line windows still apply

        # Basic validation
        for w in self.short_windows + self.long_windows:
            if w <= 0:
                raise ValueError("All GMMA windows must be > 0")

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        s = df[self.column].astype(float)
        columns = {f"{prefix}{n}":smooth(s,n,"ema",self.adjust)
                   for prefix,windows in (("s",self.short_windows),("l",self.long_windows))
                   for n in windows}
        out = pd.DataFrame(columns,index=df.index)
        if self.min_periods and self.min_periods > 0:
            out = out.where(s.notna().cumsum() >= int(self.min_periods))
        return out
