from ..base import Indicator, IndicatorType
import pandas as pd
import numpy as np


class PIV(Indicator):
    """
    Pivot Points (session-based levels)

    Supported methods:
      - 'classic'   : PP=(H+L+C)/3; R1=2PP-L; S1=2PP-H; R2=PP+(H-L); S2=PP-(H-L);
                      R3=H+2(PP-L); S3=L-2(H-PP)
      - 'fibonacci' : PP=(H+L+C)/3; Rk=PP+Fib_k*(H-L); Sk=PP-Fib_k*(H-L); k=1..3 with
                      Fib = [0.382, 0.618, 1.000]
      - 'woodie'    : PP=(H+L+2O)/4; then R/S like classic
      - 'camarilla' : R1=C+1.1*(H-L)/12; R2=C+1.1*(H-L)/6; R3=C+1.1*(H-L)/4; R4=C+1.1*(H-L)/2
                      S levels symmetrical (C minus ...)
      - 'demark'    : X = (H + L + 2*C) if C==O else (2*H + L + C) if C>O else (H + 2*L + C)
                      PP = X/4; R1 = X/2 - L; S1 = X/2 - H

    Behavior:
      - Levels for each bar are computed from the PREVIOUS period’s H/L/C(/O),
        where the period is defined by `freq` (e.g., daily pivots on intraday data).
      - Returns a DataFrame with columns:
          'pp','r1','r2','r3','r4','s1','s2','s3','s4'
        (some may be NaN depending on method).
    """
    category = "price"
    slug = "piv"
    name = "Pivot Points"
    indicator_type = IndicatorType.LEVELS  # horizontal levels/zones
    plot_row = 0  # typically plotted on price chart

    def __init__(
        self,
        method: str = "classic",
        freq: str = "W",             # pandas offset alias: 'D','W','M', etc.
        high_col: str = "high",
        low_col: str = "low",
        close_col: str = "close",
        open_col: str = "open",
        min_periods: int | None = None,
    ):
        self.method = method.lower()
        if self.method not in {"classic", "fibonacci", "woodie", "camarilla", "demark"}:
            raise ValueError("PIV: method must be one of {'classic','fibonacci','woodie','camarilla','demark'}.")
        self.freq = freq
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.open_col = open_col
        self.min_periods = min_periods

    def required_columns(self):
        cols = [self.high_col, self.low_col, self.close_col]
        if self.method in {"woodie", "demark"} and self.open_col not in cols:
            cols.append(self.open_col)
        return cols

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        periods = df.index.to_period(self.freq)
        groups = df[list(dict.fromkeys(self.required_columns()[:3]))].astype(float).groupby(periods)
        high = groups[self.high_col].max()
        low = groups[self.low_col].min()
        close = groups[self.close_col].last()
        opening = close
        if self.method in ("woodie", "demark") and self.open_col in df:
            opening = df[self.open_col].astype(float).groupby(periods).first().fillna(close)

        h, l, c, o = (s.to_numpy() for s in (high, low, close, opening))
        levels = dict.fromkeys("pp r1 r2 r3 r4 s1 s2 s3 s4".split(), np.nan)
        span = h-l
        pp = (h+l+c)/3
        if self.method in ("classic","woodie"):
            if self.method == "woodie":
                pp = (h+l+2*o)/4
            levels.update(pp=pp, r1=2*pp-l, s1=2*pp-h, r2=pp+span, s2=pp-span,
                          r3=h+2*(pp-l), s3=l-2*(h-pp))
        elif self.method == "demark":
            x = np.where(c<o, h+2*l+c, np.where(c>o, 2*h+l+c, h+l+2*c))
            levels.update(pp=x/4, r1=x/2-l, s1=x/2-h)
        else:
            if self.method == "camarilla":
                pp = c
                widths = [1.1*span/n for n in (12,6,4,2)]
            else:
                widths = [factor*span for factor in (.382,.618,1.)]
            levels["pp"] = pp
            for k,width in enumerate(widths,1):
                levels[f"r{k}"],levels[f"s{k}"] = pp+width,pp-width

        # Shift once per session, then broadcast to bars in the following session.
        result = pd.DataFrame(levels,index=high.index).shift().reindex(periods)
        result.index = df.index
        if self.min_periods and self.min_periods > 1:
            result.iloc[:self.min_periods-1] = np.nan
        return result
