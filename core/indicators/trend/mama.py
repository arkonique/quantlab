from ..base import Indicator, IndicatorType
import pandas as pd
import numpy as np


class MAMA(Indicator):
    """
    MESA Adaptive Moving Average (MAMA) — John Ehlers, with companion FAMA.

    Outputs:
        - MAMA: fast, adaptive MA
        - FAMA: following/confirming MA (slower than MAMA)

    Parameters:
        fastlimit (float): upper bound on adaptivity (typ. 0.5)
        slowlimit (float): lower bound on adaptivity (typ. 0.05)
        column (str): input price column (e.g., 'close')
        min_periods (int|None): minimum bars before emitting values (default ~ 10)

    Notes:
        - Implements Ehlers' Hilbert-transform method to estimate the dominant cycle
          and adapt the smoothing coefficient each bar.
        - Returns a DataFrame with columns ["MAMA(n/a)", "FAMA(n/a)"] aligned to df.index.
        - For plotting systems that expect a Series, select one column (e.g., df["MAMA(...)"]).
    """
    category = "trend"
    slug = "mama"           # 4-char slug, as requested
    name = "MESA Adaptive Moving Average"
    indicator_type = IndicatorType.LINE  # plotted as lines
    plot_row = 0  # typically plotted on price chart

    def __init__(
        self,
        fastlimit: float = 0.5,
        slowlimit: float = 0.05,
        column: str = "close",
        min_periods: int | None = 10,
    ):
        if not (0 < slowlimit < fastlimit < 1):
            raise ValueError("Require 0 < slowlimit < fastlimit < 1 (e.g., 0.05 < 0.5).")
        self.fastlimit = float(fastlimit)
        self.slowlimit = float(slowlimit)
        self.column = column
        self.min_periods = int(min_periods) if min_periods is not None else None

    def required_columns(self):
        return [self.column]

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        price = df[self.column].astype(float).to_numpy()
        n = len(price)

        # Only the filter inputs need lag histories. The discriminator uses the
        # previous sample, so its state is scalar even for long price histories.
        from math import isfinite
        price = price.tolist()
        smooth, detrender, i1, q1, mama, fama = ([0.0]*n for _ in range(6))
        period, phase = 10.0, 0.0
        i2 = q2 = real = imag = 0.0

        def hilbert(s, t, scale):
            if t < 6:
                return 0.0
            return (0.0962*s[t] + 0.5769*s[t-2] - 0.5769*s[t-4] - 0.0962*s[t-6]) * scale

        for t, p in enumerate(price):
            smooth[t] = p if t < 3 else (p + 2*price[t-1] + 2*price[t-2] + price[t-3])/6
            scale = 0.075*period + 0.54
            detrender[t] = hilbert(smooth, t, scale)
            i1[t] = detrender[t-3] if t >= 3 else 0.0
            q1[t] = hilbert(detrender, t, scale)
            prev_i, prev_q = i2, q2
            i2 = 0.2*(i1[t] - (q1[t-3] if t >= 3 else 0.0)) + 0.8*prev_i
            q2 = 0.2*(q1[t] + (i1[t-3] if t >= 3 else 0.0)) + 0.8*prev_q
            real = 0.2*(i2*prev_i + q2*prev_q) + 0.8*(real if isfinite(real) else 0.0)
            imag = 0.2*(i2*prev_q - q2*prev_i) + 0.8*(imag if isfinite(imag) else 0.0)
            if real and imag:
                estimate = 2*np.pi / np.arctan2(imag, real)
                period = float(0.2*min(max(estimate, 6.), 50.) + 0.8*period)
                period = min(max(period, 6.), 50.)

            previous = phase
            phase = float(np.degrees(np.arctan2(q1[t], i1[t]))) if i1[t] or q1[t] else 0.0
            delta = min(max(previous-phase, 1.), 50.)
            alpha = max(self.fastlimit/delta, self.slowlimit) if isfinite(delta) else self.slowlimit
            mama[t] = alpha*p + (1-alpha)*mama[t-1] if t else p
            fama[t] = 0.5*alpha*mama[t] + (1-0.5*alpha)*fama[t-1] if t else p

        result = pd.DataFrame({"MAMA":mama,"FAMA":fama}, index=df.index, dtype=float)
        if self.min_periods and self.min_periods > 1:
            result.iloc[:self.min_periods-1] = np.nan
        return result
