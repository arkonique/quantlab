from ..base import IndicatorType
from .macd import MACD
import pandas as pd


class MACH(MACD):
    """Histogram of the MACD line minus its signal, with the same warmup."""
    slug = "mach"
    name = "MACD Histogram"
    indicator_type = IndicatorType.HISTOGRAM

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        lines = super().compute(df)
        return (lines.macd - lines.signal).to_frame("hist")
