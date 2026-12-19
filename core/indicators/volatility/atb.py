from .kel import KEL


class ATB(KEL):
    """ATR bands use the Keltner calculation with an SMA center by default."""
    slug = "atb"
    name = "ATR Bands"

    def __init__(self, window: int = 20, atr_window: int = 14, mult: float = 2.0,
                 column: str = "close", method: str = "sma", high_col: str = "high",
                 low_col: str = "low", close_col: str = "close", min_periods: int | None = None,
                 adjust: bool = False, ddof: int = 0):
        super().__init__(window, atr_window, mult, column, method, high_col, low_col,
                         close_col, min_periods, adjust)
        self.ddof = int(ddof)
