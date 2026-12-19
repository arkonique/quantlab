from .pev import PEV


class PEB(PEV):
    """Symmetric percentage bands. The close method always uses the close field."""
    slug = "peb"
    name = "Percentage Bands"

    def __init__(self, window: int = 20, column: str = "close", method: str = "sma",
                 percent: float = 0.02, min_periods: int | None = None, adjust: bool = False):
        super().__init__(window, column, method, percent, min_periods=min_periods, adjust=adjust)
        self.percent = float(percent)

    def required_columns(self):
        return ["close" if self.method == "close" else self.column]

    def compute(self, df):
        return self._bands(df[self.required_columns()[0]], self.percent, self.percent)
