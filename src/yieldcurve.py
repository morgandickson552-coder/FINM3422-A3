import numpy as np
import matplotlib.pyplot as plt


class YieldCurve:
    """
    Represents a term structure of zero rates and provides discount factors
    for valuation.

    Parameters
    ----------
    maturities : array-like
        Maturities in years, e.g. [0.25, 0.5, 1, 2, 5, 10].

    zero_rates : array-like
        Annualised zero rates as decimals, e.g. 0.045.

    compounding : str
        "continuous" or "annual".
    """

    def __init__(self, maturities, zero_rates, compounding="continuous"):
        self.maturities = np.array(maturities, dtype=float)
        self.zero_rates = np.array(zero_rates, dtype=float)
        self.compounding = compounding

        if len(self.maturities) != len(self.zero_rates):
            raise ValueError("Maturities and zero rates must have the same length.")

        if len(self.maturities) == 0:
            raise ValueError("Yield curve cannot be empty.")

        if np.any(np.isnan(self.maturities)) or np.any(np.isnan(self.zero_rates)):
            raise ValueError("Maturities and zero rates cannot contain NaN values.")

        if np.any(self.maturities < 0):
            raise ValueError("Maturities cannot be negative.")

        if self.compounding not in ["continuous", "annual"]:
            raise ValueError("Unsupported compounding type. Use 'continuous' or 'annual'.")

        order = np.argsort(self.maturities)

        self.maturities = self.maturities[order]
        self.zero_rates = self.zero_rates[order]

    def get_zero_rate(self, T):
        """
        Return the interpolated zero rate for maturity T.

        Parameters
        ----------
        T : float
            Maturity in years.

        Returns
        -------
        float
            Interpolated zero rate as a decimal.
        """
        T = float(T)

        if T < 0:
            raise ValueError("Maturity T cannot be negative.")

        return float(np.interp(T, self.maturities, self.zero_rates))

    def get_discount_factor(self, T):
        """
        Return the discount factor D(T) using the yield curve.

        Parameters
        ----------
        T : float
            Maturity in years.

        Returns
        -------
        float
            Discount factor.
        """
        T = float(T)

        if T < 0:
            raise ValueError("Maturity T cannot be negative.")

        z = self.get_zero_rate(T)

        if self.compounding == "continuous":
            return float(np.exp(-z * T))

        if self.compounding == "annual":
            return float(1.0 / (1.0 + z) ** T)

        raise ValueError("Unsupported compounding type.")

    def plot(self, max_maturity=None):
        """
        Plot the zero-rate curve.

        Parameters
        ----------
        max_maturity : float, optional
            Maximum maturity to display. If None, uses observed maturities.
        """
        if max_maturity is None:
            T_grid = self.maturities
        else:
            T_grid = np.linspace(self.maturities.min(), max_maturity, 100)

        Z_grid = [self.get_zero_rate(T) for T in T_grid]

        plt.figure(figsize=(8, 5))
        plt.plot(T_grid, Z_grid, linewidth=2)
        plt.xlabel("Maturity (years)")
        plt.ylabel("Zero rate")
        plt.title("Yield Curve")
        plt.grid(True)
        plt.tight_layout()
        plt.show()


class ShiftedYieldCurve(YieldCurve):
    """
    A YieldCurve with a flat parallel shift applied to all zero rates.

    Used for:
    - numerical rho calculations
    - interest-rate scenario analysis
    """

    def __init__(self, yield_curve, shift):
        super().__init__(
            maturities=yield_curve.maturities,
            zero_rates=yield_curve.zero_rates + shift,
            compounding=yield_curve.compounding
        )