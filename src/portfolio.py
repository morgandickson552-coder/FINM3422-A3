import numpy as np
import pandas as pd
from scipy.stats import norm


class EquityPosition:
    """
    Simple equity object for the portfolio layer.
    """

    def __init__(self, ticker, spot):
        self.ticker = ticker
        self.spot = float(spot)

        if self.spot <= 0:
            raise ValueError("Equity spot price must be positive.")

    def price(self):
        return self.spot

    def delta(self):
        return 1.0

    def gamma(self):
        return 0.0

    def vega(self):
        return 0.0

    def rho(self):
        return 0.0


class Portfolio:
    """
    Portfolio class for A3.

    This class:
    - stores positions
    - computes total portfolio value
    - computes total delta, gamma, vega, and rho
    - computes historical and parametric VaR
    - creates a position-level risk table

    Scenario analysis is intentionally kept in the notebook.
    """

    def __init__(self):
        self.positions = []

    def add_position(self, instrument, quantity, label=None):
        """
        Add an instrument position to the portfolio.
        """
        self.positions.append({
            "instrument": instrument,
            "quantity": float(quantity),
            "label": label
        })

    def value(self):
        """
        Compute total portfolio value.
        """
        total_value = 0.0

        for position in self.positions:
            instrument = position["instrument"]
            quantity = position["quantity"]

            total_value += quantity * instrument.price()

        return float(total_value)

    def delta(self):
        """
        Compute total portfolio delta.

        Note
        ----
        For a multi-underlying portfolio, position-level delta is often more
        informative than a single aggregate delta because each instrument may
        reference a different underlying equity.
        """
        total_delta = 0.0

        for position in self.positions:
            instrument = position["instrument"]
            quantity = position["quantity"]

            total_delta += quantity * instrument.delta()

        return float(total_delta)

    def gamma(self):
        """
        Compute total portfolio gamma.
        """
        total_gamma = 0.0

        for position in self.positions:
            instrument = position["instrument"]
            quantity = position["quantity"]

            if hasattr(instrument, "gamma"):
                total_gamma += quantity * instrument.gamma()

        return float(total_gamma)

    def vega(self):
        """
        Compute total portfolio vega.
        """
        total_vega = 0.0

        for position in self.positions:
            instrument = position["instrument"]
            quantity = position["quantity"]

            if hasattr(instrument, "vega"):
                total_vega += quantity * instrument.vega()

        return float(total_vega)

    def rho(self):
        """
        Compute total portfolio rho.
        """
        total_rho = 0.0

        for position in self.positions:
            instrument = position["instrument"]
            quantity = position["quantity"]

            if hasattr(instrument, "rho"):
                total_rho += quantity * instrument.rho()

        return float(total_rho)

    def position_table(self):
        """
        Return a table showing each position's contribution to value,
        delta, gamma, vega, and rho.
        """
        rows = []

        for position in self.positions:
            instrument = position["instrument"]
            quantity = position["quantity"]

            if position["label"] is not None:
                name = position["label"]
            elif hasattr(instrument, "ticker"):
                name = instrument.ticker
            else:
                name = instrument.__class__.__name__

            unit_value = instrument.price()
            unit_delta = instrument.delta()
            unit_gamma = instrument.gamma() if hasattr(instrument, "gamma") else 0.0
            unit_vega = instrument.vega() if hasattr(instrument, "vega") else 0.0
            unit_rho = instrument.rho() if hasattr(instrument, "rho") else 0.0

            rows.append({
                "Position": name,
                "Quantity": quantity,
                "Unit Value": unit_value,
                "Position Value": quantity * unit_value,
                "Unit Delta": unit_delta,
                "Position Delta": quantity * unit_delta,
                "Unit Gamma": unit_gamma,
                "Position Gamma": quantity * unit_gamma,
                "Unit Vega": unit_vega,
                "Position Vega": quantity * unit_vega,
                "Unit Rho": unit_rho,
                "Position Rho": quantity * unit_rho,
            })

        df = pd.DataFrame(rows)

        if len(df) > 0:
            total_row = pd.DataFrame([{
                "Position": "TOTAL",
                "Quantity": np.nan,
                "Unit Value": np.nan,
                "Position Value": df["Position Value"].sum(),
                "Unit Delta": np.nan,
                "Position Delta": df["Position Delta"].sum(),
                "Unit Gamma": np.nan,
                "Position Gamma": df["Position Gamma"].sum(),
                "Unit Vega": np.nan,
                "Position Vega": df["Position Vega"].sum(),
                "Unit Rho": np.nan,
                "Position Rho": df["Position Rho"].sum(),
            }])

            df = pd.concat([df, total_row], ignore_index=True)

        return df

    def historical_var(self, returns, alpha=0.95, horizon_days=1):
        """
        Compute historical VaR.

        Parameters
        ----------
        returns : array-like
            Historical portfolio return series.
        alpha : float
            Confidence level, e.g. 0.95 or 0.99.
        horizon_days : int
            VaR horizon in days.

        Returns
        -------
        float
            Historical VaR in dollars.
        """
        returns = pd.Series(returns).dropna()

        if len(returns) == 0:
            raise ValueError("Return series is empty.")

        if not (0 < alpha < 1):
            raise ValueError("alpha must be between 0 and 1.")

        if horizon_days <= 0:
            raise ValueError("horizon_days must be positive.")

        scaled_returns = returns * np.sqrt(horizon_days)

        q = scaled_returns.quantile(1 - alpha)

        var_dollar = -q * abs(self.value())

        return float(max(var_dollar, 0.0))

    def parametric_var(self, returns, alpha=0.95, horizon_days=1):
        """
        Compute parametric VaR under a normal-return assumption.

        Parameters
        ----------
        returns : array-like
            Historical portfolio return series.
        alpha : float
            Confidence level.
        horizon_days : int
            VaR horizon in days.

        Returns
        -------
        float
            Parametric VaR in dollars.
        """
        returns = pd.Series(returns).dropna()

        if len(returns) == 0:
            raise ValueError("Return series is empty.")

        if not (0 < alpha < 1):
            raise ValueError("alpha must be between 0 and 1.")

        if horizon_days <= 0:
            raise ValueError("horizon_days must be positive.")

        z_alpha = norm.ppf(alpha)

        sigma_daily = returns.std()
        sigma_horizon = sigma_daily * np.sqrt(horizon_days)

        var_dollar = z_alpha * sigma_horizon * abs(self.value())

        return float(max(var_dollar, 0.0))