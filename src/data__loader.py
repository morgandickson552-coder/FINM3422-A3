import re
import numpy as np
import pandas as pd


# ============================================================
# Yield data loader
# ============================================================

def load_yield_data(filepath: str) -> pd.DataFrame:
    """
    Load and clean RBA F17 zero-coupon yield data.

    The raw RBA file contains metadata rows before the actual daily
    yield observations. This function removes those rows, converts the
    date index, renames maturity columns to year values, and converts
    yields from percentages to decimals.

    Parameters
    ----------
    filepath : str
        Path to the RBA zero-coupon yield CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned zero-coupon yield data.
        Index: dates
        Columns: maturities in years as floats
        Values: zero rates as decimals
    """
    df = pd.read_csv(
        filepath,
        skiprows=[0] + list(range(2, 11)),
        header=0,
        index_col=0,
        na_values=["", "n.a."],
        encoding="utf-8-sig"
    )

    # Convert index to dates and remove non-date rows.
    df.index = pd.to_datetime(df.index, dayfirst=True, errors="coerce")
    df = df[df.index.notna()].sort_index()

    # Rename RBA columns from text labels to maturity values.
    maturities = []

    for col in df.columns:
        match = re.search(r"(\d+(?:\.\d+)?)\s*yr", col, re.I)

        if match is None:
            raise ValueError(f"Could not extract maturity from column: {col}")

        maturities.append(float(match.group(1)))

    df.columns = maturities

    # RBA data is quoted in percent per annum, so convert to decimals.
    df = df.apply(pd.to_numeric, errors="coerce") / 100.0

    # Small forward-fill allowance for minor missing values.
    df = df.ffill(limit=5)

    return df


def get_latest_curve(df: pd.DataFrame, date: str = None):
    """
    Return maturities and zero rates for the latest available date,
    or for the nearest available date on or before a specified date.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned yield curve data.
    date : str, optional
        Optional date string. If supplied, the function uses data
        up to that date.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Maturities and zero rates.
    """
    if date is None:
        row = df.iloc[-1]
    else:
        date = pd.to_datetime(date)

        available = df.loc[:date]

        if available.empty:
            raise ValueError(f"No yield curve data available on or before {date.date()}.")

        row = available.iloc[-1]

    row = row.dropna()

    return np.array(row.index, dtype=float), row.values.astype(float)


# ============================================================
# Equity data loader
# ============================================================

def load_equity_prices(filepath: str, strip_suffix: bool = True) -> pd.DataFrame:
    """
    Load cached equity price data.

    Parameters
    ----------
    filepath : str
        Path to equity price CSV.
    strip_suffix : bool
        If True, removes '.AX' from ticker names.

    Returns
    -------
    pd.DataFrame
        Equity prices indexed by date.
    """
    prices = pd.read_csv(filepath, parse_dates=["Date"])
    prices = prices.set_index("Date").sort_index()

    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna(how="all").ffill()

    if strip_suffix:
        prices.columns = [c.replace(".AX", "") for c in prices.columns]

    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns from price data.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily price data.

    Returns
    -------
    pd.DataFrame
        Daily log returns.
    """
    return np.log(prices / prices.shift(1)).dropna()


def estimate_annualised_volatility(
    prices: pd.DataFrame,
    trading_days: int = 252
) -> pd.Series:
    """
    Estimate annualised volatility from daily log returns.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily equity prices.
    trading_days : int
        Number of trading days used for annualisation.

    Returns
    -------
    pd.Series
        Annualised volatility by ticker.
    """
    returns = compute_log_returns(prices)

    return returns.std() * np.sqrt(trading_days)