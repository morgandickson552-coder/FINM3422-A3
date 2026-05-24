import numpy as np
from scipy.stats import norm

try:
    from .yieldcurve import ShiftedYieldCurve
except ImportError:
    from yieldcurve import ShiftedYieldCurve


class Derivative:
    """
    Base class for derivative contracts.

    This class defines the shared structure for derivative products.
    Product-specific pricing logic is implemented in subclasses.
    """

    def __init__(self, S0, K, T, sigma, yield_curve, H=None, barrier_type=None, knock=None):
        """
        Parameters
        ----------
        S0 : float
            Current price of the underlying asset.
        K : float
            Strike price of the derivative.
        T : float
            Time to maturity in years.
        sigma : float
            Annualised volatility of the underlying asset.
        yield_curve : YieldCurve
            YieldCurve instance used for zero rates and discount factors.
        H : float, optional
            Barrier level. Used by barrier options only.
        barrier_type : str, optional
            Type of barrier: "up" or "down".
        knock : str, optional
            Knock type: "in" or "out".
        """
        self.S0 = float(S0)
        self.K = float(K)
        self.T = float(T)
        self.sigma = float(sigma)
        self.yield_curve = yield_curve
        self.H = None if H is None else float(H)
        self.barrier_type = barrier_type
        self.knock = knock

        self._validate_inputs()

    def _validate_inputs(self):
        """
        Validate common derivative inputs.
        """
        if self.S0 <= 0:
            raise ValueError("S0 must be positive.")

        if self.K <= 0:
            raise ValueError("K must be positive.")

        if self.T <= 0:
            raise ValueError("T must be positive.")

        if self.sigma <= 0:
            raise ValueError("sigma must be positive.")

        if self.H is not None and self.H <= 0:
            raise ValueError("Barrier level H must be positive.")

        if self.barrier_type is not None and self.barrier_type not in ["up", "down"]:
            raise ValueError("barrier_type must be either 'up' or 'down'.")

        if self.knock is not None and self.knock not in ["in", "out"]:
            raise ValueError("knock must be either 'in' or 'out'.")

    def _risk_free_rate(self):
        """
        Return the continuously compounded risk-free rate implied by the
        yield curve discount factor.

        This makes the pricing engine consistent with the discount factor
        produced by the yield curve module.
        """
        df = self.yield_curve.get_discount_factor(self.T)

        return -np.log(df) / self.T

    def get_d1(self):
        """
        Compute Black-Scholes d1.
        """
        r = self._risk_free_rate()

        return (
            np.log(self.S0 / self.K)
            + (r + 0.5 * self.sigma ** 2) * self.T
        ) / (self.sigma * np.sqrt(self.T))

    def get_d2(self):
        """
        Compute Black-Scholes d2.
        """
        return self.get_d1() - self.sigma * np.sqrt(self.T)

    def simulate_gbm(self, n_sims=10_000, n_steps=252, seed=42):
        """
        Simulate risk-neutral geometric Brownian motion paths.

        Returns
        -------
        np.ndarray
            Simulated paths including the initial S0 column.
        """
        if n_sims <= 0:
            raise ValueError("n_sims must be positive.")

        if n_steps <= 0:
            raise ValueError("n_steps must be positive.")

        r = self._risk_free_rate()
        rng = np.random.default_rng(seed)
        dt = self.T / n_steps

        Z = rng.standard_normal((n_sims, n_steps))

        log_increments = (
            (r - 0.5 * self.sigma ** 2) * dt
            + self.sigma * np.sqrt(dt) * Z
        )

        log_paths = np.log(self.S0) + np.cumsum(log_increments, axis=1)
        paths = np.exp(log_paths)

        initial = np.full((n_sims, 1), self.S0)

        return np.hstack([initial, paths])

    # ============================================================
    # Bump-and-reprice Greeks
    # ============================================================

    def bump_delta(self, bump=0.01):
        """
        Numerical delta via central finite difference.
        """
        up = self.__class__(
            self.S0 * (1 + bump), self.K, self.T, self.sigma, self.yield_curve,
            self.H, self.barrier_type, self.knock
        ).price()

        down = self.__class__(
            self.S0 * (1 - bump), self.K, self.T, self.sigma, self.yield_curve,
            self.H, self.barrier_type, self.knock
        ).price()

        return (up - down) / (2 * self.S0 * bump)

    def bump_gamma(self, bump=0.01):
        """
        Numerical gamma via central finite difference.
        """
        h = self.S0 * bump

        mid = self.price()

        up = self.__class__(
            self.S0 + h, self.K, self.T, self.sigma, self.yield_curve,
            self.H, self.barrier_type, self.knock
        ).price()

        down = self.__class__(
            self.S0 - h, self.K, self.T, self.sigma, self.yield_curve,
            self.H, self.barrier_type, self.knock
        ).price()

        return (up - 2 * mid + down) / (h ** 2)

    def bump_vega(self, bump=0.001):
        """
        Numerical vega via central finite difference.
        """
        up = self.__class__(
            self.S0, self.K, self.T, self.sigma + bump, self.yield_curve,
            self.H, self.barrier_type, self.knock
        ).price()

        down = self.__class__(
            self.S0, self.K, self.T, self.sigma - bump, self.yield_curve,
            self.H, self.barrier_type, self.knock
        ).price()

        return (up - down) / (2 * bump)

    def bump_rho(self, bump=0.0001):
        """
        Numerical rho via a flat parallel shift to the yield curve.
        """
        yc_up = ShiftedYieldCurve(self.yield_curve, +bump)
        yc_down = ShiftedYieldCurve(self.yield_curve, -bump)

        up = self.__class__(
            self.S0, self.K, self.T, self.sigma, yc_up,
            self.H, self.barrier_type, self.knock
        ).price()

        down = self.__class__(
            self.S0, self.K, self.T, self.sigma, yc_down,
            self.H, self.barrier_type, self.knock
        ).price()

        return (up - down) / (2 * bump)

    # ============================================================
    # Methods every subclass must implement
    # ============================================================

    def price(self):
        raise NotImplementedError("price() must be implemented in the subclass.")

    def delta(self):
        raise NotImplementedError("delta() must be implemented in the subclass.")

    def gamma(self):
        raise NotImplementedError("gamma() must be implemented in the subclass.")

    def vega(self):
        raise NotImplementedError("vega() must be implemented in the subclass.")

    def rho(self):
        raise NotImplementedError("rho() must be implemented in the subclass.")


# ============================================================
# European options: Black-Scholes
# ============================================================

class EuropeanCall(Derivative):
    """
    European Call Option priced using the Black-Scholes formula.
    """

    def price(self):
        """
        Return the Black-Scholes price of the European call.
        """
        df = self.yield_curve.get_discount_factor(self.T)
        d1 = self.get_d1()
        d2 = self.get_d2()

        return float(self.S0 * norm.cdf(d1) - self.K * df * norm.cdf(d2))

    def delta(self):
        """
        Black-Scholes delta for a European call.
        """
        return float(norm.cdf(self.get_d1()))

    def gamma(self):
        """
        Black-Scholes gamma.
        """
        d1 = self.get_d1()

        return float(norm.pdf(d1) / (self.S0 * self.sigma * np.sqrt(self.T)))

    def vega(self):
        """
        Black-Scholes vega.
        """
        d1 = self.get_d1()

        return float(self.S0 * norm.pdf(d1) * np.sqrt(self.T))

    def rho(self):
        """
        Black-Scholes rho for a European call.
        """
        df = self.yield_curve.get_discount_factor(self.T)
        d2 = self.get_d2()

        return float(self.K * self.T * df * norm.cdf(d2))


class EuropeanPut(Derivative):
    """
    European Put Option priced using the Black-Scholes formula.
    """

    def price(self):
        """
        Return the Black-Scholes price of the European put.
        """
        df = self.yield_curve.get_discount_factor(self.T)
        d1 = self.get_d1()
        d2 = self.get_d2()

        return float(self.K * df * norm.cdf(-d2) - self.S0 * norm.cdf(-d1))

    def delta(self):
        """
        Black-Scholes delta for a European put.
        """
        return float(norm.cdf(self.get_d1()) - 1)

    def gamma(self):
        """
        Black-Scholes gamma.
        """
        d1 = self.get_d1()

        return float(norm.pdf(d1) / (self.S0 * self.sigma * np.sqrt(self.T)))

    def vega(self):
        """
        Black-Scholes vega.
        """
        d1 = self.get_d1()

        return float(self.S0 * norm.pdf(d1) * np.sqrt(self.T))

    def rho(self):
        """
        Black-Scholes rho for a European put.
        """
        df = self.yield_curve.get_discount_factor(self.T)
        d2 = self.get_d2()

        return float(-self.K * self.T * df * norm.cdf(-d2))


# ============================================================
# American options: Binomial tree extension
# ============================================================

class AmericanCall(Derivative):
    """
    American Call Option priced using a recombining binomial tree.
    """

    def price(self, steps=500):
        """
        Return the binomial tree price of the American call.
        """
        return float(self._binomial_price(is_call=True, steps=steps))

    def _binomial_price(self, is_call=True, steps=500):
        """
        Internal binomial tree valuation method.
        """
        if steps <= 0:
            raise ValueError("steps must be positive.")

        r = self._risk_free_rate()
        dt = self.T / steps

        discount = np.exp(-r * dt)

        u = np.exp(self.sigma * np.sqrt(dt))
        d = 1.0 / u

        p = (np.exp(r * dt) - d) / (u - d)

        if p < 0 or p > 1:
            raise ValueError("Invalid binomial probability. Check inputs.")

        j = np.arange(steps + 1)

        stock = self.S0 * (u ** (steps - j)) * (d ** j)

        if is_call:
            option_values = np.maximum(stock - self.K, 0.0)
        else:
            option_values = np.maximum(self.K - stock, 0.0)

        for i in range(steps - 1, -1, -1):
            option_values = discount * (
                p * option_values[:-1] + (1 - p) * option_values[1:]
            )

            j = np.arange(i + 1)

            stock = self.S0 * (u ** (i - j)) * (d ** j)

            if is_call:
                exercise = np.maximum(stock - self.K, 0.0)
            else:
                exercise = np.maximum(self.K - stock, 0.0)

            option_values = np.maximum(option_values, exercise)

        return option_values[0]

    def delta(self, bump=0.01):
        return float(self.bump_delta(bump))

    def gamma(self, bump=0.01):
        return float(self.bump_gamma(bump))

    def vega(self, bump=0.001):
        return float(self.bump_vega(bump))

    def rho(self, bump=0.0001):
        return float(self.bump_rho(bump))


class AmericanPut(Derivative):
    """
    American Put Option priced using a recombining binomial tree.
    """

    def price(self, steps=500):
        """
        Return the binomial tree price of the American put.
        """
        return float(self._binomial_price(is_call=False, steps=steps))

    def _binomial_price(self, is_call=False, steps=500):
        """
        Internal binomial tree valuation method.
        """
        if steps <= 0:
            raise ValueError("steps must be positive.")

        r = self._risk_free_rate()
        dt = self.T / steps

        discount = np.exp(-r * dt)

        u = np.exp(self.sigma * np.sqrt(dt))
        d = 1.0 / u

        p = (np.exp(r * dt) - d) / (u - d)

        if p < 0 or p > 1:
            raise ValueError("Invalid binomial probability. Check inputs.")

        j = np.arange(steps + 1)

        stock = self.S0 * (u ** (steps - j)) * (d ** j)

        if is_call:
            option_values = np.maximum(stock - self.K, 0.0)
        else:
            option_values = np.maximum(self.K - stock, 0.0)

        for i in range(steps - 1, -1, -1):
            option_values = discount * (
                p * option_values[:-1] + (1 - p) * option_values[1:]
            )

            j = np.arange(i + 1)

            stock = self.S0 * (u ** (i - j)) * (d ** j)

            if is_call:
                exercise = np.maximum(stock - self.K, 0.0)
            else:
                exercise = np.maximum(self.K - stock, 0.0)

            option_values = np.maximum(option_values, exercise)

        return option_values[0]

    def delta(self, bump=0.01):
        return float(self.bump_delta(bump))

    def gamma(self, bump=0.01):
        return float(self.bump_gamma(bump))

    def vega(self, bump=0.001):
        return float(self.bump_vega(bump))

    def rho(self, bump=0.0001):
        return float(self.bump_rho(bump))


# ============================================================
# Barrier options: Monte Carlo extension
# ============================================================

class BarrierCall(Derivative):
    """
    Barrier Call Option priced using Monte Carlo simulation.

    barrier_type:
        "up" or "down"

    knock:
        "in" or "out"
    """

    def price(self, n_sims=10_000, n_steps=252, seed=42):
        """
        Return the Monte Carlo price of the barrier call.
        """
        r = self._risk_free_rate()

        if self.H is None:
            raise ValueError("Barrier option requires barrier level H.")

        if self.barrier_type is None:
            raise ValueError("Barrier option requires barrier_type.")

        if self.knock is None:
            raise ValueError("Barrier option requires knock type.")

        paths = self.simulate_gbm(n_sims=n_sims, n_steps=n_steps, seed=seed)

        if self.barrier_type == "down":
            triggered = np.any(paths <= self.H, axis=1)
        else:
            triggered = np.any(paths >= self.H, axis=1)

        if self.knock == "out":
            active = ~triggered
        else:
            active = triggered

        payoffs = np.where(
            active,
            np.maximum(paths[:, -1] - self.K, 0.0),
            0.0
        )

        return float(np.exp(-r * self.T) * np.mean(payoffs))

    def delta(self, bump=0.01):
        return float(self.bump_delta(bump))

    def gamma(self, bump=0.01):
        return float(self.bump_gamma(bump))

    def vega(self, bump=0.001):
        return float(self.bump_vega(bump))

    def rho(self, bump=0.0001):
        return float(self.bump_rho(bump))


class BarrierPut(Derivative):
    """
    Barrier Put Option priced using Monte Carlo simulation.

    barrier_type:
        "up" or "down"

    knock:
        "in" or "out"
    """

    def price(self, n_sims=10_000, n_steps=252, seed=42):
        """
        Return the Monte Carlo price of the barrier put.
        """
        r = self._risk_free_rate()

        if self.H is None:
            raise ValueError("Barrier option requires barrier level H.")

        if self.barrier_type is None:
            raise ValueError("Barrier option requires barrier_type.")

        if self.knock is None:
            raise ValueError("Barrier option requires knock type.")

        paths = self.simulate_gbm(n_sims=n_sims, n_steps=n_steps, seed=seed)

        if self.barrier_type == "down":
            triggered = np.any(paths <= self.H, axis=1)
        else:
            triggered = np.any(paths >= self.H, axis=1)

        if self.knock == "out":
            active = ~triggered
        else:
            active = triggered

        payoffs = np.where(
            active,
            np.maximum(self.K - paths[:, -1], 0.0),
            0.0
        )

        return float(np.exp(-r * self.T) * np.mean(payoffs))

    def delta(self, bump=0.01):
        return float(self.bump_delta(bump))

    def gamma(self, bump=0.01):
        return float(self.bump_gamma(bump))

    def vega(self, bump=0.001):
        return float(self.bump_vega(bump))

    def rho(self, bump=0.0001):
        return float(self.bump_rho(bump))