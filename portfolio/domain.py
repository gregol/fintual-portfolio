"""Mean–variance portfolio optimization. No network, persistence or API code."""

import csv
from datetime import date
from io import StringIO
from math import isfinite

import numpy as np
from scipy.optimize import Bounds, minimize

MAX_ASSETS = 100
MAX_ROWS = 3000
MAX_RETURN = 10.0  # Inputs are fractional daily returns, not percent strings.
TRADING_DAYS = 252
SHRINK = 0.05
WEIGHT_TOL = 1e-8
RISK_TOL = 1e-8


class DomainError(ValueError):
    def __init__(self, code: str, detail: str, **details: float) -> None:
        self.code = code
        self.detail = detail
        self.details = details
        super().__init__(detail)


def read_returns(raw: bytes) -> tuple[list[str], np.ndarray]:
    """Wide CSV: first column ISO date; every subsequent header is a ticker."""
    try:
        rows = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(rows, None)
        if not header or len(header) < 2:
            raise DomainError("invalid_csv", "Expected a date column and at least one ticker.")
        tickers = [field.strip() for field in header[1:]]
        if len(tickers) > MAX_ASSETS:
            raise DomainError("too_many_assets", f"At most {MAX_ASSETS} assets are supported.")
        if any(not ticker or len(ticker) > 100 or not ticker.isprintable() for ticker in tickers):
            raise DomainError("invalid_ticker", "Ticker names must be nonempty, printable and at most 100 characters.")
        if len(set(tickers)) != len(tickers):
            raise DomainError("duplicate_ticker", "Ticker column names must be unique.")
        observations: list[list[float]] = []
        seen: set[date] = set()
        for n, row in enumerate(rows, start=1):
            if n > MAX_ROWS:
                raise DomainError("too_many_rows", f"At most {MAX_ROWS} data rows are supported.")
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) != len(header):
                raise DomainError("invalid_csv", f"Unexpected number of columns in record {n + 1}.")
            try:
                calendar_day = date.fromisoformat(row[0].strip())
            except ValueError as error:
                raise DomainError("invalid_date", f"Expected an ISO date in record {n + 1}.") from error
            if calendar_day in seen:
                raise DomainError("duplicate_date", f"Repeated date in record {n + 1}.")
            seen.add(calendar_day)
            values: list[float] = []
            for value in row[1:]:
                if not value.strip():
                    continue
                try:
                    numeric = float(value)
                except ValueError as error:
                    raise DomainError("invalid_return", f"Expected a fractional daily return in record {n + 1}.") from error
                if not isfinite(numeric) or not -1 <= numeric <= MAX_RETURN:
                    raise DomainError("invalid_return", f"Daily returns must be finite and between -1 and {MAX_RETURN:g}; record {n + 1}.")
                values.append(numeric)
            # A common panel preserves dates and the PSD structure of covariance.
            if len(values) == len(tickers):
                observations.append(values)
        if len(observations) < 2:
            raise DomainError("insufficient_data", "At least two dates with complete returns are required.")
        return tickers, np.asarray(observations, dtype=float)
    except (UnicodeDecodeError, csv.Error) as error:
        raise DomainError("invalid_csv", "Upload valid UTF-8 comma-separated data.") from error


def estimates(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = returns - returns.mean(axis=0)
    cov = (TRADING_DAYS / (returns.shape[0] - 1)) * (centered.T @ centered)
    # Shrink towards diagonal covariance to temper unstable correlations.
    cov = (1 - SHRINK) * cov + SHRINK * np.diag(np.diag(cov))
    return TRADING_DAYS * returns.mean(axis=0), cov


def optimize(returns: np.ndarray, risk_level: float, max_weight: float) -> np.ndarray:
    """Long-only, fully invested, maximum expected return with an annual volatility cap."""
    if not isfinite(risk_level) or not 0 <= risk_level <= 100:
        raise DomainError("invalid_risk_level", "risk_level must be an annualized decimal volatility between 0 and 100.")
    if not isfinite(max_weight) or not 0 < max_weight <= 1:
        raise DomainError("invalid_max_weight", "max_weight must be greater than 0 and at most 1.")
    n = returns.shape[1]
    if n * max_weight < 1 - 1e-12:
        raise DomainError("weight_cap_infeasible", "The universe cannot sum to 1 under this maximum weight.", minimum_max_weight=1/n)

    mean, cov = estimates(returns)
    ones = np.ones(n)
    equal = ones / n

    def volatility(w: np.ndarray) -> float:
        return float(np.sqrt(max(0.0, w @ cov @ w)))

    def valid_weights(w: np.ndarray) -> bool:
        return bool(
            w.shape == (n,) and np.isfinite(w).all()
            and abs(w.sum() - 1) <= WEIGHT_TOL and np.min(w) >= -WEIGHT_TOL
            and np.max(w) <= max_weight + WEIGHT_TOL
        )

    if abs(n * max_weight - 1) <= 1e-12:
        minimum = equal  # Cap and full investment determine every weight.
    else:
        # Solve a separate min-vol problem to distinguish "infeasible" from solver error.
        scale = max(float(np.diag(cov).max()), 1e-12)
        scaled_cov = cov / scale
        var = lambda w: float(w @ scaled_cov @ w)
        grad = lambda w: 2 * (scaled_cov @ w)
        budget = {"type": "eq", "fun": lambda w: float(w.sum() - 1), "jac": lambda w: ones}
        bounds = Bounds(np.zeros(n), np.full(n, max_weight))
        low = minimize(var, equal, jac=grad, method="SLSQP", constraints=[budget], bounds=bounds,
                       options={"maxiter": 250, "ftol": 1e-12})
        if not low.success or not valid_weights(low.x):
            raise DomainError("solver_failed", "Could not establish a feasible portfolio. Try a smaller universe.")
        minimum = low.x

    min_risk = volatility(minimum)
    if min_risk > risk_level + RISK_TOL:
        raise DomainError("risk_cap_infeasible", "No portfolio satisfies this volatility cap under the given weight limit.",
                          minimum_risk=min_risk)
    if abs(n * max_weight - 1) <= 1e-12 or min_risk >= risk_level - RISK_TOL:
        return minimum

    # Compute the optimum ignoring volatility as a fast, exact path for a slack cap.
    capped_return = np.zeros(n)
    remaining = 1.0
    for j in np.argsort(-mean, kind="stable"):
        take = min(remaining, max_weight)
        capped_return[j] = take
        remaining -= take
        if remaining <= 1e-14:
            break
    # In a return tie, prefer the lower-risk minimum rather than arbitrary concentration.
    if np.ptp(mean) <= 1e-12:
        return minimum
    if valid_weights(capped_return) and volatility(capped_return) <= risk_level + RISK_TOL:
        return capped_return

    normalized_mean = (mean - mean.mean()) / max(np.max(np.abs(mean - mean.mean())), 1e-9)
    max_var = risk_level**2 / scale
    risk = {"type": "ineq", "fun": lambda w: max_var - var(w), "jac": lambda w: -grad(w)}
    solution = minimize(lambda w: -float(normalized_mean @ w), minimum, jac=lambda w: -normalized_mean,
                        method="SLSQP", constraints=[budget, risk], bounds=bounds,
                        options={"maxiter": 350, "ftol": 1e-12})
    if not solution.success or not valid_weights(solution.x) or volatility(solution.x) > risk_level + RISK_TOL:
        raise DomainError("solver_failed", "Optimization did not return a portfolio within the requested limits.")
    return solution.x
