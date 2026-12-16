"""Is the edge real? Bailey & Lopez de Prado PSR, MinTRL and Deflated Sharpe.

Ported from github.com/51bodila/quant-trading-math (MIT)."""

import math
from statistics import NormalDist

import pandas as pd

REAL_PROB = 0.975
PROMISING_PROB = 0.80
MIN_OBS = 60
MIN_RETURNS = 10
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def _sharpe_var(sr: float, skew: float, kurt: float) -> float:
    var = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    return var if var > 0 else 1.0  # fall back to normal returns when moments disagree with SR


def probabilistic_sharpe(sr: float, benchmark: float, n: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """P(true per-period Sharpe > benchmark); kurt is raw (3 = normal)."""
    return _N.cdf((sr - benchmark) * math.sqrt(n - 1) / math.sqrt(_sharpe_var(sr, skew, kurt)))


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Sharpe the luckiest of n_trials worthless strategies is expected to show."""
    if n_trials <= 1:
        return 0.0
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return sr_std * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b)


def min_track_record(sr: float, benchmark: float, skew: float = 0.0, kurt: float = 3.0,
                     confidence: float = 0.95) -> float | None:
    if sr <= benchmark:
        return None
    return 1.0 + _sharpe_var(sr, skew, kurt) * (_N.inv_cdf(confidence) / (sr - benchmark)) ** 2


def max_drawdown(equity: pd.Series) -> float:
    return float((1.0 - equity / equity.cummax()).max()) if len(equity) else 0.0


def evaluate(returns: pd.Series, n_trials: int = 1, periods_per_year: int = 252) -> dict:
    """Summary stats and a plain verdict for a series of periodic returns."""
    r = pd.Series(returns, dtype=float).dropna()
    n = len(r)
    curve = (1 + r).cumprod()
    out = {
        "n_obs": n,
        "n_trials": n_trials,
        "total_return": float(curve.iloc[-1] - 1) if n else 0.0,
        "max_drawdown": max_drawdown(pd.concat([pd.Series([1.0]), curve])) if n else 0.0,
    }
    if n < MIN_RETURNS or r.std(ddof=1) == 0:
        out.update(verdict="too little data",
                   reasons=[f"Only {n} daily returns; need at least {MIN_RETURNS} to say anything."])
        return out

    sd = float(r.std(ddof=1))
    sr = float(r.mean()) / sd
    skew = float(r.skew()) if n > 2 else 0.0
    kurt = float(r.kurt()) + 3.0 if n > 3 else 3.0
    psr = probabilistic_sharpe(sr, 0.0, n, skew, kurt)
    bench = expected_max_sharpe(n_trials, 1.0 / math.sqrt(n - 1))
    dsr = probabilistic_sharpe(sr, bench, n, skew, kurt) if n_trials > 1 else None
    mintrl = min_track_record(sr, bench, skew, kurt)
    gate = dsr if dsr is not None else psr

    if sr > 0 and psr >= REAL_PROB and gate >= REAL_PROB and n >= MIN_OBS and mintrl and mintrl <= n:
        verdict = "edge looks real"
    elif sr > 0 and gate >= PROMISING_PROB:
        verdict = "promising but unproven"
    else:
        verdict = "no evidence of edge"

    reasons = [f"{psr:.0%} chance the true Sharpe is above zero (need {REAL_PROB:.1%})."]
    if dsr is not None:
        reasons.append(f"After {n_trials} tried setups, {dsr:.0%} chance it beats the luckiest worthless one.")
    if n < MIN_OBS:
        reasons.append(f"Only {n} daily returns; fewer than {MIN_OBS} never count as a real edge.")
    if mintrl is None:
        reasons.append("Sharpe is not above the luck bar, so no amount of data would be enough.")
    elif mintrl > n:
        reasons.append(f"Needs about {mintrl:.0f} trading days at this Sharpe; you have {n}.")

    out.update(
        ann_return=float(r.mean() * periods_per_year),
        ann_vol=sd * math.sqrt(periods_per_year),
        sharpe=sr * math.sqrt(periods_per_year),
        psr=psr, dsr=dsr, min_track_record=mintrl,
        verdict=verdict, reasons=reasons,
    )
    return out
