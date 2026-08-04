"""FX Factor Strategies --- EPFL MA2 Investments (Spring 2026).

Reproduces the project empirical analysis and compiles a LaTeX report.

Runs end-to-end with:
    python3 fx_factor_project.py

If the expected CSVs (fx_spot.csv, fx_forward.csv, rates.csv) are not dropped
into the Project/ folder, a CIP-consistent synthetic panel is generated so the
pipeline still produces numerical output.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fx-factors")

CURRENCIES: Tuple[str, ...] = ("AUD", "CAD", "EUR", "GBP", "JPY", "NZD")

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE
OUT_DIR = HERE / "outputs"
TBL_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
REPORT_DIR = OUT_DIR / "report"
TEMPLATE_DIR = HERE / "templates"
for d in (OUT_DIR, TBL_DIR, FIG_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DATA_START = pd.Timestamp("1990-12-31")
RETURN_START = pd.Timestamp("1991-01-31")   # first realised excess return
HOLDOUT_START = pd.Timestamp("1991-01-31")  # holdout window start
HOLDOUT_END = pd.Timestamp("1994-12-31")    # holdout window end
EVAL_START = pd.Timestamp("1995-01-31")     # evaluation sample start (360 obs)
EVAL_END = pd.Timestamp("2024-12-31")
EWMA_LAMBDA = 0.97
TARGET_VOL = 0.10                            # annualised vol target (Sections 7-8)
ANN = 12

# Factor strategies in the order required by the project (Table 2 columns).
FACTOR_NAMES: Tuple[str, ...] = (
    "CS-CARRY", "TS-CARRY", "CS-MOM", "TS-MOM", "DOLLAR", "DOLLAR-CARRY",
)


def _month_end_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    try:
        return pd.date_range(start=start, end=end, freq="ME")
    except ValueError:
        return pd.date_range(start=start, end=end, freq="M")


def _simulate_fx_panel(seed: int = 20260417) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = _month_end_index(DATA_START, EVAL_END)
    T = len(idx)
    n = len(CURRENCIES)

    mu_s = np.array([-0.004, -0.006, -0.001, -0.008, 0.002, -0.002])
    vol_s = np.array([0.11, 0.07, 0.09, 0.09, 0.10, 0.12])
    rho = 0.35
    corr = np.full((n, n), rho) + (1 - rho) * np.eye(n)
    L = np.linalg.cholesky(corr)

    s0 = np.array([0.78, 0.86, 1.20, 1.93, 0.0073, 0.60])
    eps = rng.standard_normal((T - 1, n)) @ L.T
    dlog_s = (mu_s / ANN)[None, :] + (vol_s / np.sqrt(ANN))[None, :] * eps
    log_s = np.vstack([np.log(s0)[None, :], np.log(s0)[None, :] + np.cumsum(dlog_s, axis=0)])
    spot = pd.DataFrame(np.exp(log_s), index=idx, columns=list(CURRENCIES))

    r_bar = np.array([0.048, 0.026, 0.020, 0.033, 0.002, 0.050])
    r_us_bar = 0.026
    kappa = 0.07
    r_vol = np.array([0.006, 0.005, 0.005, 0.006, 0.003, 0.007])
    r_us_vol = 0.005
    rates = np.zeros((T, n))
    r_us = np.zeros(T)
    rates[0] = r_bar
    r_us[0] = r_us_bar
    shocks = rng.standard_normal((T - 1, n + 1)) * 0.5
    for t in range(1, T):
        rates[t] = rates[t - 1] + kappa * (r_bar - rates[t - 1]) + r_vol * shocks[t - 1, :n]
        r_us[t] = r_us[t - 1] + kappa * (r_us_bar - r_us[t - 1]) + r_us_vol * shocks[t - 1, n]
    rates = np.clip(rates, -0.005, 0.18)
    r_us = np.clip(r_us, -0.005, 0.12)
    rates_df = pd.DataFrame(
        np.column_stack([rates, r_us]), index=idx, columns=list(CURRENCIES) + ["USD"],
    )

    monthly = rates_df / ANN
    fwd = spot.multiply((1.0 + monthly["USD"].values)[:, None], axis=0).divide(
        1.0 + monthly[list(CURRENCIES)].values, axis=0
    )
    fwd = pd.DataFrame(fwd.values, index=idx, columns=list(CURRENCIES))
    return spot, fwd, rates_df


# ---------------------------------------------------------------------------
# WRDS / Datastream + FRED loaders (Project spec: Table 1 + OECD IRSTCI01)
# ---------------------------------------------------------------------------
DATASTREAM_INTCODE_SPOT: Dict[str, int] = {
    "AUD": 2427, "CAD": 2429, "EUR": 2561,
    "GBP": 2428, "JPY": 2538, "NZD": 2441,
}
DATASTREAM_INTCODE_FWD: Dict[str, int] = {
    "AUD": 2601, "CAD": 2616, "EUR": 2562,
    "GBP": 2539, "JPY": 2544, "NZD": 2676,
}
FRED_RATE_SERIES: Dict[str, str] = {
    "AUD": "IRSTCI01AUM156N",
    "CAD": "IRSTCI01CAM156N",
    "GBP": "IRSTCI01GBM156N",
    "JPY": "IRSTCI01JPM156N",
    "NZD": "IRSTCI01NZM156N",
    "USD": "IRSTCI01USM156N",
}
FRED_EUR_PRE_1999 = "IRSTCI01DEM156N"
FRED_EUR_FROM_1999 = "IRSTCI01EZM156N"


def _month_end_resample(daily: pd.DataFrame) -> pd.DataFrame:
    return daily.resample("ME").last()


_FXRATE_TABLE_CANDIDATES = (
    "tr_ds_equities.ds2fxrate",
    "tr_dsequities.ds2fxrate",
    "trds.ds2fxrate",
    "tr_ds_equities.wrds_ds2fxrate",
)


def _find_fxrate_table(db) -> str:
    """Return the first Datastream FX-rate table that exists on this WRDS server."""
    for candidate in _FXRATE_TABLE_CANDIDATES:
        schema, table = candidate.split(".")
        try:
            probe = db.raw_sql(
                f"""
                select table_schema, table_name
                from information_schema.tables
                where table_schema = '{schema}' and table_name = '{table}'
                limit 1
                """
            )
            if len(probe) > 0:
                return candidate
        except Exception:
            continue
    # Last-ditch wildcard search
    try:
        hits = db.raw_sql(
            """
            select table_schema, table_name
            from information_schema.tables
            where table_name ilike 'ds2fxrate%'
            order by table_schema
            limit 5
            """
        )
        if len(hits) > 0:
            return f"{hits.iloc[0]['table_schema']}.{hits.iloc[0]['table_name']}"
    except Exception:
        pass
    raise RuntimeError(
        "Could not locate the Datastream FX-rate table on WRDS. "
        "Tried: " + ", ".join(_FXRATE_TABLE_CANDIDATES)
    )


def load_from_wrds(
    username: str | None = None,
    start: pd.Timestamp = DATA_START,
    end: pd.Timestamp = EVAL_END,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download FX spot + 1M forward from WRDS Datastream and rates from FRED.

    Requires ``wrds`` and ``pandas-datareader``.  WRDS credentials are taken
    from ``~/.pgpass`` (create once via ``wrds.Connection().create_pgpass_file()``).
    If ``username`` is None, the ``WRDS_USERNAME`` environment variable is used.
    """
    import wrds  # type: ignore
    from pandas_datareader import data as pdr  # type: ignore

    if username is None:
        username = os.environ.get("WRDS_USERNAME")

    all_codes = list(DATASTREAM_INTCODE_SPOT.values()) + list(DATASTREAM_INTCODE_FWD.values())
    code_list = ",".join(str(c) for c in all_codes)
    logger.info("Connecting to WRDS as %s ...", username or "(default user)")
    db = wrds.Connection(wrds_username=username) if username else wrds.Connection()
    try:
        fx_table = _find_fxrate_table(db)
        logger.info("Using FX-rate table: %s", fx_table)
        schema, table = fx_table.split(".")
        cols_df = db.raw_sql(
            f"""
            select column_name
            from information_schema.columns
            where table_schema = '{schema}' and table_name = '{table}'
            """
        )
        cols = set(cols_df["column_name"].str.lower())
        logger.info("Columns available on %s: %s", fx_table, sorted(cols))
        # Datastream FX tables use one of: intcode, infocode, exrateintcode for the code column.
        code_col = next(
            (c for c in ("intcode", "infocode", "exrateintcode") if c in cols), None
        )
        if code_col is None:
            raise RuntimeError(
                f"No intcode/infocode/exrateintcode column on {fx_table}; columns are {sorted(cols)}"
            )
        # Price column: midprice (legacy) or midrate (current ds2fxrate).
        price_col = next(
            (c for c in ("midprice", "midrate", "mid_price", "mid") if c in cols), None
        )
        if price_col is None:
            raise RuntimeError(
                f"No mid-price column on {fx_table}; columns are {sorted(cols)}"
            )
        date_col = next(
            (c for c in ("marketdate", "exratedate", "market_date", "date_") if c in cols),
            None,
        )
        if date_col is None:
            raise RuntimeError(
                f"No date column on {fx_table}; columns are {sorted(cols)}"
            )
        logger.info("Using columns: code=%s, date=%s, price=%s", code_col, date_col, price_col)
        raw = db.raw_sql(
            f"""
            select {code_col} as intcode, {date_col} as marketdate, {price_col} as midprice
            from {fx_table}
            where {code_col} in ({code_list})
              and {date_col} between '{start.date()}' and '{end.date()}'
            order by {code_col}, {date_col}
            """,
            date_cols=["marketdate"],
        )
    finally:
        db.close()

    raw["marketdate"] = pd.to_datetime(raw["marketdate"])
    raw = raw.set_index(["intcode", "marketdate"]).sort_index()

    # Diagnostic: raw stats per intcode, so we can see what each code actually is.
    raw_stats = raw.groupby(level=0)["midprice"].agg(["count", "median", "min", "max"])
    code_to_label = {
        **{c: f"{ccy}_spot" for ccy, c in DATASTREAM_INTCODE_SPOT.items()},
        **{c: f"{ccy}_fwd" for ccy, c in DATASTREAM_INTCODE_FWD.items()},
    }
    raw_stats.index = [f"{c} ({code_to_label.get(c, '?')})" for c in raw_stats.index]
    logger.info("Raw stats per Datastream intcode:\n%s", raw_stats.round(6).to_string())

    def _panel(intcode_map: Dict[str, int]) -> pd.DataFrame:
        frames = []
        for ccy, code in intcode_map.items():
            if code not in raw.index.get_level_values(0):
                raise RuntimeError(
                    f"Intcode {code} ({ccy}) returned no rows from WRDS"
                )
            frames.append(raw.loc[code, "midprice"].rename(ccy))
        return _month_end_resample(pd.concat(frames, axis=1).sort_index())

    spot = _panel(DATASTREAM_INTCODE_SPOT).astype(float)
    fwd = _panel(DATASTREAM_INTCODE_FWD).astype(float)

    # Convert every series to "USD per foreign" independently for spot and fwd.
    # Datastream mixes conventions across intcodes (some are "foreign per USD",
    # some are "USD per foreign"), so we check each series against the
    # expected "USD per foreign" range for that currency and invert if needed.
    _USD_PER_FOREIGN_RANGES: Dict[str, Tuple[float, float]] = {
        "AUD": (0.4, 1.3),
        "CAD": (0.5, 1.1),
        "EUR": (0.7, 1.7),
        "GBP": (1.0, 2.5),
        "JPY": (0.003, 0.020),
        "NZD": (0.3, 1.0),
    }

    def _align_convention(df: pd.DataFrame, name: str) -> pd.DataFrame:
        out = df.copy()
        for ccy in CURRENCIES:
            med = out[ccy].dropna().median()
            lo, hi = _USD_PER_FOREIGN_RANGES[ccy]
            if lo <= med <= hi:
                continue
            inv = 1.0 / med if med != 0 else float("inf")
            if lo <= inv <= hi:
                logger.info(
                    "Inverting %s %s (median %.6f -> %.6f, converting to USD per %s)",
                    ccy, name, med, inv, ccy,
                )
                out[ccy] = 1.0 / out[ccy]
            else:
                logger.warning(
                    "%s %s median %.6f not in expected USD-per-%s range [%.4f, %.4f]; "
                    "inverse %.6f also out of range",
                    ccy, name, med, ccy, lo, hi, inv,
                )
        return out

    spot = _align_convention(spot, "spot")
    fwd = _align_convention(fwd, "fwd")

    # Diagnostic: implied 1M forward premium per currency. If the intcodes
    # are correct outright spot/forward mids, |log(fwd/spot)|*12 should be
    # well under 30% for any G10 currency.
    logger.info("Spot vs forward sanity check (post-inversion):")
    for ccy in CURRENCIES:
        s = spot[ccy].dropna()
        f = fwd[ccy].dropna()
        if len(s) == 0 or len(f) == 0:
            logger.warning("  %s: no data", ccy)
            continue
        impl = float(np.log(f.median() / s.median()) * 12)
        msg = (
            f"  {ccy}: spot_median={s.median():.4f}, fwd_median={f.median():.4f}, "
            f"implied annualized fwd premium={impl*100:+.2f}%"
        )
        if abs(impl) > 0.30:
            logger.warning(msg + "  <-- UNREASONABLE, check intcode!")
        else:
            logger.info(msg)

    logger.info("Downloading FRED OECD MEI IRSTCI01 series ...")
    rate_frames: Dict[str, pd.Series] = {}
    for ccy, code in FRED_RATE_SERIES.items():
        if ccy == "EUR":
            continue
        rate_frames[ccy] = pdr.DataReader(code, "fred", start, end)[code]
    eur_pre = pdr.DataReader(FRED_EUR_PRE_1999, "fred", start, pd.Timestamp("1998-12-31"))[FRED_EUR_PRE_1999]
    eur_post = pdr.DataReader(FRED_EUR_FROM_1999, "fred", pd.Timestamp("1999-01-01"), end)[FRED_EUR_FROM_1999]
    rate_frames["EUR"] = pd.concat([eur_pre, eur_post]).sort_index()
    rates = pd.DataFrame(rate_frames).sort_index()
    rates = _month_end_resample(rates) / 100.0
    rates = rates[list(CURRENCIES) + ["USD"]]

    common = spot.index.intersection(fwd.index).intersection(rates.index)
    return spot.loc[common], fwd.loc[common], rates.loc[common]


def load_data(
    *, wrds_username: str | None = None, use_wrds: bool | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Return (spot, fwd, rates, from_real_data).

    Priority: (1) WRDS+FRED if ``use_wrds=True`` or ``FX_USE_WRDS=1`` env var;
    (2) CSVs in ``Project/`` (fx_spot.csv, fx_forward.csv, rates.csv);
    (3) CIP-consistent synthetic fallback.
    """
    if use_wrds is None:
        use_wrds = os.environ.get("FX_USE_WRDS", "").lower() in ("1", "true", "yes")
    if use_wrds:
        try:
            logger.info("Loading FX data from WRDS Datastream + FRED ...")
            spot, fwd, rates = load_from_wrds(username=wrds_username)
            return spot, fwd, rates, True
        except Exception as exc:
            logger.error("WRDS download failed: %s --- falling back.", exc)

    spot_p = DATA_DIR / "fx_spot.csv"
    fwd_p = DATA_DIR / "fx_forward.csv"
    rate_p = DATA_DIR / "rates.csv"
    if spot_p.exists() and fwd_p.exists() and rate_p.exists():
        spot = pd.read_csv(spot_p, parse_dates=["date"]).set_index("date").sort_index()
        fwd = pd.read_csv(fwd_p, parse_dates=["date"]).set_index("date").sort_index()
        rates = pd.read_csv(rate_p, parse_dates=["date"]).set_index("date").sort_index()
        spot = spot[list(CURRENCIES)].astype(float)
        fwd = fwd[list(CURRENCIES)].astype(float)
        rates = rates[list(CURRENCIES) + ["USD"]].astype(float)
        if rates.abs().max().max() > 1.5:
            rates = rates / 100.0
        logger.info("Loaded data from user CSVs in %s", DATA_DIR)
        return spot, fwd, rates, True

    logger.warning("No CSVs in %s --- using synthetic CIP-consistent data.", DATA_DIR)
    spot, fwd, rates = _simulate_fx_panel()
    return spot, fwd, rates, False

def compute_excess_returns(
    spot: pd.DataFrame, fwd: pd.DataFrame, rates: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """Currency excess returns following equation (1) of the project.

    ``rates`` are annualised decimals (FRED %/100); monthly decimal rates are
    obtained by dividing by 12 (equivalently, the FRED % series by 1200).

        X^i_{t+1} = (S^i_{t+1} / S^i_t) (1 + r^i_t) - (1 + r^US_t).
    """
    r_m = rates / ANN                       # monthly decimal rates
    r_ccy = r_m[list(CURRENCIES)]
    r_us = r_m["USD"]

    gross_fx = spot / spot.shift(1)
    rx = gross_fx * (1.0 + r_ccy.shift(1))
    rx = rx.subtract(1.0 + r_us.shift(1), axis=0)

    fd = np.log(spot / fwd)                  # net forward discount, log
    ds = np.log(spot).diff()                 # realised log spot change
    dr = r_ccy.subtract(r_us, axis=0)        # interest-rate differential (monthly)
    mom = spot / spot.shift(12) - 1.0        # 12-month spot appreciation signal
    return {"spot": spot, "forward": fwd, "forward_discount": fd,
            "spot_return": ds, "excess_return": rx, "rate_diff": dr,
            "momentum": mom, "rates_annual": rates}


def _rank_weights(signal: pd.DataFrame) -> pd.DataFrame:
    w = pd.DataFrame(index=signal.index, columns=signal.columns, dtype=float)
    for t, row in signal.iterrows():
        vals = row.dropna()
        if vals.empty:
            continue
        ranks = vals.rank(method="average")
        centered = ranks - ranks.mean()
        denom = centered.abs().sum()
        if denom == 0:
            continue
        w.loc[t, vals.index] = centered / denom * 2.0
    return w.fillna(0.0)


def _sign_weights(signal: pd.DataFrame) -> pd.DataFrame:
    """Time-series weights w^i = sign(signal^i) / N, with N = 6 (equation 3)."""
    s = np.sign(signal)
    return (s / len(CURRENCIES)).fillna(0.0)


def _portfolio_returns(weights: pd.DataFrame, rx: pd.DataFrame) -> pd.Series:
    return (weights.shift(1) * rx).sum(axis=1, min_count=1)


def build_carry(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series | pd.DataFrame]:
    """Carry strategies sorted on the interest-rate differential dr (Section 4)."""
    dr = data["rate_diff"]
    rx = data["excess_return"]
    w_cs = _rank_weights(dr)
    w_ts = _sign_weights(dr)
    return {"weights_cs": w_cs, "weights_ts": w_ts,
            "cs": _portfolio_returns(w_cs, rx).rename("CS-CARRY"),
            "ts": _portfolio_returns(w_ts, rx).rename("TS-CARRY")}


def build_momentum(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series | pd.DataFrame]:
    """Momentum strategies on 12-month spot appreciation (Section 5)."""
    rx = data["excess_return"]
    mom = data["momentum"]
    w_cs = _rank_weights(mom)
    w_ts = _sign_weights(mom)
    return {"signal": mom, "weights_cs": w_cs, "weights_ts": w_ts,
            "cs": _portfolio_returns(w_cs, rx).rename("CS-MOM"),
            "ts": _portfolio_returns(w_ts, rx).rename("TS-MOM")}


def build_dollar(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
    """Dollar and dollar-carry strategies (Section 6).

    DOLLAR is the equal-weighted long basket; DOLLAR-CARRY goes long/short the
    basket on the sign of the average interest-rate differential.
    """
    rx = data["excess_return"]
    dr = data["rate_diff"]
    w_dollar = pd.DataFrame(1.0 / len(CURRENCIES), index=rx.index, columns=rx.columns)
    dollar = _portfolio_returns(w_dollar, rx).rename("DOLLAR")

    avg_dr = dr.mean(axis=1)
    w_dc = w_dollar.multiply(np.sign(avg_dr), axis=0)
    dollar_carry = _portfolio_returns(w_dc, rx).rename("DOLLAR-CARRY")
    return {"dollar": dollar, "dollar_carry": dollar_carry, "weights_dollar": w_dollar}


def perf_stats(r: pd.Series) -> Dict[str, float]:
    """Annualised performance statistics with a mean t-statistic.

    Mean and std are reported in annualised percent. The t-statistic tests
    whether the monthly mean differs from zero: t = mean / (std / sqrt(N)).
    """
    r = r.dropna()
    n = int(len(r))
    if n == 0:
        return {"Mean (ann. %)": np.nan, "t-stat": np.nan, "Std (ann. %)": np.nan,
                "Sharpe": np.nan, "Skew": np.nan, "Ex. kurt": np.nan, "N": 0}
    m = float(r.mean())
    s = float(r.std(ddof=1))
    mean_ann = m * ANN * 100.0
    std_ann = s * np.sqrt(ANN) * 100.0
    sharpe = (m / s) * np.sqrt(ANN) if s > 0 else np.nan
    tstat = (m / (s / np.sqrt(n))) if s > 0 else np.nan
    return {"Mean (ann. %)": mean_ann, "t-stat": tstat, "Std (ann. %)": std_ann,
            "Sharpe": sharpe, "Skew": float(r.skew()), "Ex. kurt": float(r.kurtosis()),
            "N": n}


def _slice(s: pd.Series | pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp):
    idx = s.index
    return s.loc[(idx >= start) & (idx <= end)]


def perf_table(series_map: Dict[str, pd.Series], start: pd.Timestamp, end: pd.Timestamp,
               rows: Tuple[str, ...] = ("Mean (ann. %)", "t-stat", "Std (ann. %)", "Sharpe", "N"),
               ) -> pd.DataFrame:
    """Performance table with strategies in columns and statistics in rows."""
    cols = {name: perf_stats(_slice(s, start, end)) for name, s in series_map.items()}
    df = pd.DataFrame(cols)
    return df.loc[list(rows)]


def currency_summary_table(rx: pd.DataFrame, rates_annual: pd.DataFrame,
                           start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Table 1: per-currency summary statistics (currencies in columns)."""
    cols: Dict[str, Dict[str, float]] = {}
    for ccy in CURRENCIES:
        st = perf_stats(_slice(rx[ccy], start, end))
        rbar = float(_slice(rates_annual[ccy], start, end).dropna().mean() * 100.0)
        cols[ccy] = {
            "Avg excess return (ann. %)": st["Mean (ann. %)"],
            "t-stat": st["t-stat"],
            "Std dev (ann. %)": st["Std (ann. %)"],
            "Sharpe ratio": st["Sharpe"],
            "Skewness": st["Skew"],
            "Excess kurtosis": st["Ex. kurt"],
            "N": st["N"],
            "Avg foreign rf (ann. %)": rbar,
        }
    df = pd.DataFrame(cols)[list(CURRENCIES)]
    order = ["Avg excess return (ann. %)", "t-stat", "Std dev (ann. %)", "Sharpe ratio",
             "Skewness", "Excess kurtosis", "N", "Avg foreign rf (ann. %)"]
    return df.loc[order]


def _mv_weights(mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Mean-variance efficient direction w* proportional to Sigma^-1 mu.

    Left unnormalised: w'mu = mu'Sigma^-1 mu > 0, so the portfolio mean is
    positive by construction. Scale is fixed later by the 10% vol target, so
    the proportionality constant is irrelevant.
    """
    return np.linalg.pinv(cov) @ mu


def _inverse_vol_weights(returns: pd.DataFrame) -> np.ndarray:
    """Risk-parity weights inversely proportional to each column's volatility."""
    vol = returns.std(ddof=1).values
    w = np.where(vol > 0, 1.0 / vol, 0.0)
    return w / w.sum()


def scale_to_vol(series: pd.Series, target: float = TARGET_VOL) -> pd.Series:
    r = series.dropna()
    ann_vol = r.std(ddof=1) * np.sqrt(ANN)
    if ann_vol > 0:
        return series * (target / ann_vol)
    return series


def portfolio_series(weights: np.ndarray, returns: pd.DataFrame, name: str) -> pd.Series:
    return pd.Series(returns.values @ weights, index=returns.index, name=name)


def in_sample_portfolio_set(returns: pd.DataFrame, suffix: str,
                            ) -> Tuple[Dict[str, pd.Series], pd.DataFrame]:
    """EW / RP / MV portfolios on ``returns``, each scaled to 10% annual vol.

    Returns (scaled_return_series, weight_table). Weights are the raw (pre-vol-
    scaling) weights used to form each portfolio.
    """
    R = returns.dropna(how="any")
    n = R.shape[1]
    w_ew = np.ones(n) / n
    w_rp = _inverse_vol_weights(R)
    w_mv = _mv_weights(R.mean().values, R.cov().values)

    raw = {
        f"EW-{suffix}": portfolio_series(w_ew, R, f"EW-{suffix}"),
        f"RP-{suffix}": portfolio_series(w_rp, R, f"RP-{suffix}"),
        f"MV-{suffix}": portfolio_series(w_mv, R, f"MV-{suffix}"),
    }
    scaled = {k: scale_to_vol(v) for k, v in raw.items()}
    weights = pd.DataFrame({"EW": w_ew, "RP": w_rp, "MV": w_mv}, index=R.columns)
    return scaled, weights


def ewma_cov_path(rx: pd.DataFrame, lam: float = EWMA_LAMBDA) -> Dict[pd.Timestamp, np.ndarray]:
    """Zero-mean EWMA covariance, Sigma_t = (1-lam) X_t X_t' + lam Sigma_{t-1}.

    Sigma_0 is the sample covariance over the 1991-1994 holdout window (taken as
    Sigma at the end of December 1994). The returned dict maps each formation
    month t to Sigma_t, which already incorporates X_t.
    """
    hold = _slice(rx, HOLDOUT_START, HOLDOUT_END).dropna(how="any")
    cov = np.cov(hold.values, rowvar=False, ddof=1)
    out: Dict[pd.Timestamp, np.ndarray] = {HOLDOUT_END: cov.copy()}
    for ts, row in rx.loc[rx.index > HOLDOUT_END].iterrows():
        x = np.nan_to_num(row.values.astype(float), nan=0.0)
        cov = (1.0 - lam) * np.outer(x, x) + lam * cov
        out[ts] = cov.copy()
    return out


def expanding_mean_path(rx: pd.DataFrame) -> pd.DataFrame:
    """Expanding mean (incl. holdout); row t = mean of X_s for s <= t."""
    return rx.expanding(min_periods=1).mean()


def fama_macbeth(rx: pd.DataFrame, dr: pd.DataFrame, mom: pd.DataFrame,
                 ) -> Tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Fama-MacBeth predictive regressions, no intercept (equation 6).

    At each formation month t, regress X_{t+1} on (dr_t, mom_t) across the six
    currencies. Returns (gamma_t, phi_t) indexed by formation month and the
    expanding-average mean forecast mu^FM_t = gbar_t dr_t + pbar_t mom_t.
    """
    idx = rx.index
    gammas = pd.Series(index=idx, dtype=float)
    phis = pd.Series(index=idx, dtype=float)
    for i in range(len(idx) - 1):
        y = rx.iloc[i + 1].values
        X = np.column_stack([dr.iloc[i].values, mom.iloc[i].values])
        mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if mask.sum() < 3:
            continue
        b = _ols_no_const(y[mask], X[mask])
        gammas.iloc[i], phis.iloc[i] = float(b[0]), float(b[1])
    gbar = gammas.expanding(min_periods=1).mean()
    pbar = phis.expanding(min_periods=1).mean()
    mu_fm = dr.mul(gbar, axis=0) + mom.mul(pbar, axis=0)
    return gammas, phis, mu_fm


def fm_coef_table(gammas: pd.Series, phis: pd.Series,
                  start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Table: time-series average and t-statistic of the FM coefficients."""
    def col(x: pd.Series) -> Dict[str, float]:
        x = _slice(x, start, end).dropna()
        n = len(x)
        m, s = float(x.mean()), float(x.std(ddof=1))
        return {"Average coefficient": m,
                "t-stat": m / (s / np.sqrt(n)) if s > 0 else np.nan, "N": n}
    return pd.DataFrame({"gamma (carry)": col(gammas), "phi (momentum)": col(phis)})


def _ols_no_const(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """OLS slope(s) with no intercept (used for the Fama-MacBeth regression)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def ols_report(y: pd.Series, X: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """OLS of y on X (intercept added). Returns (coef/t-stat table, R^2)."""
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = df["y"].values
    Xv = np.column_stack([np.ones(len(df)), df[X.columns].values])
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    resid = yv - Xv @ beta
    n, k = Xv.shape
    sigma2 = float(resid @ resid) / (n - k)
    xtx_inv = np.linalg.inv(Xv.T @ Xv)
    se = np.sqrt(np.diag(sigma2 * xtx_inv))
    tval = beta / se
    tss = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / tss if tss > 0 else np.nan
    names = ["const"] + list(X.columns)
    tbl = pd.DataFrame({"Coefficient": beta, "t-stat": tval}, index=names)
    return tbl, r2


def fd_dr_correlation(fd: pd.DataFrame, dr: pd.DataFrame,
                      start: pd.Timestamp, end: pd.Timestamp) -> Tuple[float, pd.Series]:
    """Per-currency time-series corr(fd^i, dr^i); return (cross-sec avg, per-ccy)."""
    fds = _slice(fd, start, end)
    drs = _slice(dr, start, end)
    per = pd.Series({c: fds[c].corr(drs[c]) for c in CURRENCIES})
    return float(per.mean()), per


def ccv_portfolios(
    rx: pd.DataFrame,
    mu_exp: pd.DataFrame,
    mu_fm: pd.DataFrame,
    cov_path: Dict[pd.Timestamp, np.ndarray],
    target: float = TARGET_VOL,
) -> Dict[str, pd.Series | pd.DataFrame]:
    """Conditional mean-variance portfolios with constant 10% conditional vol.

    For each formation month t (Dec 1994 .. Nov 2024) the raw direction is
    w_raw = Sigma_t^-1 mu_t and k_t is chosen so the ex-ante annualised vol
    sqrt(w_raw' Sigma_t w_raw) equals the target: w_t = k_t w_raw. Returns are
    realised in t+1 (first return Jan 1995, 360 observations).
    """
    sig_m = target / np.sqrt(ANN)            # monthly target volatility
    idx = rx.index
    cols = list(rx.columns)
    wt_exp = pd.DataFrame(index=idx, columns=cols, dtype=float)
    wt_fm = pd.DataFrame(index=idx, columns=cols, dtype=float)
    ret_exp = pd.Series(index=idx, dtype=float, name="CCV-Exp")
    ret_fm = pd.Series(index=idx, dtype=float, name="CCV-FM")

    for i in range(len(idx) - 1):
        t, tn = idx[i], idx[i + 1]
        if t < HOLDOUT_END or tn > EVAL_END:
            continue
        cov = cov_path.get(t)
        if cov is None:
            continue
        inv = np.linalg.pinv(cov)
        x_next = rx.iloc[i + 1].values

        for mu_df, wt, ret in ((mu_exp, wt_exp, ret_exp), (mu_fm, wt_fm, ret_fm)):
            m = mu_df.iloc[i].values
            if not np.isfinite(m).all():
                continue
            w_raw = inv @ m
            var = float(w_raw @ cov @ w_raw)
            if var <= 0:
                continue
            w = (sig_m / np.sqrt(var)) * w_raw
            wt.loc[tn] = w
            ret.loc[tn] = float(np.nansum(w * x_next))

    return {"weights_exp": wt_exp, "weights_fm": wt_fm,
            "ret_exp": ret_exp, "ret_fm": ret_fm}


def _fmt(v: float, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{v:.{digits}f}"


def _save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_cumulative(series_map: Dict[str, pd.Series], name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for label, s in series_map.items():
        (1 + s.fillna(0)).cumprod().plot(ax=ax, label=label, lw=1.1)
    ax.set_title(title)
    ax.set_ylabel("Cumulative wealth ($1 initial)")
    ax.axhline(1.0, color="gray", lw=0.6, ls="--")
    ax.legend(loc="best", fontsize=8, ncols=2)
    ax.grid(True, alpha=0.3)
    _save_fig(fig, name)


def plot_weights_heatmap(weights: pd.DataFrame, name: str, title: str) -> None:
    """Crisp weight heatmap: one column per month, sharp cell edges (no blur).

    ``interpolation="nearest"`` keeps each monthly cell as a solid block (the
    default antialiased interpolation washes the transitions out), and the
    colour scale saturates at the largest absolute weight so the long/short
    legs are vivid rather than pale.
    """
    w = weights.dropna(how="all")
    M = w.T.values                                   # rows = currencies, cols = months
    vmax = float(np.nanmax(np.abs(M)))
    if not np.isfinite(vmax) or vmax == 0.0:
        vmax = 0.6
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest", origin="upper")
    ax.set_yticks(np.arange(len(w.columns)))
    ax.set_yticklabels(list(w.columns))
    step = max(1, len(w) // 8)
    xticks = np.arange(0, len(w), step)
    ax.set_xticks(xticks)
    ax.set_xticklabels([w.index[i].strftime("%Y") for i in xticks], rotation=0)
    ax.set_title(title)
    ax.set_xlabel("")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Weight", pad=0.02)
    _save_fig(fig, name)


def _num_macros(pairs: Dict[str, object]) -> str:
    lines = []
    for k, v in pairs.items():
        if isinstance(v, str):
            val = v
        elif isinstance(v, (int, np.integer)):
            val = str(int(v))
        elif isinstance(v, (float, np.floating)):
            val = _fmt(float(v), 3)
        else:
            val = str(v)
        lines.append(rf"\newcommand{{\{k}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def _tex_num(x: object, digits: int = 3) -> str:
    if isinstance(x, (int, float, np.floating, np.integer)):
        xf = float(x)
        if not np.isfinite(xf):
            return "--"
        if float(xf).is_integer():
            return str(int(xf))
        return f"{xf:.{digits}f}"
    return str(x)


def _latex_escape(s: str) -> str:
    repl = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}"}
    return "".join(repl.get(ch, ch) for ch in str(s))


# Auxiliary tables that should NOT consume a table number: the assignment only
# mandates four numbered tables (currencies, factors, portfolios, OOS). These
# supporting tables are rendered with an unnumbered \caption* and no \label.
UNNUMBERED_LABELS = {"tab:reg1", "tab:reg2", "tab:wccy", "tab:wfac", "tab:fm"}


def _latex_table_block(df: pd.DataFrame, caption: str, label: str) -> str:
    col_spec = "l" + "r" * df.shape[1]
    header = " & ".join([""] + [_latex_escape(c) for c in df.columns]) + r" \\"
    rows = []
    for idx, row in df.iterrows():
        cells = [_latex_escape(idx)] + [_tex_num(v) for v in row]
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    if label in UNNUMBERED_LABELS:
        caption_line = f"\\caption*{{{caption}}}\n"
    else:
        caption_line = f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
    return (
        "\\begin{table}[H]\n\\centering\n"
        f"{caption_line}"
        f"\\begin{{tabular}}{{{col_spec}}}\n\\toprule\n"
        f"{header}\n\\midrule\n{body}\n\\bottomrule\n"
        "\\end{tabular}\n\\end{table}\n"
    )


def _key(name: str) -> str:
    """LaTeX-command-safe key (letters only)."""
    return re.sub(r"[^A-Za-z]", "", name)


def _load_template(name: str, fallback: str = "") -> str:
    p = TEMPLATE_DIR / name
    if p.exists():
        return p.read_text()
    logger.warning("Template %s not found (expected at %s); using fallback.", name, p)
    return fallback


def write_report(macros: Dict[str, object],
                 table_blocks: list[Tuple[pd.DataFrame, str, str]]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "numbers.tex").write_text(_num_macros(macros))
    blocks = [_latex_table_block(df, cap, lab) for df, cap, lab in table_blocks]
    (REPORT_DIR / "tables.tex").write_text("\n\n".join(blocks))
    # Also dump each table to its own file so the body can place it next to the
    # relevant question, e.g. label "tab:currencies" -> "tab_currencies.tex".
    for (df, cap, lab), blk in zip(table_blocks, blocks):
        fname = lab.replace(":", "_") + ".tex"
        (REPORT_DIR / fname).write_text(blk)
    preamble = _load_template("report_preamble.tex", fallback=r"\documentclass{article}\begin{document}")
    body = _load_template("report_body.tex", fallback=r"\input{numbers.tex}\maketitle\input{tables.tex}\end{document}")
    (REPORT_DIR / "report.tex").write_text(preamble + body)
    return REPORT_DIR / "report.tex"


def compile_report(tex_path: Path) -> Path | None:
    tex_dir = tex_path.parent
    try:
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                cwd=tex_dir, check=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        logger.warning("pdflatex failed (%s). Leaving report.tex only.", exc)
        log_path = tex_dir / (tex_path.stem + ".log")
        if log_path.exists():
            log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
            err_lines = [ln for ln in log_txt.splitlines() if ln.startswith("!") or "Error" in ln or "Undefined" in ln]
            if err_lines:
                logger.warning("pdflatex errors (first 10):\n  %s", "\n  ".join(err_lines[:10]))
            logger.warning("Full log: %s", log_path)
        return None
    pdf = tex_dir / (tex_path.stem + ".pdf")
    if pdf.exists():
        shutil.copy(pdf, HERE / "report.pdf")
        return pdf
    return None


def main() -> None:
    spot, fwd, rates, from_real = load_data()
    data = compute_excess_returns(spot, fwd, rates)
    rx = data["excess_return"]
    dr = data["rate_diff"]
    mom = data["momentum"]
    fd = data["forward_discount"]

    # --- Sections 4-6: factor strategies -----------------------------------
    carry = build_carry(data)
    momentum = build_momentum(data)
    dollar = build_dollar(data)
    factors = pd.concat(
        {"CS-CARRY": carry["cs"], "TS-CARRY": carry["ts"],
         "CS-MOM": momentum["cs"], "TS-MOM": momentum["ts"],
         "DOLLAR": dollar["dollar"], "DOLLAR-CARRY": dollar["dollar_carry"]},
        axis=1,
    )[list(FACTOR_NAMES)]

    # --- Table 1 & Table 2 --------------------------------------------------
    cur_tbl = currency_summary_table(rx, data["rates_annual"], EVAL_START, EVAL_END)
    fac_tbl = perf_table({c: factors[c] for c in FACTOR_NAMES}, EVAL_START, EVAL_END)

    # --- Section 4c: fd vs dr correlation -----------------------------------
    fd_dr_avg, fd_dr_per = fd_dr_correlation(fd, dr, EVAL_START, EVAL_END)

    # --- Section 5b & 6b: regressions of TS-CARRY ---------------------------
    feval = _slice(factors, EVAL_START, EVAL_END)
    reg1_tbl, reg1_r2 = ols_report(feval["TS-CARRY"], feval[["CS-MOM", "TS-MOM"]])
    reg2_tbl, reg2_r2 = ols_report(feval["TS-CARRY"], feval[["CS-MOM", "TS-MOM", "DOLLAR"]])

    # --- Section 7: in-sample portfolios (scaled to 10% vol) ----------------
    ccy_ret, ccy_w = in_sample_portfolio_set(_slice(rx, EVAL_START, EVAL_END), "CCY")
    fac_ret, fac_w = in_sample_portfolio_set(_slice(factors, EVAL_START, EVAL_END), "FAC")
    port_ret = {**ccy_ret, **fac_ret}
    port_tbl = perf_table(port_ret, EVAL_START, EVAL_END)

    # --- Section 8: out-of-sample conditional MV portfolios -----------------
    cov_path = ewma_cov_path(rx)
    mu_exp = expanding_mean_path(rx)
    gammas, phis, mu_fm = fama_macbeth(rx, dr, mom)
    ccv = ccv_portfolios(rx, mu_exp, mu_fm, cov_path)
    oos_tbl = perf_table({"CCV-Exp": ccv["ret_exp"], "CCV-FM": ccv["ret_fm"]},
                         EVAL_START, EVAL_END)
    fm_tbl = fm_coef_table(gammas, phis, HOLDOUT_END, EVAL_END)

    # --- Figures ------------------------------------------------------------
    plot_cumulative({c: _slice(rx[c], EVAL_START, EVAL_END) for c in CURRENCIES},
                    "currencies_cumret", "Cumulative excess return (each currency vs USD)")
    plot_cumulative({c: _slice(factors[c], EVAL_START, EVAL_END) for c in FACTOR_NAMES},
                    "factors_cumret", "Cumulative factor returns")
    plot_cumulative({"CCV-Exp": _slice(ccv["ret_exp"], EVAL_START, EVAL_END),
                     "CCV-FM": _slice(ccv["ret_fm"], EVAL_START, EVAL_END),
                     "DOLLAR": _slice(dollar["dollar"], EVAL_START, EVAL_END),
                     "CS-CARRY": _slice(carry["cs"], EVAL_START, EVAL_END)},
                    "oos_cumret", "OOS cumulative wealth: CCV portfolios vs benchmarks")
    plot_weights_heatmap(_slice(carry["weights_cs"], EVAL_START, EVAL_END),
                         "cs_carry_weights", "Cross-sectional carry weights")

    # --- CSV dumps of every table ------------------------------------------
    for df, name in ((cur_tbl, "table1_currency_stats"), (fac_tbl, "table2_factor_stats"),
                     (port_tbl, "table3_portfolios"), (oos_tbl, "table4_oos"),
                     (reg1_tbl, "reg1_carry_on_mom"), (reg2_tbl, "reg2_carry_on_mom_dollar"),
                     (fm_tbl, "fm_coefficients"), (ccy_w, "is_weights_currencies"),
                     (fac_w, "is_weights_factors")):
        df.to_csv(TBL_DIR / f"{name}.csv")

    # --- Macros for the report prose ---------------------------------------
    def cell(df: pd.DataFrame, row: str, col: str) -> float:
        return float(df.loc[row, col]) if (row in df.index and col in df.columns) else float("nan")

    mac: Dict[str, object] = {
        "SampleStart": str(EVAL_START.date()), "SampleEnd": str(EVAL_END.date()),
        "EwmaLambda": "0.97", "TargetVol": "10", "DataSource": "real" if from_real else "synthetic",
        "FdDrCorr": fd_dr_avg,
        "RegOneAlphaT": cell(reg1_tbl, "const", "t-stat"), "RegOneRtwo": reg1_r2,
        "RegTwoAlphaT": cell(reg2_tbl, "const", "t-stat"),
        "RegTwoDollarCoef": cell(reg2_tbl, "DOLLAR", "Coefficient"),
        "RegTwoDollarT": cell(reg2_tbl, "DOLLAR", "t-stat"), "RegTwoRtwo": reg2_r2,
        "FmGamma": cell(fm_tbl, "Average coefficient", "gamma (carry)"),
        "FmGammaT": cell(fm_tbl, "t-stat", "gamma (carry)"),
        "FmPhi": cell(fm_tbl, "Average coefficient", "phi (momentum)"),
        "FmPhiT": cell(fm_tbl, "t-stat", "phi (momentum)"),
    }
    for c in CURRENCIES:
        mac[f"Mu{c}"] = cell(cur_tbl, "Avg excess return (ann. %)", c)
        mac[f"Sr{c}"] = cell(cur_tbl, "Sharpe ratio", c)
        mac[f"T{c}"] = cell(cur_tbl, "t-stat", c)
    for f in FACTOR_NAMES:
        k = _key(f)
        mac[f"Mu{k}"] = cell(fac_tbl, "Mean (ann. %)", f)
        mac[f"T{k}"] = cell(fac_tbl, "t-stat", f)
        mac[f"Sd{k}"] = cell(fac_tbl, "Std (ann. %)", f)
        mac[f"Sr{k}"] = cell(fac_tbl, "Sharpe", f)
    for p in port_ret:
        k = _key(p)
        mac[f"Mu{k}"] = cell(port_tbl, "Mean (ann. %)", p)
        mac[f"T{k}"] = cell(port_tbl, "t-stat", p)
        mac[f"Sr{k}"] = cell(port_tbl, "Sharpe", p)
    for o in ("CCV-Exp", "CCV-FM"):
        k = _key(o)
        mac[f"Mu{k}"] = cell(oos_tbl, "Mean (ann. %)", o)
        mac[f"T{k}"] = cell(oos_tbl, "t-stat", o)
        mac[f"Sd{k}"] = cell(oos_tbl, "Std (ann. %)", o)
        mac[f"Sr{k}"] = cell(oos_tbl, "Sharpe", o)

    table_blocks = [
        (cur_tbl, "Summary statistics: currency excess returns (1995--2024)", "tab:currencies"),
        (fac_tbl, "Performance of FX factor strategies (1995--2024)", "tab:factors"),
        (reg1_tbl, f"TS-CARRY on momentum factors; $R^2={reg1_r2:.3f}$", "tab:reg1"),
        (reg2_tbl, f"TS-CARRY on momentum and DOLLAR; $R^2={reg2_r2:.3f}$", "tab:reg2"),
        (port_tbl, "In-sample portfolios scaled to 10\\% annual volatility", "tab:portfolios"),
        (ccy_w, "In-sample EW / RP / MV weights: currencies", "tab:wccy"),
        (fac_w, "In-sample EW / RP / MV weights: factors", "tab:wfac"),
        (fm_tbl, "Fama--MacBeth coefficient summary (1995--2024)", "tab:fm"),
        (oos_tbl, "Out-of-sample conditional MV portfolios (1995--2024)", "tab:oos"),
    ]
    report_path = write_report(mac, table_blocks)
    compiled = compile_report(report_path)
    logger.info("Data source: %s", "real (WRDS/CSV)" if from_real else "SYNTHETIC fallback")
    logger.info("Report LaTeX: %s", report_path)
    logger.info("Report PDF:   %s", compiled or "(pdflatex unavailable --- report.tex only)")
    logger.info("Table 1 (currencies):\n%s", cur_tbl.to_string())
    logger.info("Table 2 (factors):\n%s", fac_tbl.to_string())
    logger.info("Table 3 (portfolios):\n%s", port_tbl.to_string())
    logger.info("Table 4 (OOS):\n%s", oos_tbl.to_string())
    logger.info("Reg1 (TS-CARRY~MOM) R2=%.4f:\n%s", reg1_r2, reg1_tbl.to_string())
    logger.info("Reg2 (TS-CARRY~MOM+DOLLAR) R2=%.4f:\n%s", reg2_r2, reg2_tbl.to_string())
    logger.info("Fama-MacBeth:\n%s", fm_tbl.to_string())
    logger.info("fd/dr correlation (avg of 6): %.4f\n%s", fd_dr_avg, fd_dr_per.to_string())


if __name__ == "__main__":
    main()
