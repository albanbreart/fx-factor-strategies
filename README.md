# FX Factor Strategies in the G10 Cross-Section

Carry, momentum and dollar factors on G10 currency excess returns, 1995–2024, with in-sample
mean-variance portfolios and out-of-sample conditional mean-variance allocation.

**Headline: individual currencies earn nothing. Carry does. Momentum does not.**

*EPFL — MSc Financial Engineering, Investments (Spring 2026). Python, WRDS Datastream, FRED.*

---

## Results

Six G10 currencies against the USD (AUD, CAD, EUR, GBP, JPY, NZD). Evaluation sample
Jan 1995 – Dec 2024, 360 monthly observations; 1991–1994 held out to initialise the
out-of-sample estimators.

### 1. No single currency is a trade

| | AUD | CAD | EUR | GBP | JPY | NZD |
|---|---:|---:|---:|---:|---:|---:|
| Excess return (ann. %) | 1.41 | 0.33 | −0.89 | 0.10 | −3.30 | 2.26 |
| *t*-stat | 0.66 | 0.23 | −0.53 | 0.07 | −1.69 | 1.01 |
| Sharpe | 0.12 | 0.04 | −0.10 | 0.01 | −0.31 | 0.18 |

Not one of the six is statistically distinguishable from zero over thirty years. Whatever
return exists in this asset class is not in the individual currencies — it is in the
cross-sectional structure between them.

![Cumulative currency excess returns](assets/currencies_cumret.png)

### 2. Carry is the only factor that survives

| | CS-CARRY | TS-CARRY | CS-MOM | TS-MOM | DOLLAR | DOLLAR-CARRY |
|---|---:|---:|---:|---:|---:|---:|
| Mean (ann. %) | **3.69** | **2.77** | 0.24 | 1.56 | −0.01 | 2.13 |
| *t*-stat | **2.17** | **2.57** | 0.15 | 1.29 | −0.01 | 1.54 |
| Sharpe | **0.40** | **0.47** | 0.03 | 0.24 | 0.00 | 0.28 |

Both carry constructions are significant at 5%. **Momentum is not** — the cross-sectional
version is indistinguishable from zero (*t* = 0.15), and the time-series version does not
reach significance either. The dollar factor is exactly nothing.

This is worth stating plainly because it cuts against the equity intuition: momentum is one of
the most robust anomalies in equities, and it does not transfer to G10 FX over this sample.
The result is reported as found, not buried.

![Cumulative factor returns](assets/factors_cumret.png)

The cross-sectional carry weights show what the strategy is actually doing month to month —
long the high-yielders, short the low-yielders, with the composition rotating as rate
differentials move. The JPY short is close to structural over the sample, which is also where
the crash risk lives.

![Cross-sectional carry weights](assets/cs_carry_weights.png)

### 3. Building portfolios from factors beats building them from currencies

All portfolios scaled to 10% annualised volatility, so Sharpe ratios are directly comparable.

| | EW-CCY | RP-CCY | MV-CCY | EW-FAC | RP-FAC | MV-FAC |
|---|---:|---:|---:|---:|---:|---:|
| Mean (ann. %) | −0.02 | −0.10 | 4.65 | 4.08 | 4.15 | **5.99** |
| *t*-stat | −0.01 | −0.06 | 2.55 | 2.24 | 2.28 | **3.28** |
| Sharpe | 0.00 | −0.01 | 0.47 | 0.41 | 0.42 | **0.60** |

Equal-weight and risk-parity applied to raw currencies return nothing, which follows directly
from result 1. Mean-variance at currency level recovers a Sharpe of 0.47 — but it is doing so
by *implicitly rediscovering the factor structure*, taking long/short positions that resemble
carry. Building the same optimiser on explicit factors reaches 0.60, because the factors are
already conditional and dynamic while the currencies are static holdings.

### 4. Out-of-sample, how you forecast the mean is everything

Conditional mean-variance, `w_t = k_t Σ_t⁻¹ μ_t`, with a RiskMetrics EWMA covariance
(λ = 0.97) and two competing mean forecasts:

| | CCV-Exp | CCV-FM |
|---|---:|---:|
| Mean (ann. %) | 2.25 | **7.37** |
| *t*-stat | 1.04 | **3.37** |
| Sharpe | 0.19 | **0.62** |

An expanding-window sample mean (CCV-Exp) produces a Sharpe of 0.19 — the estimator is too
noisy to be useful. Replacing it with a Fama–MacBeth forecast, which regresses next-month
excess returns on the interest differential and the 12-month momentum signal, lifts it to
0.62 **out of sample**.

The covariance estimator is identical in both columns. The entire difference comes from the
mean forecast, which is the well-known weak point of mean-variance optimisation — and here it
is quantified rather than asserted.

![Out-of-sample cumulative returns](assets/oos_cumret.png)

---

## What is mine in this repository

This was a four-person coursework project: **Alban Bréart de Boisanger, Eloi Dumazy,
Arthur Gavignet, Matthias Quin**.

The code published here — `fx_factor_project.py`, the full pipeline from raw data to tables and
figures — is mine. The written report was a collective deliverable and is **not** included here,
along with the assignment brief, since neither is mine alone to publish.

---

## Method

- **Excess return.** `X^i_{t+1} = (S^i_{t+1}/S^i_t)(1 + r^i_t) − (1 + r^US_t)`, with monthly
  decimal rates. Spot and 1-month forwards from WRDS Datastream (`ds2fxrate`), normalised to
  USD per unit of foreign currency; 1-month rates from FRED (OECD MEI `IRSTCI01`), with the
  German overnight rate standing in for the Euro Area before 1999.
- **Carry.** Cross-sectional rank weights on the interest differential Δr (gross \$1 long /
  \$1 short); time-series weights `sign(Δr)/N`.
- **Momentum.** Signal `s_{t−12,t} = S_t/S_{t−12} − 1`, same two weighting schemes.
- **Dollar.** Equal-weight long basket; DOLLAR-CARRY multiplies it by `sign(avg Δr)`.
- **In-sample portfolios.** Equal-weight, risk-parity (`w ∝ 1/σ̂`) and mean-variance
  (`w ∝ Σ̂⁻¹μ̂`), each on the six currencies and the six factors, scaled to 10% annualised vol.
- **Out-of-sample.** EWMA covariance (λ = 0.97, zero-mean) initialised on the 1991–1994
  holdout; mean forecast either expanding-sample or Fama–MacBeth from monthly no-intercept
  cross-sectional regressions with expanding-average loadings; `k_t` targets 10% vol.
- **CIP check.** The correlation between the forward discount and the interest differential is
  0.82 — covered interest parity holds, and falls short of 1 because of the cross-currency
  basis and timing mismatches between the two data sources.

---

## Limitations

Stated because they bound what the numbers mean, not as a disclaimer.

- **No transaction costs.** This is the binding one. The cross-sectional strategies rebalance
  monthly across all six currencies. G10 FX spreads are small, but a gross Sharpe of 0.40 on
  CS-CARRY is not a net Sharpe of 0.40, and the ranking between strategies could move.
- **N = 6 is a thin cross-section.** Rank-based weights are coarse with six assets; the CS/TS
  distinction carries less information than it would on a larger universe.
- **Estimation is out-of-sample, design is not.** The factor set is taken from the literature,
  which already knows carry works in G10 FX. Nothing here re-earns that discovery.
- **λ = 0.97 is the RiskMetrics convention, not a tuned value.** That protects against
  overfitting, but it also means no sensitivity analysis was run on it.
- **No crash analysis.** Carry is known for negative skew and crash risk. The sample spans
  2008, but the strategy is not stress-tested by regime.

---

## Reproducing

```bash
pip install -r requirements.txt

# Real data — the path that produced the numbers above. Needs WRDS credentials.
FX_USE_WRDS=1 python3 fx_factor_project.py

# Or drop month-end CSVs (fx_spot.csv, fx_forward.csv, rates.csv) next to the script.
python3 fx_factor_project.py
```

Without either, the script generates a CIP-consistent **synthetic** panel so the pipeline still
runs end to end — the log says `SYNTHETIC` and the numbers will not match this README.

WRDS Datastream data is licensed and is deliberately not redistributed here; `.gitignore`
blocks the CSVs so they cannot be committed by accident. Every result table in
`outputs/tables/` is the real WRDS run.

The report-compilation step expects LaTeX templates that are not published here (see *What is
mine* above). The script handles their absence: it logs a warning and falls back to a minimal
document skeleton, so the analysis, the tables and the figures are unaffected.

## Layout

```
fx_factor_project.py        the full pipeline, raw data → tables and figures
outputs/tables/*.csv        every table, as produced by the real WRDS run
outputs/figures/*.pdf       vector figures
assets/*.png               the same figures, rendered for this README
```
