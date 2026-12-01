# Financial Contagion with Multivariate Hawkes Processes

Do extreme losses at one bank make extreme losses at other banks more likely? If so, in which direction does the effect flow, how fast does it fade, and does knowing that improve forecasts?

This project treats each bank's extreme-loss days as a **self- and mutually-exciting point process** (a multivariate Hawkes process). It estimates the full contagion network by maximum likelihood, tests it against simpler models in and out of sample, and tracks systemic fragility through time. The data are **10 major US and European banks, 2000–2015**, a period that covers the dot-com bust, the 2008 crisis and the euro crisis.

![Estimated contagion network](results/real/contagion_network.png)

## Key findings (real data)

| Model | Params | Log-lik | AIC | Out-of-sample log-lik (2011-03 → 2015) |
|---|---|---|---|---|
| Poisson (no clustering) | 10 | −8347.6 | 16715.2 | −2076.6 |
| Hawkes, self-excitation only | 40 | −7231.3 | 14542.6 | −1800.9 |
| **Hawkes, full contagion network** | 130 | **−6551.0** | **13362.0** | **−1650.6** |

1. **Losses cluster strongly, and across banks.** The likelihood-ratio test for cross-bank contagion over self-excitation alone gives LR = 1361 on 90 df (p ≈ 10⁻²²⁶). Fitted on 2000 to March 2011, the full model forecasts the euro-crisis period (March 2011 to 2015) better than Poisson by 0.90 nats per event and better than self-excitation alone by 0.32 nats per event.
2. **The system is close to critical.** The spectral radius of the branching matrix is 0.92. On the model's reading, about 86–98% of each bank's extreme-loss days are triggered by earlier losses rather than by outside news. Treat this as an upper bound, because the model also attributes slow-moving volatility regimes to excitation (see Limitations).
3. **Two speeds of transmission.** A European loss at the London close predicts a US loss **the same day** (half-life ≈ 0.14 trading days). US losses feed into Europe **the next day** (half-life ≈ 2–7 days). Within each region, clustering lasts much longer (half-life about 2–6 weeks), which reflects crisis regimes.
4. **Most of the cross-bank forecasting value is in the same-day transatlantic channel.** With next-day-only effects (`--timing day`), contagion still improves in-sample fit, but it adds only 0.014 nats per event out of sample over self-excitation (see Robustness). Lagged *cross-bank* effects carry little extra predictive information beyond each bank's own recent losses.
5. **Fragility spikes into the 2008 crisis.** Rolling 3-year estimates of the spectral radius rise from about 0.65 (2006) to above 1 (super-critical) through 2008, then settle near 0.9 during the euro crisis. Mean US→Europe contagion peaks in early 2009.

![Rolling systemic fragility](results/rolling/rolling_contagion.png)

![Estimated branching matrix](results/real/branching_matrix.png)

## Model

For bank *i*, the conditional intensity of an extreme-loss event (roughly, its probability per day given the history so far) is

$$
\lambda_i(t) = \mu_i + \sum_j \alpha_{ij}\,\beta_{ij} \sum_{t_k^j < t} e^{-\beta_{ij} (t - t_k^j)}
$$

| Parameter | Meaning |
|---|---|
| $\mu_i$ | baseline rate of "exogenous" shocks |
| $\alpha_{ij}$ | **branching ratio**: expected number of bank-*i* events directly triggered by one bank-*j* event. Off-diagonal = contagion, diagonal = self-excitation |
| $\beta_{ij}$ | decay speed; half-life = $\ln 2/\beta_{ij}$. On real data there is one decay per (target bank, source region), so a fast transatlantic effect and slower within-region clustering can coexist |

The quantities derived from the fit:

- **Spectral radius** of $\alpha$, which must be below 1 for the process to be stationary. Values near 1 indicate a fragile system.
- **Endogeneity**: $1 - \mu_i / \bar\lambda_i$, with $\bar\lambda = (I-\alpha)^{-1}\mu$.
- **Systemic importance** (column sums of $\alpha$, i.e. shocks a bank transmits) and **vulnerability** (row sums, i.e. shocks it receives).

### From prices to events

An **event** is a day on which a bank's log return is in its worst 5%. Daily data cannot say exactly when within a day a loss happened, so events are placed at each market's **closing time** (Europe about 16:30 London, US about 21:00 London). Two rules follow from that:

- Same-region, same-day losses share a timestamp and do **not** excite each other. They are treated as a common shock, not contagion.
- A European loss can excite a same-day US loss, while a US loss reaches Europe from the next trading day.

`--timing day` (next-day effects only) and `--timing jitter` are available for comparison.

## What's implemented (from scratch: NumPy, SciPy and Numba)

- **Exact simulation** by Ogata's thinning algorithm.
- **O(N·D) log-likelihood** using the exponential-kernel recursion, with correct handling of tied timestamps, JIT-compiled with Numba. A 10-bank, 16-year fit takes a few seconds.
- **Maximum-likelihood estimation** that exploits the fact that the likelihood separates by target bank. It uses positivity constraints and deterministic multi-start L-BFGS-B, because a single random start can get stuck at the degenerate "no excitation" optimum.
- **Grouped decay rates** (one β per target and source group).
- **Standard errors** from a numerical Hessian, with boundary estimates ($\alpha = 0$) flagged.
- **Nested model tests**: Poisson, then self-excitation only, then full contagion, compared with AIC/BIC and a likelihood-ratio test.
- **Out-of-sample evaluation**: fit on the first 70% of the sample, then score the log-likelihood on the remaining 30%.
- **Goodness of fit** via the time-rescaling theorem, with KS tests and Q–Q plots.
- A **Monte Carlo recovery study**, **rolling-window estimation** and a **robustness grid**.
- 7 unit tests (`pytest`).

## Robustness

| Specification | Events | Spectral radius | AIC gain from contagion | OOS gain vs Poisson | OOS gain vs self-only |
|---|---|---|---|---|---|
| **Baseline** (close timing, q = 5%, decay by region) | 2090 | 0.92 | 1181 | 0.899 | 0.317 |
| Next-day effects only (`--timing day`) | 2090 | 0.93 | 127 | 0.596 | 0.014 |
| Single decay per bank | 2090 | 0.83 | 712 | 0.750 | 0.168 |
| q = 2.5% (more extreme losses) | 1050 | 0.92 | 625 | 1.122 | 0.126 |
| No look-ahead thresholds (expanding quantile) | 1839 | 0.93 | 1079 | 0.876 | 0.291 |
| Crisis only, 2007–2009 | 390 | 1.03 | 173 | −0.019 | 0.305 |

OOS gains are in nats per test event. Clustering (Hawkes vs Poisson) is robust in every specification. How much cross-bank contagion is worth depends mainly on whether same-day transatlantic effects are allowed. The crisis-only sample is short and its test window falls in a calmer period, so Poisson does about as well there.

## Validation on simulated data

Before touching real data, I checked that the estimator recovers a known network. The ground truth was 6 banks in two regions over 5,000 days, with each bank having an event on about 5% of days.

- Over 50 replications, the mean absolute bias in α is 0.005 and the RMSE is 0.031. Median relative bias is within ±6% for every β and μ.
- 89% of true links are detected (α > 0.02), and 84% of true zero links are estimated as approximately zero.
- On a single sample, the KS tests do not reject the true model (p from 0.68 to 0.98), while Poisson is rejected for every series (p < 0.002).

![Parameter recovery](results/simulation/recovery.png)

## Limitations

- **Predictive, not causal.** A same-day Europe→US link can be news that reaches both markets and is priced in London first. Excitation measures Granger-type predictability.
- **Exponential kernels and a constant baseline.** Persistent volatility regimes get absorbed into long-memory excitation, which inflates endogeneity. KS tests still reject the model for the US banks (p < 0.02), while all six European banks pass at 1% (five of them at 5%). Natural fixes are a time-varying baseline or power-law kernels.
- **Daily resolution.** Intraday data would identify the direction of contagion within a day.
- **Data end in 2015** (see Data). Re-running with Yahoo Finance data extends the sample to the SVB and Credit Suisse episodes of 2023.

## Data

`data/bank_prices.csv` holds daily adjusted closing prices for JPM, BAC, C, GS, HSBA.L, BARC.L, LLOY.L, BNP.PA, DBK.DE and SAN.MC, from 2000-01-03 to 2015-12-31. They are extracted from the S&P 500, FTSE 100 and EURO STOXX 50 constituent datasets in the [`qrmdata`](https://github.com/cran/qrmdata) R package (Hofert & Hornik), which accompanies *Quantitative Risk Management* (McNeil, Frey & Embrechts). To rebuild the file:

```bash
git clone --depth 1 https://github.com/cran/qrmdata
python scripts/qrmdata_to_csv.py qrmdata/data data/bank_prices.csv
```

## Point-and-click app

**Windows:** double-click `launch_app.bat`. The first run installs everything, which takes a few minutes. After that, the app opens in your browser in seconds.

**Mac/Linux:** run `pip install -r requirements.txt`, then `streamlit run app.py`.

In the app you can:
- choose bundled data, a fresh Yahoo Finance download or your own CSV;
- pick the banks, the period and the crash threshold;
- switch between the timing conventions and turn on rolling fragility;
- view the network, the matrix, crash risk over time, the model comparison and the diagnostics;
- download the figures and `results.json`.

## Reproduce

```bash
pip install -r requirements.txt
python run_real_data.py --csv data/bank_prices.csv          # main study      -> results/real/
python run_rolling.py                                       # rolling fragility -> results/rolling/
python scripts/robustness.py data/bank_prices.csv results/robustness
python run_simulation.py                                    # validation      -> results/simulation/
python -m pytest -q

# fresh data to today from Yahoo Finance (needs internet)
python run_real_data.py --start 2005-01-01
python run_real_data.py --subperiod 2022-06-01 2023-12-31   # SVB / Credit Suisse
```

## Project layout

```
hawkes/
  model.py      Hawkes process: simulate, log-likelihood, fit, SEs, residuals, diagnostics
  analysis.py   end-to-end study: model comparison, LR test, out-of-sample test, figures
  data.py       prices -> extreme-loss event times (timing conventions)
  plots.py      heatmap, network, intensity, Q-Q and recovery figures
app.py               point-and-click app (Streamlit); launch_app.bat starts it on Windows
run_real_data.py     real-data study
run_rolling.py       rolling-window spectral radius and cross-region contagion
run_simulation.py    simulation and Monte Carlo recovery
scripts/             data builder and robustness grid
data/                bank price panel
results/             all outputs (figures, results.json, summary.txt)
tests/               pytest unit tests
```

## References

- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*.
- Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Trans. Information Theory*.
- Aït-Sahalia, Y., Cacho-Diaz, J. & Laeven, R. (2015). Modeling financial contagion using mutually exciting jump processes. *Journal of Financial Economics*.
- Bacry, E., Mastromatteo, I. & Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and Liquidity*.
- Filimonov, V. & Sornette, D. (2012). Quantifying reflexivity in financial markets. *Physical Review E*.
