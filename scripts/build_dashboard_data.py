"""
Turn the study's outputs into the data files behind the results dashboard.

Run after run_real_data.py, run_rolling.py and scripts/robustness.py:
    python scripts/build_dashboard_data.py
Writes dashboard_data/*.json, each {rows, meta}, where meta carries this
script's own text so every number on the dashboard can be traced to code.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "dashboard_data")
CODE = open(os.path.abspath(__file__), encoding="utf-8").read()

import sys
sys.path.insert(0, ROOT)
from hawkes.data import DEFAULT_TICKERS, EUROPE_SUFFIXES, extreme_loss_events, load_prices_csv  # noqa: E402

SPEC_LABELS = [
    "Baseline (close timing, worst 5%, decay by region)",
    "Next-day effects only",
    "Single decay per bank",
    "Worst 2.5% of days",
    "No look-ahead thresholds",
    "Crisis only, 2007-2009",
]


def write(name, rows, inputs):
    os.makedirs(OUT, exist_ok=True)
    meta = [{"label": "build_dashboard_data.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump({"rows": rows, "meta": meta}, f, allow_nan=False)
    print(f"{name}: {len(rows)} rows")


def clean(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return float(x)


def main():
    res = json.load(open(os.path.join(ROOT, "results/real/results.json")))
    prices = load_prices_csv(os.path.join(ROOT, "data/bank_prices.csv"))
    times, marks, T, cols, dates = extreme_loss_events(prices, q=0.05)
    names = [DEFAULT_TICKERS.get(c, c) for c in cols]
    region = ["Europe" if c.endswith(EUROPE_SUFFIXES) else "US" for c in cols]
    mc, oos = res["model_comparison"], res["out_of_sample"]
    inp = ["results/real/results.json", "data/bank_prices.csv"]

    # headline figures
    oos_start = dates[int(np.ceil(oos["train_days"]))]
    write("headline", [{
        "period_start": str(dates[0].date()), "period_end": str(dates[-1].date()),
        "banks": len(cols), "crash_days": res["n_events"],
        "spectral_radius": res["spectral_radius"],
        "lr_stat": mc["lr_test_contagion"]["stat"], "lr_df": mc["lr_test_contagion"]["df"],
        "lr_p": mc["lr_test_contagion"]["p_value_conservative"],
        "oos_start": str(oos_start.date()),
        "oos_gain_vs_poisson": oos["gain_per_event_vs_poisson"],
        "oos_gain_vs_self_only": oos["gain_per_event_vs_self_only"],
    }], inp)

    # model comparison
    labels = {"poisson": "No clustering (Poisson)", "hawkes_self_only": "Own crashes only",
              "hawkes_full": "Full contagion network"}
    write("models", [{"model": labels[k], "parameters": mc[k]["k"], "log_likelihood": mc[k]["loglik"],
                      "aic": mc[k]["aic"], "oos_log_likelihood": oos["loglik"][k]}
                     for k in ["poisson", "hawkes_self_only", "hawkes_full"]], inp)

    # one row per bank
    rows = []
    for i, (c, n) in enumerate(zip(cols, names)):
        rows.append({"bank": n, "ticker": c, "region": region[i],
                     "crash_days": res["events_per_asset"][n],
                     "baseline_rate": res["mu"][i],
                     "endogeneity": res["endogeneity"][n],
                     "self_excitation": res["alpha"][i][i],
                     "transmits": res["systemic_out_strength"][n],
                     "receives": res["vulnerability_in_strength"][n],
                     "half_life_days": res["effective_half_life_days"][n],
                     "fit_p_value": res["ks_pvalues"]["hawkes_full"][n]})
    write("banks", rows, inp)

    # one row per (target, source) link
    A, SE, HL = np.array(res["alpha"]), res["alpha_se"], np.array(res["half_life_matrix_days"])
    rows = []
    for i in range(len(cols)):
        for j in range(len(cols)):
            se = clean(SE[i][j])
            rows.append({"link": f"{names[j]} -> {names[i]}", "source": names[j], "target": names[i],
                         "source_region": region[j], "target_region": region[i],
                         "alpha": float(A[i, j]), "std_error": se,
                         "significant": bool(se is not None and se > 0 and A[i, j] / se > 1.96),
                         "half_life_days": float(HL[i, j]), "self": i == j})
    write("links", rows, inp)

    # crash days per month and region
    day = np.floor(times).astype(int)
    df = pd.DataFrame({"month": dates[np.clip(day, 0, len(dates) - 1)].to_period("M").astype(str),
                       "region": np.array(region)[marks]})
    months = pd.period_range(dates[0], dates[-1], freq="M").astype(str)
    counts = df.groupby(["month", "region"]).size().unstack(fill_value=0).reindex(months, fill_value=0)
    write("monthly", [{"month": m, "us": int(r.get("US", 0)), "europe": int(r.get("Europe", 0))}
                      for m, r in counts.iterrows()], inp)

    # rolling windows
    roll = pd.read_csv(os.path.join(ROOT, "results/rolling/rolling.csv"))
    write("rolling", [{"window_start": r.start, "window_end": r.end, "crash_days": int(r.n_events),
                       "spectral_radius": r.spectral_radius, "us_to_europe": r.us_to_eu,
                       "europe_to_us": r.eu_to_us} for r in roll.itertuples()],
          ["results/rolling/rolling.csv"])

    # robustness grid
    rows = []
    for k, label in enumerate(SPEC_LABELS):
        r = json.load(open(os.path.join(ROOT, f"results/robustness/spec{k}/results.json")))
        m, o = r["model_comparison"], r["out_of_sample"]
        rows.append({"specification": label, "crash_days": r["n_events"],
                     "spectral_radius": r["spectral_radius"],
                     "aic_gain_from_contagion": m["hawkes_self_only"]["aic"] - m["hawkes_full"]["aic"],
                     "oos_gain_vs_poisson": o["gain_per_event_vs_poisson"],
                     "oos_gain_vs_self_only": o["gain_per_event_vs_self_only"]})
    write("robustness", rows, [f"results/robustness/spec{k}/results.json" for k in range(6)])


if __name__ == "__main__":
    main()
