"""
Rolling-window contagion: re-estimate the Hawkes model on moving windows
and track the spectral radius of the branching matrix (how close the banking
system is to self-sustaining cascades) and cross-Atlantic contagion.

Events are defined inside each window by that window's own loss quantile, so
every window has the same number of events per bank (q x window length).
That keeps each fit equally well identified and makes the spectral radius
measure how *clustered* tail days are, not how many there are.
A spectral radius above 1 in a finite window means a locally explosive
(super-critical) regime, typically at the onset of a crisis.

    python run_rolling.py --csv data/bank_prices.csv --window 750 --step 63
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hawkes.data import EUROPE_SUFFIXES, extreme_loss_events, load_prices_csv
from hawkes.model import MultivariateHawkes
from hawkes import plots


def main(a):
    prices = load_prices_csv(a.csv).ffill().dropna()
    cols = list(prices.columns)
    dates = prices.index[1:]
    T = len(dates)
    groups = [1 if c.endswith(EUROPE_SUFFIXES) else 0 for c in cols]
    D = len(cols)
    rows = []
    for start in np.arange(0, T - a.window + 1, a.step):
        end = start + a.window
        # window prices include the day before the first return
        t, m, _, _, _ = extreme_loss_events(prices.iloc[start:end + 1], q=a.q)
        sel = np.ones(len(t), bool)
        f = MultivariateHawkes().fit(t, m, T=a.window, D=D, compute_se=False, beta_groups=groups)
        off = f.alpha * (1 - np.eye(D))
        rows.append({
            "start": str(dates[int(start)].date()),
            "end": str(dates[min(int(end), len(dates) - 1)].date()),
            "mid": str(dates[int(start + a.window / 2)].date()),
            "n_events": int(sel.sum()),
            "spectral_radius": f.spectral_radius,
            "cross_share": float(off.sum() / max(f.alpha.sum(), 1e-12)),
            "us_to_eu": float(f.alpha[np.ix_(np.array(groups) == 1, np.array(groups) == 0)].mean()),
            "eu_to_us": float(f.alpha[np.ix_(np.array(groups) == 0, np.array(groups) == 1)].mean()),
        })
        print(f"{rows[-1]['start']} -> {rows[-1]['end']}: {rows[-1]['n_events']:4d} events, "
              f"spectral radius {f.spectral_radius:.2f}")
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(f"{a.out}/rolling.csv", index=False)

    # plot at the window END: the value is what you could have estimated on that date
    mid = pd.to_datetime(df["end"])
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    cap = 2.5
    rho = df["spectral_radius"].clip(upper=cap)
    axs[0].plot(mid, rho, color=plots.SERIES[0], lw=2, marker="o", ms=5)
    over = df["spectral_radius"] > cap
    if over.any():
        x0 = mid[over].iloc[0]
        axs[0].annotate(f"off scale, peak {df['spectral_radius'].max():.1f}", (x0, cap),
                        xytext=(-8, -2), textcoords="offset points", ha="right",
                        fontsize=8, color=plots.TEXT2, va="top")
    axs[0].axhline(1, color=plots.TEXT2, lw=1, ls="--")
    axs[0].text(mid.iloc[0], 1.01, "critical (self-sustaining cascades)", color=plots.TEXT2,
                fontsize=8, va="bottom")
    axs[0].set_ylabel("spectral radius of alpha")
    axs[0].set_title(f"Systemic fragility over rolling {a.window}-day windows "
                     f"(plotted at window end)", loc="left")
    axs[1].plot(mid, df["us_to_eu"], color=plots.SERIES[0], lw=2, marker="o", ms=5, label="US → Europe")
    axs[1].plot(mid, df["eu_to_us"], color=plots.SERIES[1], lw=2, marker="s", ms=5, label="Europe → US")
    axs[1].set_ylabel("mean cross-region alpha")
    axs[1].set_title("Cross-Atlantic contagion", loc="left")
    axs[1].legend(frameon=False, loc="upper left")
    for ax in axs:
        for d, lab in [("2008-09-15", "Lehman"), ("2011-08-05", "US downgrade /\nEuro crisis")]:
            ax.axvline(pd.Timestamp(d), color=plots.TEXT2, lw=0.8, ls=":")
        ax.set_ylim(bottom=0)
    axs[0].set_ylim(0, cap * 1.04)
    axs[0].text(pd.Timestamp("2008-09-15"), 0.06, " Lehman", fontsize=8, color=plots.TEXT2)
    axs[0].text(pd.Timestamp("2011-08-05"), 0.06, " Euro crisis", fontsize=8, color=plots.TEXT2)
    fig.savefig(f"{a.out}/rolling_contagion.png")
    plt.close(fig)
    with open(f"{a.out}/rolling.json", "w") as fh:
        json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/bank_prices.csv")
    ap.add_argument("--window", type=int, default=750, help="window length in trading days")
    ap.add_argument("--step", type=int, default=63)
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--out", default="results/rolling")
    main(ap.parse_args())
