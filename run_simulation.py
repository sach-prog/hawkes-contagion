"""
Simulation study: does the estimator recover a known contagion structure?

Ground truth: six banks in two regions (time unit = trading days).
  * strong contagion inside each region
  * US -> Europe spillover stronger than Europe -> US
  * one "hub" bank (US-A) that transmits more than it receives

Run:  python run_simulation.py            (under a minute with numba)
      python run_simulation.py --reps 50  (tighter recovery bands)
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from hawkes.model import MultivariateHawkes
from hawkes.analysis import run_study
from hawkes import plots

NAMES = ["US-A", "US-B", "US-C", "EU-A", "EU-B", "EU-C"]
GROUPS = [0, 0, 0, 1, 1, 1]

# baselines chosen so each bank has an event on ~5% of days, like a q = 0.05 loss threshold
MU = np.array([0.026, 0.024, 0.024, 0.024, 0.022, 0.025])
ALPHA = np.array([
    #  US-A  US-B  US-C  EU-A  EU-B  EU-C     <- source
    [0.25, 0.10, 0.05, 0.03, 0.00, 0.00],  # US-A
    [0.20, 0.20, 0.08, 0.00, 0.02, 0.00],  # US-B
    [0.18, 0.06, 0.22, 0.00, 0.00, 0.03],  # US-C
    [0.12, 0.04, 0.00, 0.20, 0.10, 0.06],  # EU-A
    [0.10, 0.00, 0.04, 0.08, 0.22, 0.08],  # EU-B
    [0.08, 0.03, 0.00, 0.10, 0.06, 0.18],  # EU-C
])
BETA = np.array([0.6, 0.5, 0.7, 0.4, 0.5, 0.45])  # half-lives of roughly 1-1.7 days
T = 5000.0  # ~20 years of trading days


def main(reps, outdir):
    truth = MultivariateHawkes(MU, ALPHA, BETA, names=NAMES)
    print(f"True spectral radius: {truth.spectral_radius:.3f}")

    # one detailed study
    times, marks = truth.simulate(T, seed=42)
    print(f"Simulated {len(times)} events over {T:.0f} days")
    fit, res = run_study(times, marks, T, NAMES, outdir, groups=GROUPS, true_model=truth)
    print(open(f"{outdir}/summary.txt").read())

    # Monte Carlo recovery
    est_a, est_b, est_mu = [], [], []
    for r in range(reps):
        t, m = truth.simulate(T, seed=1000 + r)
        f = MultivariateHawkes().fit(t, m, T=T, D=len(NAMES), compute_se=False, seed=r, n_starts=2)
        est_a.append(f.alpha)
        est_b.append(f.beta[:, 0])
        est_mu.append(f.mu)
        if (r + 1) % 10 == 0:
            print(f"  replication {r + 1}/{reps}")
    est_a = np.stack(est_a)
    rec = {
        "reps": reps,
        "alpha_bias_mean_abs": float(np.abs(est_a.mean(0) - ALPHA).mean()),
        "alpha_rmse": float(np.sqrt(((est_a - ALPHA) ** 2).mean())),
        # median: beta is weakly identified in the odd replication where a row's alpha is ~0
        "beta_rel_bias_median": (np.median(np.stack(est_b), 0) / BETA - 1).tolist(),
        "mu_rel_bias_median": (np.median(np.stack(est_mu), 0) / MU - 1).tolist(),
        # how often a true zero link is estimated as (near) zero, and a true link as positive
        "zero_links_estimated_below_0.02": float((est_a[:, ALPHA == 0] < 0.02).mean()),
        "true_links_estimated_above_0.02": float((est_a[:, ALPHA > 0] > 0.02).mean()),
    }
    with open(f"{outdir}/recovery.json", "w") as fh:
        json.dump(rec, fh, indent=2)
    print("\nRecovery:", json.dumps(rec, indent=2))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    plots.recovery_scatter(ALPHA, list(est_a), ax)
    fig.savefig(f"{outdir}/recovery.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", default="results/simulation")
    a = ap.parse_args()
    main(a.reps, a.out)
