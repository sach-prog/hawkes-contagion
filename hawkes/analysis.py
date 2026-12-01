"""End-to-end contagion study shared by the simulation and real-data scripts."""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from .model import MultivariateHawkes, PoissonBaseline
from . import plots


def run_study(times, marks, T, names, outdir, groups=None, dates=None,
              train_frac=0.7, true_model=None, seed=0, beta_groups=None):
    os.makedirs(outdir, exist_ok=True)
    D = len(names)
    results = {"n_events": int(len(times)), "T_days": float(T),
               "events_per_asset": dict(zip(names, np.bincount(marks, minlength=D).tolist()))}

    # ---- 1. Full-sample fits: Poisson vs self-excitation only vs full contagion
    pois = PoissonBaseline().fit(times, marks, T=T, D=D)
    self_only = MultivariateHawkes().fit(times, marks, T=T, D=D, names=names,
                                         mask=np.eye(D, dtype=bool), compute_se=False, seed=seed,
                                         beta_groups=beta_groups)
    full = MultivariateHawkes().fit(times, marks, T=T, D=D, names=names, seed=seed,
                                    beta_groups=beta_groups)

    lr = 2 * (full.fit_result.loglik - self_only.fit_result.loglik)
    df = D * (D - 1)
    results["model_comparison"] = {
        "poisson": {"loglik": pois.ll, "aic": pois.aic, "k": pois.n_params},
        "hawkes_self_only": {"loglik": self_only.fit_result.loglik,
                             "aic": self_only.fit_result.aic, "k": self_only.fit_result.n_params},
        "hawkes_full": {"loglik": full.fit_result.loglik,
                        "aic": full.fit_result.aic, "k": full.fit_result.n_params},
        # boundary-constrained LR test: chi2(df) p-value is conservative
        "lr_test_contagion": {"stat": lr, "df": df, "p_value_conservative": float(stats.chi2.sf(lr, df))},
    }

    # ---- 2. Out-of-sample: fit on first train_frac, score the rest
    T_tr = train_frac * T
    tr = times < T_tr
    oos = {}
    for label, m in [("poisson", PoissonBaseline().fit(times[tr], marks[tr], T=T_tr, D=D)),
                     ("hawkes_self_only", MultivariateHawkes().fit(times[tr], marks[tr], T=T_tr, D=D,
                                                                   mask=np.eye(D, dtype=bool),
                                                                   compute_se=False, seed=seed,
                                                                   beta_groups=beta_groups)),
                     ("hawkes_full", MultivariateHawkes().fit(times[tr], marks[tr], T=T_tr, D=D,
                                                              compute_se=False, seed=seed,
                                                              beta_groups=beta_groups))]:
        oos[label] = m.loglik(times, marks, t0=T_tr, t1=T)
    n_test = int((~tr).sum())
    results["out_of_sample"] = {
        "train_days": T_tr, "test_events": n_test, "loglik": oos,
        "gain_per_event_vs_poisson": (oos["hawkes_full"] - oos["poisson"]) / max(n_test, 1),
        "gain_per_event_vs_self_only": (oos["hawkes_full"] - oos["hawkes_self_only"]) / max(n_test, 1),
    }

    # ---- 3. Diagnostics and economics of the fitted model
    ks = full.ks_tests(times, marks)
    ks_pois = [stats.kstest(np.diff(np.concatenate([[0], times[marks == i]])) * pois.rate[i], "expon")
               for i in range(D)]
    results["ks_pvalues"] = {"hawkes_full": dict(zip(names, [k.pvalue for k in ks])),
                             "poisson": dict(zip(names, [k.pvalue for k in ks_pois]))}
    results["spectral_radius"] = full.spectral_radius
    results["beta_groups"] = None if beta_groups is None else list(map(int, beta_groups))
    results["effective_half_life_days"] = dict(zip(names, full.effective_half_lives().tolist()))
    results["half_life_matrix_days"] = full.half_lives().tolist()
    if full.is_stationary:
        results["endogeneity"] = dict(zip(names, full.endogeneity().tolist()))
    off = full.alpha * (1 - np.eye(D))
    results["systemic_out_strength"] = dict(zip(names, off.sum(0).tolist()))  # shocks transmitted
    results["vulnerability_in_strength"] = dict(zip(names, off.sum(1).tolist()))  # shocks received
    results["alpha"] = full.alpha.tolist()
    results["alpha_se"] = np.where(np.isfinite(full.fit_result.se_alpha),
                                   full.fit_result.se_alpha, None).tolist()
    results["mu"] = full.mu.tolist()
    results["beta"] = full.beta.tolist()

    # ---- 4. Figures
    vmax = full.alpha.max() if true_model is None else max(full.alpha.max(), true_model.alpha.max())
    if true_model is not None:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
        plots.branching_heatmap(true_model.alpha, names, axs[0], "True branching matrix", vmax=vmax)
        plots.branching_heatmap(full.alpha, names, axs[1], "Estimated (* = significant at 5%)",
                                se=full.fit_result.se_alpha, vmax=vmax)
    else:
        fig, ax = plt.subplots(figsize=(6, 5))
        plots.branching_heatmap(full.alpha, names, ax, "Estimated branching matrix (* = significant at 5%)",
                                se=full.fit_result.se_alpha, vmax=vmax)
    fig.savefig(f"{outdir}/branching_matrix.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    plots.contagion_network(full.alpha, names, ax, groups=groups,
                            title="Estimated contagion network (edge width = alpha)")
    fig.savefig(f"{outdir}/contagion_network.png")
    plt.close(fig)

    # busiest window for the intensity plot
    win = min(250.0, T)
    counts, edges = np.histogram(times, bins=np.arange(0, T + win / 5, win / 5))
    k = int(np.argmax(np.convolve(counts, np.ones(5), "valid")))
    t0 = edges[k]
    fig, ax = plt.subplots(figsize=(10, 4))
    plots.intensity_plot(full, times, marks, names, t0, min(t0 + win, T), ax, dates=dates,
                         title="Fitted intensity in the most active 250-day window")
    fig.savefig(f"{outdir}/intensity.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    plots.residual_qq(full, times, marks, names, ax)
    fig.savefig(f"{outdir}/residual_qq.png")
    plt.close(fig)

    with open(f"{outdir}/results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    with open(f"{outdir}/summary.txt", "w") as f:
        f.write(full.summary() + "\n\n" + _comparison_table(results) + "\n")
    return full, results


def _comparison_table(r):
    mc, oos = r["model_comparison"], r["out_of_sample"]
    rows = ["Model comparison", f"{'model':<20}{'k':>5}{'loglik':>12}{'AIC':>12}{'OOS loglik':>13}"]
    for key in ["poisson", "hawkes_self_only", "hawkes_full"]:
        rows.append(f"{key:<20}{mc[key]['k']:>5}{mc[key]['loglik']:>12.1f}{mc[key]['aic']:>12.1f}"
                    f"{oos['loglik'][key]:>13.1f}")
    lr = mc["lr_test_contagion"]
    rows.append(f"\nLR test, contagion vs self-excitation only: stat = {lr['stat']:.1f}, "
                f"df = {lr['df']}, p = {lr['p_value_conservative']:.2g}")
    rows.append(f"Out-of-sample gain per test event: {oos['gain_per_event_vs_poisson']:.3f} nats vs Poisson, "
                f"{oos['gain_per_event_vs_self_only']:.3f} nats vs self-only")
    return "\n".join(rows)
