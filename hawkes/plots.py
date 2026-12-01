"""Figures for the contagion study (matplotlib, light theme)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy import stats

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.dpi": 130, "savefig.bbox": "tight",
})


def branching_heatmap(alpha, names, ax=None, title="Branching matrix", se=None, vmax=None):
    ax = ax or plt.gca()
    vmax = vmax or max(alpha.max(), 1e-6)
    im = ax.imshow(alpha, cmap="Blues", vmin=0, vmax=vmax)
    ax.grid(False)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("source (shock originates)")
    ax.set_ylabel("target (shock received)")
    ax.set_title(title, loc="left")
    for i in range(alpha.shape[0]):
        for j in range(alpha.shape[1]):
            v = alpha[i, j]
            star = ""
            if se is not None and np.isfinite(se[i, j]) and se[i, j] > 0 and v / se[i, j] > 1.96:
                star = "*"
            ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 * vmax else TEXT)
    return im


def contagion_network(alpha, names, ax=None, threshold=None, title="Contagion network", groups=None,
                      group_labels=("US", "Europe")):
    """Directed graph: edge j -> i if alpha[i, j] > threshold (off-diagonal).
    Edge width ~ alpha; node size ~ self-excitation."""
    ax = ax or plt.gca()
    G = nx.DiGraph()
    D = len(names)
    if threshold is None:  # keep the strongest quarter of links (and nothing below 0.05)
        off = alpha[~np.eye(D, dtype=bool)]
        threshold = max(0.05, float(np.quantile(off, 0.75)))
    G.add_nodes_from(range(D))
    for i in range(D):
        for j in range(D):
            if i != j and alpha[i, j] > threshold:
                G.add_edge(j, i, w=alpha[i, j])
    pos = nx.circular_layout(G)
    groups = groups if groups is not None else [0] * D
    colors = [SERIES[g % len(SERIES)] for g in groups]
    sizes = 600 + 3000 * np.diag(alpha)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=sizes,
                           edgecolors="white", linewidths=2)
    nx.draw_networkx_labels(G, pos, {i: n for i, n in enumerate(names)}, ax=ax,
                            font_size=8, font_color=TEXT)
    widths = [0.5 + 12 * G[u][v]["w"] for u, v in G.edges]
    nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color=TEXT2, alpha=0.6,
                           arrowsize=12, connectionstyle="arc3,rad=0.12",
                           node_size=sizes, min_target_margin=4)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=9, color=SERIES[g], label=group_labels[g])
               for g in sorted(set(groups)) if g < len(group_labels)]
    if len(handles) > 1:
        ax.legend(handles=handles, frameon=False, loc="lower center", ncol=len(handles),
                  bbox_to_anchor=(0.5, -0.06))
    ax.set_title(title, loc="left", pad=18)
    ax.text(0, 1.01, f"node size = self-excitation; arrows = links with alpha > {threshold:.2f}",
            transform=ax.transAxes, fontsize=8, color=TEXT2, va="bottom")
    ax.axis("off")


def intensity_plot(model, times, marks, names, t0, t1, ax=None, which=None, title=None, dates=None):
    ax = ax or plt.gca()
    which = which if which is not None else range(min(3, len(names)))
    grid = np.linspace(t0, t1, 2000)
    lam = model.intensity(times, marks, grid)
    x = grid if dates is None else _to_dates(grid, dates)
    for c, i in enumerate(which):
        ax.plot(x, lam[:, i], color=SERIES[c], lw=1.6, label=names[i])
        sel = (marks == i) & (times >= t0) & (times < t1)
        ev = times[sel] if dates is None else _to_dates(times[sel], dates)
        ax.plot(ev, np.full(sel.sum(), -0.04 * lam.max() * (c + 1)), "|",
                color=SERIES[c], ms=7, mew=1.2)
    ax.set_ylabel("conditional intensity (events / day)")
    if dates is None:
        ax.set_xlabel("trading day")
    ax.set_title(title or "Fitted intensity and events", loc="left")
    ax.legend(frameon=False, loc="upper right")


def residual_qq(model, times, marks, names, ax=None):
    ax = ax or plt.gca()
    res = model.residuals(times, marks)
    mx = 0
    for i, r in enumerate(res):
        r = np.sort(r)
        th = stats.expon.ppf((np.arange(1, len(r) + 1) - 0.5) / len(r))
        ax.plot(th, r, ".", ms=3, color=SERIES[i % len(SERIES)], label=names[i])
        mx = max(mx, th.max(), r.max())
    ax.plot([0, mx], [0, mx], color=TEXT2, lw=1, ls="--")
    ax.set_xlabel("Exp(1) quantiles")
    ax.set_ylabel("rescaled inter-event times")
    ax.set_title("Goodness of fit (time-rescaling)", loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2, markerscale=3)


def recovery_scatter(true_alpha, est_list, ax=None):
    ax = ax or plt.gca()
    est = np.stack(est_list)
    t = true_alpha.ravel()
    m, s = est.mean(0).ravel(), est.std(0).ravel()
    off = ~np.eye(true_alpha.shape[0], dtype=bool).ravel()
    ax.errorbar(t[off], m[off], yerr=1.96 * s[off], fmt="o", ms=5, color=SERIES[0],
                ecolor=SERIES[0], elinewidth=1, capsize=2, label="cross-excitation")
    ax.errorbar(t[~off], m[~off], yerr=1.96 * s[~off], fmt="s", ms=5, color=SERIES[1],
                ecolor=SERIES[1], elinewidth=1, capsize=2, label="self-excitation")
    lim = max(t.max(), (m + 1.96 * s).max()) * 1.08
    ax.plot([0, lim], [0, lim], color=TEXT2, lw=1, ls="--")
    ax.set_xlim(-0.01, lim)
    ax.set_ylim(-0.01, lim)
    ax.set_xlabel("true alpha")
    ax.set_ylabel("estimated alpha (mean ± 1.96 sd)")
    ax.set_title(f"Parameter recovery over {len(est_list)} simulations", loc="left")
    ax.legend(frameon=False, loc="upper left")


def _to_dates(x, dates):
    idx = np.clip(np.floor(x).astype(int), 0, len(dates) - 1)
    return dates[idx]
