"""
Point-and-click interface for the Hawkes contagion study.

Start it by double-clicking  launch_app.bat  (Windows), or run:
    streamlit run app.py
"""
import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

from hawkes.analysis import run_study
from hawkes.data import DEFAULT_TICKERS, EUROPE_SUFFIXES, extreme_loss_events, load_prices_csv

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLED = os.path.join(HERE, "data", "bank_prices.csv")

st.set_page_config(page_title="Bank contagion model", layout="wide")
st.title("Financial contagion between banks")
st.caption("Multivariate Hawkes process fitted to banks' extreme-loss days. "
           "Pick your settings on the left, then press **Run model**.")


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def bundled_prices():
    return load_prices_csv(BUNDLED)


@st.cache_data(show_spinner=False)
def yahoo_prices(tickers, start):
    from hawkes.data import download_prices
    return download_prices(list(tickers), start=str(start))


with st.sidebar:
    st.header("1. Data")
    source = st.radio("Price data", ["Bundled (2000–2015, no internet needed)",
                                     "Download from Yahoo Finance (up to today)",
                                     "Upload my own CSV"])
    prices = None
    if source.startswith("Bundled"):
        prices = bundled_prices()
    elif source.startswith("Download"):
        tick_text = st.text_input("Tickers (space separated)", " ".join(DEFAULT_TICKERS))
        dl_start = st.date_input("Download from", pd.Timestamp("2005-01-01"))
        if st.button("Download prices"):
            with st.spinner("Downloading..."):
                try:
                    st.session_state["yahoo"] = yahoo_prices(tuple(tick_text.split()), dl_start)
                except Exception as e:  # network, bad ticker, missing yfinance
                    st.error(f"Download failed: {e}")
        prices = st.session_state.get("yahoo")
    else:
        up = st.file_uploader("CSV: date column first, one price column per bank", type="csv")
        if up is not None:
            prices = pd.read_csv(up, index_col=0, parse_dates=True).sort_index()

    if prices is not None:
        prices = prices.dropna(axis=1, how="all")
        st.header("2. Banks and period")
        banks = st.multiselect("Banks", list(prices.columns), default=list(prices.columns),
                               format_func=lambda c: f"{DEFAULT_TICKERS.get(c, c)} ({c})")
        lo, hi = prices.index.min().date(), prices.index.max().date()
        period = st.slider("Period", min_value=lo, max_value=hi, value=(lo, hi), format="YYYY-MM-DD")

        st.header("3. Model settings")
        q_pct = st.slider("A crash day is a bank's worst ...% of days", 1.0, 10.0, 5.0, 0.5)
        timing = st.selectbox(
            "Timing within a day",
            ["close", "day", "jitter"],
            format_func={"close": "Market close order (recommended)",
                         "day": "Next-day effects only (conservative)",
                         "jitter": "Random within day (for comparison)"}.get)
        by_region = st.checkbox("Separate decay speed per source region", value=True)
        expanding = st.checkbox("No look-ahead thresholds", value=False,
                                help="Each day's crash threshold uses only past data.")
        train_pct = st.slider("Training share for out-of-sample test (%)", 50, 90, 70, 5)
        do_rolling = st.checkbox("Also run rolling-window fragility (slower)", value=False)
        if do_rolling:
            window = st.slider("Rolling window (trading days)", 250, 1500, 750, 50)
            step = st.slider("Step between windows (trading days)", 21, 250, 63, 21)
        run = st.button("Run model", type="primary", width="stretch")
    else:
        run = False

if prices is None:
    st.info("Choose a data source in the sidebar to begin.")
    st.stop()

if not run and "res" not in st.session_state:
    st.subheader("Data preview")
    st.line_chart(prices / prices.ffill().bfill().iloc[0] * 100, height=320)
    st.caption("Prices rebased to 100 at the start. Press **Run model** in the sidebar.")
    st.stop()

# ---------------------------------------------------------------- run
if run:
    if len(banks) < 2:
        st.error("Pick at least two banks.")
        st.stop()
    sub = prices.loc[str(period[0]):str(period[1]), banks]
    times, marks, T, cols, dates = extreme_loss_events(sub, q=q_pct / 100, expanding=expanding,
                                                       timing=timing)
    names = [DEFAULT_TICKERS.get(c, c) for c in cols]
    groups = [1 if c.endswith(EUROPE_SUFFIXES) else 0 for c in cols]
    out = tempfile.mkdtemp(prefix="hawkes_")
    with st.spinner(f"Fitting model to {len(times)} crash days across {len(cols)} banks..."):
        fit, res = run_study(times, marks, T, names, out, groups=groups, dates=dates,
                             train_frac=train_pct / 100,
                             beta_groups=groups if by_region and len(set(groups)) > 1 else None)
    rolling_dir = None
    if do_rolling:
        import run_rolling
        csv_path = os.path.join(out, "prices.csv")
        sub.to_csv(csv_path)
        rolling_dir = os.path.join(out, "rolling")
        with st.spinner("Running rolling windows..."):
            run_rolling.main(SimpleNamespace(csv=csv_path, window=window, step=step,
                                             q=q_pct / 100, out=rolling_dir))
    st.session_state["res"] = dict(res=res, out=out, names=names, summary=fit.summary(),
                                   rolling=rolling_dir,
                                   label=f"{len(cols)} banks, {sub.index[0].date()} to "
                                         f"{sub.index[-1].date()}, worst {q_pct:g}% days")

R = st.session_state["res"]
res, out, names = R["res"], R["out"], R["names"]
mc, oos = res["model_comparison"], res["out_of_sample"]

st.subheader(f"Results: {R['label']}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Spectral radius (fragility)", f"{res['spectral_radius']:.2f}",
          help="Average number of follow-on crashes per crash. 1 = self-sustaining cascades.")
c2.metric("Crash days modelled", f"{res['n_events']:,}")
c3.metric("Contagion test p-value", f"{mc['lr_test_contagion']['p_value_conservative']:.1e}",
          help="Likelihood-ratio test: full contagion vs each bank only affected by itself.")
c4.metric("Out-of-sample gain vs Poisson", f"{oos['gain_per_event_vs_poisson']:.2f} nats/event",
          delta=f"{oos['gain_per_event_vs_self_only']:+.2f} vs self-only", delta_color="off")

tabs = st.tabs(["Network", "Contagion matrix", "Crash risk over time", "Model comparison",
                "Diagnostics", "Rolling fragility", "Download"])
with tabs[0]:
    st.image(f"{out}/contagion_network.png", width=620)
    s = pd.DataFrame({"transmits (out)": res["systemic_out_strength"],
                      "receives (in)": res["vulnerability_in_strength"]}).round(2)
    st.markdown("**Systemic importance**: total contagion each bank sends and receives")
    st.dataframe(s.sort_values("transmits (out)", ascending=False))
with tabs[1]:
    st.image(f"{out}/branching_matrix.png", width=620)
    st.caption("Row = bank receiving the shock, column = bank sending it. Each number is "
               "the expected follow-on crashes at the row bank from one crash at the column bank.")
    hl = pd.DataFrame(res["half_life_matrix_days"], index=names, columns=names).round(2)
    with st.expander("Half-lives of each effect (trading days)"):
        st.dataframe(hl)
with tabs[2]:
    st.image(f"{out}/intensity.png", width="stretch")
with tabs[3]:
    rows = []
    for key, label in [("poisson", "No clustering (Poisson)"),
                       ("hawkes_self_only", "Own crashes only"),
                       ("hawkes_full", "Full contagion")]:
        rows.append({"model": label, "parameters": mc[key]["k"],
                     "log-likelihood": round(mc[key]["loglik"], 1), "AIC": round(mc[key]["aic"], 1),
                     "out-of-sample log-lik": round(oos["loglik"][key], 1)})
    st.dataframe(pd.DataFrame(rows).set_index("model"))
    lr = mc["lr_test_contagion"]
    st.write(f"Likelihood-ratio test for contagion: **{lr['stat']:.1f}** on {lr['df']} df, "
             f"p = {lr['p_value_conservative']:.2g} (conservative). Higher log-likelihood and "
             f"lower AIC are better.")
    st.code(R["summary"])
with tabs[4]:
    st.image(f"{out}/residual_qq.png", width=520)
    ks = pd.DataFrame(res["ks_pvalues"]).round(3)
    ks.columns = ["Hawkes p-value", "Poisson p-value"]
    st.dataframe(ks)
    st.caption("If the model is right, the points sit on the dashed line and p-values are "
               "above 0.05.")
with tabs[5]:
    if R["rolling"]:
        st.image(f"{R['rolling']}/rolling_contagion.png", width="stretch")
        st.dataframe(pd.read_csv(f"{R['rolling']}/rolling.csv"))
    else:
        st.info("Tick **Also run rolling-window fragility** in the sidebar and run again.")
with tabs[6]:
    st.download_button("results.json", json.dumps(res, indent=2, default=float),
                       file_name="results.json")
    for f in ["branching_matrix.png", "contagion_network.png", "intensity.png", "residual_qq.png"]:
        with open(f"{out}/{f}", "rb") as fh:
            st.download_button(f, fh.read(), file_name=f, mime="image/png")
