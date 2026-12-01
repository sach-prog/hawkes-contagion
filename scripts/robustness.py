"""Re-run the real-data study under alternative specifications and tabulate.

    python scripts/robustness.py data/bank_prices.csv results/robustness
"""
import json
import subprocess
import sys

CSV, OUT = sys.argv[1], sys.argv[2]
SPECS = {
    "baseline (close timing, q=5%, decay by region)": [],
    "lagged effects only (timing=day)": ["--timing", "day"],
    "single decay per bank": ["--single-decay"],
    "q = 2.5% (more extreme losses)": ["--q", "0.025"],
    "no look-ahead thresholds (expanding)": ["--expanding"],
    "crisis only, 2007-2009": ["--subperiod", "2007-01-01", "2009-12-31"],
}
rows = []
for i, (label, args) in enumerate(SPECS.items()):
    out = f"{OUT}/spec{i}"
    subprocess.run([sys.executable, "run_real_data.py", "--csv", CSV, "--out", out, *args],
                   check=True, capture_output=True)
    r = json.load(open(f"{out}/results.json"))
    mc, oos = r["model_comparison"], r["out_of_sample"]
    rows.append((label, r["n_events"], r["spectral_radius"],
                 mc["hawkes_self_only"]["aic"] - mc["hawkes_full"]["aic"],
                 oos["gain_per_event_vs_poisson"], oos["gain_per_event_vs_self_only"]))
    print(rows[-1])

lines = ["| Specification | Events | Spectral radius | AIC gain from contagion | OOS gain vs Poisson (nats/event) | OOS gain vs self-only (nats/event) |",
         "|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.0f} | {r[4]:.3f} | {r[5]:.3f} |")
open(f"{OUT}/robustness.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
