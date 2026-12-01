"""
Build a bank price panel from the `qrmdata` R package (Hofert & Hornik),
which ships daily constituent prices for the S&P 500, EURO STOXX 50 and
FTSE 100. Source: https://github.com/cran/qrmdata (CRAN mirror).

    git clone --depth 1 https://github.com/cran/qrmdata
    pip install rdata
    python scripts/qrmdata_to_csv.py qrmdata/data data/bank_prices.csv
"""
import sys

import numpy as np
import pandas as pd
import rdata

BANKS = {
    "SP500_const": ["JPM", "BAC", "C", "GS"],
    "FTSE_const": ["HSBA.L", "BARC.L", "LLOY.L"],
    "EURSTX_const": ["BNP.PA", "DBK.DE", "SAN.MC"],
}


def _find(obj, tag, depth=0):
    """Depth-first search of an R object's attribute pairlists for `tag`."""
    if obj is None or depth > 12:
        return None
    if obj.tag is not None and getattr(obj.tag.value, "value", None) == tag.encode():
        return obj.value[0] if isinstance(obj.value, (list, tuple)) else obj
    for child in ([obj.attributes] if obj.attributes is not None else []) + \
                 [v for v in (obj.value if isinstance(obj.value, (list, tuple)) else []) if hasattr(v, "info")]:
        hit = _find(child, tag, depth + 1)
        if hit is not None:
            return hit
    return None


def read_xts(path):
    root = rdata.parser.parse_file(path).object
    mat = root.value[0]
    nrow, ncol = mat.attributes.value[0].value
    values = np.asarray(mat.value).reshape(ncol, nrow).T          # R is column-major
    cols = [c.value.decode() for c in mat.attributes.value[1].value[0].value[1].value]
    idx = _find(mat, "index")
    dates = pd.to_datetime(np.asarray(idx.value), unit="s")
    return pd.DataFrame(values, index=dates, columns=cols)


def main(src, out):
    frames = []
    for name, tickers in BANKS.items():
        df = read_xts(f"{src}/{name}.rda")
        frames.append(df[tickers])
        print(f"{name}: {df.index[0].date()} -> {df.index[-1].date()}")
    panel = pd.concat(frames, axis=1).sort_index()
    # keep the window where every bank has data
    panel = panel.loc[panel.dropna().index[0]:panel.dropna().index[-1]]
    panel.index.name = "date"
    panel.to_csv(out, float_format="%.6f")
    print(f"wrote {out}: {panel.shape[0]} days x {panel.shape[1]} banks, "
          f"{panel.index[0].date()} -> {panel.index[-1].date()}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
