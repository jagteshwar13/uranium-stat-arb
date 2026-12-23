from __future__ import annotations
from pathlib import Path
import pandas as pd

REQUIRED_COLS = {"Time", "Last", "Volume"}

def load_barchart_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing required market data file: {p}")

    df = pd.read_csv(p, skipfooter=1, engine="python")
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"{p.name} missing columns: {sorted(missing)}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["Time"], format="%m/%d/%Y")
    if df["date"].duplicated().any():
        raise ValueError(f"{p.name} contains duplicate dates")

    df = df.sort_values("date").set_index("date")
    df["close"] = pd.to_numeric(df["Last"], errors="raise")
    df["volume"] = pd.to_numeric(df["Volume"], errors="raise")
    return df[["close", "volume"]]

def align_universe(files: dict[str, str | Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    closes, volumes = {}, {}
    for ticker, path in files.items():
        frame = load_barchart_csv(path)
        closes[ticker] = frame["close"]
        volumes[ticker] = frame["volume"]

    close_df = pd.DataFrame(closes).sort_index().dropna(how="any")
    vol_df = pd.DataFrame(volumes).reindex(close_df.index)
    return close_df, vol_df
