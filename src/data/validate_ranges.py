import os
import yaml
import pandas as pd
from datetime import datetime

def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def read_ranges(raw_path: str, tickers: list[str]) -> dict:
    ranges = {}

    for t in tickers:
        fp = os.path.join(raw_path, f"{t}.csv")
        df = pd.read_csv(fp, parse_dates=["Date"])
        df = df.sort_values("Date")
        ranges[t] = (df["Date"].min(), df["Date"].max())
    return ranges

def common_range(ranges: dict):
    starts = [v[0] for v in ranges.values()]
    ends = [v[1] for v in ranges.values()]
    return max(starts), min(ends) 

def main():
    cfg = load_config("config/config.yaml")
    raw_path = cfg["paths"]["data_raw"]
    out_dir = cfg["paths"]["outputs_reports"]
    os.makedirs(out_dir, exist_ok=True)

    tickers = cfg["data"]["tickers"]
    ranges = read_ranges(raw_path, tickers)
    c_start, c_end = common_range(ranges)

    print("Per-ticker ranges:")
    for t, (s, e) in ranges.items():
        print(f"{t}: {s.date()} -> {e.date()}")
    
    print(f"\nCommon range: {c_start.date()} -> {c_end.date()}")

    report = pd.DataFrame(
        [{"ticker": t, "start": s, "end": e} for t, (s, e) in ranges.items()]
    )
    report["common_start"] = c_start
    report["common_end"] = c_end

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(out_dir, f"data_ranges_{ts}.csv")
    report.to_csv(report_path, index=False)
    print(f"\nSaved report to: {report_path}")

if __name__ == "__main__":
    main()