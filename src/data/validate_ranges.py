import os
import yaml
import pandas as pd
from datetime import datetime

def load_config(path: str):
    """
    Load the YAML configuration file
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def read_ranges(raw_path: str, tickers: list[str]) -> dict:
    """
    Read each ticker CSV and return the available date range
    (min date, max date) for every ticker
    """
    ranges = {}

    for t in tickers:
        fp = os.path.join(raw_path, f"{t}.csv")
        
        # Load data and parse Date column as datetime
        df = pd.read_csv(fp, parse_dates=["Date"])

        # Ensure rows are ordered chronologically
        df = df.sort_values("Date")

        # Store the available range for this ticker
        ranges[t] = (df["Date"].min(), df["Date"].max())
    return ranges

def common_range(ranges: dict):
    """
    Compute the common date range shared by all tickers
    """
    starts = [v[0] for v in ranges.values()]
    ends = [v[1] for v in ranges.values()]
    
    # Latest start and earliest end define the overlapping range
    return max(starts), min(ends) 

def main():
    # Load configuration
    cfg = load_config("config/config.yaml")

    raw_path = cfg["paths"]["data_raw"]
    out_dir = cfg["paths"]["outputs_reports"]

    # Ensure output directory exists
    os.makedirs(out_dir, exist_ok=True)

    tickers = cfg["data"]["tickers"]

    # Get individual ranges for each ticker
    ranges = read_ranges(raw_path, tickers)

    # Compute the shared date range
    c_start, c_end = common_range(ranges)

    print("Per-ticker ranges:")
    for t, (s, e) in ranges.items():
        print(f"{t}: {s.date()} -> {e.date()}")
    
    print(f"\nCommon range: {c_start.date()} -> {c_end.date()}")

    # Build a report with all ranges
    report = pd.DataFrame(
        [{"ticker": t, "start": s, "end": e} for t, (s, e) in ranges.items()]
    )
    report["common_start"] = c_start
    report["common_end"] = c_end

    # Add timestamp so reports don't overwrite each other
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    report_path = os.path.join(out_dir, f"data_ranges_{ts}.csv")
    report.to_csv(report_path, index=False)
    
    print(f"\nSaved report to: {report_path}")

if __name__ == "__main__":
    main()