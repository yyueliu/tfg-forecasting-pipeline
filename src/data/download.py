from __future__ import annotations

import os
import yaml
import yfinance as yf
import pandas as pd
from datetime import timedelta

def load_config(path: str):
    """
    Load the YAML configuration file
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)

def download_data(config_path: str):
    """
    Download raw historical data for all tickers in the config file
    """
    config = load_config(config_path)

    tickers = config["data"]["tickers"]
    start = config["data"]["start"]
    end = config["data"]["end"]
    save_path = config["paths"]["data_raw"]

    # Create the output folder if it doesn't exist
    os.makedirs(save_path, exist_ok=True)

    data_ranges = {}

    for ticker in tickers:
        print(f"Downloading {ticker}...")

        # yfinance end date is exclusive, so we add one day
        df = yf.download(
            ticker, 
            start=pd.to_datetime(start), 
            end=pd.to_datetime(end) + timedelta(days=1),
            auto_adjust=False,
            progress=False,
            group_by="column",
        )

        # Skip ticker if no data was returned
        if df.empty:
            print(f"Warning: No data for {ticker}")
            continue

        # Flatten columns if multiple levels appear
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # Convert Date index into a column
        df = df.reset_index()

        # Save raw data for later processing
        df.to_csv(os.path.join(save_path, f"{ticker}.csv"), index=False)
        
        # Store the actual date range downloaded
        data_ranges[ticker] = (df["Date"].min(), df["Date"].max())

    return data_ranges

if __name__ == "__main__":
    ranges = download_data("config/config.yaml")
    print("\nData ranges:")
    for ticker, (start, end) in ranges.items():
        print(f"{ticker}: {pd.to_datetime(start).date()} -> {pd.to_datetime(end).date()}")