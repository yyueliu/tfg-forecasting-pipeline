import os
import yaml
import yfinance as yf
import pandas as pd

def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def download_data(config_path: str):
    config = load_config(config_path)

    tickers = config["data"]["tickers"]
    start = config["data"]["start"]
    end = config["data"]["end"]
    save_path = config["paths"]["data_raw"]

    os.makedirs(save_path, exist_ok=True)

    data_ranges = {}

    for ticker in tickers:
        print(f"Downloading {ticker}...")
        df = yf.download(
            ticker, 
            start=start, 
            end=end,
            auto_adjust=False,
            progress=False,
            group_by="column",
        )

        if df.empty:
            print(f"Warning: No data for {ticker}")
            continue

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df = df.reset_index()
        df.to_csv(os.path.join(save_path, f"{ticker}.csv"), index=False)
        data_ranges[ticker] = (df["Date"].min(), df["Date"].max())

    return data_ranges

if __name__ == "__main__":
    ranges = download_data("config/config.yaml")
    print("\nData ranges:")
    for ticker, (start, end) in ranges.items():
        print(f"{ticker}: {pd.to_datetime(start).date()} -> {pd.to_datetime(end).date()}")