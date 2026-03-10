import os
import pandas as pd

def load_ticker_csv(raw_dir: str, ticker: str) -> pd.DataFrame:
    """
    Load the CSV file corresponding to a ticker and return it as a DataFrame
    """
    # Build the path to the ticker CSV file
    fp = os.path.join(raw_dir, f"{ticker}.csv")

    # Read the CSV and parse the Date column as datetime
    df = pd.read_csv(fp, parse_dates=["Date"])

    # Ensure the data is ordered chronologically
    df = df.sort_values("Date").reset_index(drop=True)
    return df