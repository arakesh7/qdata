import io
from typing import List
import pandas as pd
import requests

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def fetch_nse_index_csv(url: str, timeout: int = 15) -> List[str]:
    """
    Fetch and parse index constituent symbols from official NSE India public CSVs.
    E.g., https://archives.nseindia.com/content/indices/ind_nifty50list.csv
    """
    resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()

    # Read CSV using pandas
    df = pd.read_csv(io.StringIO(resp.text))
    # Look for 'Symbol' column (case-insensitive)
    symbol_col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
    if not symbol_col:
        raise ValueError(f"Could not find 'Symbol' column in CSV from {url}. Columns found: {list(df.columns)}")

    symbols = [str(s).strip().upper() for s in df[symbol_col] if pd.notna(s) and str(s).strip()]
    return sorted(list(dict.fromkeys(symbols)))
