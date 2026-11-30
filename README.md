# qdata

`qdata` is a high-performance CLI tool and Python library for ingesting, partitioning, verifying, and serving market data from multiple financial providers at 1-minute intraday and daily granularities.

Designed for quantitative backtesting, algorithmic trading, and research workflows, `qdata` guarantees dataset immutability, cryptographic integrity, and sub-millisecond data access.

---

## The Four Core Principles

1. **Raw data is immutable** — Closed historical partitions are frozen forever. Updates append idempotently to active open partitions.
2. **Catalog is the single source of truth** — Datasets and instruments are cataloged explicitly; code never scans the filesystem blindly.
3. **Sync is idempotent** — Running sync multiple times produces the exact same file hashes and catalog state.
4. **Partition minimally** — Sync operations touch only the current open partition or backfilled intervals.

---

## Storage Layout

```plain
data/
├── catalog/
│   ├── instruments.parquet    # Master instrument definitions (exchange, class, provider)
│   ├── datasets.parquet       # Dataset index (symbol, timeframe, row count, open partition)
│   ├── universes.parquet      # Universe constituents (benchmarks and custom stock groupings)
│   └── manifest.json          # Cryptographic SHA-256 hashes and row counts per file
├── raw/                       # Immutable raw provider data
│   └── <SYMBOL>/<timeframe>/<YYYY>/<YYYY-MM>.parquet   (1min: monthly partitions)
│   └── <SYMBOL>/1d/<YYYY>.parquet                      (1d: yearly partitions)
├── adjusted/                  # Corporate-action adjusted layer (rebuildable from raw)
├── quarantine/                # Automatic quarantine for tampered or mismatched files
├── .tokens/                   # Cached session tokens (enforced chmod 600)
└── .sync.lock                 # Cross-process concurrency lock with stale PID cleanup
```

---

## Supported Providers

| Provider | Identifier | Granularity | Authentication | Key Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **AMFI** | `amfi` | `1d` | Public (None) | Official Mutual Funds NAV feed. Supports **Scheme Codes** and **ISINs** with automatic multi-scheme merging across fund changes. |
| **Upstox** | `upstox` | `1d` | Public in V2 | Direct NSE/BSE equities and indices (`RELIANCE`, `NIFTY`, `SENSEX`). Automatic 1-year chunking and rate pacing. |
| **Fyers** | `fyers` | `1min`, `1d` | OAuth 2.0 (API Key + Secret) | Equities, Futures, Options. Built-in local HTTP OAuth redirect listener and automatic token refresh on 401. |
| **Mock** | `mock` | `1min`, `1d` | Synthetic (None) | Deterministic synthetic market data generator for testing, CI pipelines, and offline development. |

---

## Quickstart

### 1. Initialize Storage Directory
Scaffold the data layout, catalog tables, and initial manifest:
```bash
qdata init
# Or simulate without disk changes:
qdata init --dry-run
```

### 2. Sync Market Data
Sync data from any provider into canonical Parquet partitions:

```bash
# Sync Indian mutual fund by ISIN (downloads across all historical scheme code changes)
qdata sync --provider amfi --symbol INF846K01164 --start 2020-01-01 --end 2024-01-01

# Sync Indian mutual fund by AMFI Scheme Code
qdata sync --provider amfi --symbol 120503 --start 2020-01-01

# Sync multiple equities via Upstox
qdata sync --provider upstox --symbol "RELIANCE,TCS,HDFCBANK" --start 2022-01-01

# Sync an entire universe / index basket
qdata sync --provider upstox --universe nifty50 --start 2022-01-01

# Sync from a watchlist CSV or text file
qdata sync --provider upstox --symbols-file tickers.txt

# Force re-sync from the start (overrides incremental skipping and updates existing partitions)
qdata sync --provider mock --symbol AAPL --timeframe 1min --force

# Sync with strict quality validation (aborts on data sanity violations or gaps)
qdata sync --provider fyers --symbol "NSE:NIFTY50-INDEX" --timeframe 1min --strict-quality
```

### 3. Read Data in Python
Load datasets with sub-millisecond speed using `DataReader`:

```python
from qdata import DataReader

reader = DataReader()

# Load a single symbol with columnar projection and timezone conversion
df = reader.load(
    symbol="INF846K01164",
    timeframe="1d",
    start="2021-01-01",
    end="2023-12-31",
    columns=["open", "high", "low", "close"],
    tz="Asia/Kolkata",
)
print(df.head())

# Multi-symbol concurrent batch loading
portfolio = reader.load(
    symbol=["RELIANCE", "TCS", "INFY"],
    timeframe="1d",
    start="2023-01-01",
)
reliance_df = portfolio["RELIANCE"]

# Multi-symbol wide panel loader (MultiIndex columns: field x symbol)
panel = reader.load_panel(
    symbols=["RELIANCE", "TCS", "INFY"],
    timeframe="1d",
    fields=["close", "volume"],
    start="2023-01-01",
    end="2023-12-31",
)
close_matrix = panel["close"]  # DataFrame of shape (ts, symbols)
returns = close_matrix.pct_change()

# Load by universe (inbuilt index or custom basket)
nifty_dict = reader.load(universe="nifty50", timeframe="1d")
nifty_panel = reader.load_panel(universe="nifty50", timeframe="1d")

# Zero-copy PyArrow Table output for high-performance pipelines
arrow_table = reader.load("RELIANCE", timeframe="1d", as_arrow=True)
```

---

## CLI Command Reference

### `qdata sync`
Ingest market data from a provider, validate quality, and merge into partitions.

```bash
qdata sync [OPTIONS]
```

* `--provider TEXT`: Provider name (`amfi`, `upstox`, `fyers`, `mock`). Default: `mock`.
* `-s, --symbol TEXT`: Ticker symbol(s), comma-separated (e.g. `RELIANCE,TCS` or `INF846K01164`).
* `-u, --universe TEXT`: Universe name to expand and sync (e.g. `nifty50`, `tech_picks`).
* `-f, --symbols-file FILE`: Path to CSV or text file containing symbols (one per line).
* `--timeframe TEXT`: Bar timeframe (`1min`, `1d`). Default: `1min` (auto-adjusts to `1d` for AMFI/Upstox).
* `--start TEXT`: Start date (`YYYY-MM-DD` or ISO timestamp).
* `--end TEXT`: End date (`YYYY-MM-DD` or ISO timestamp).
* `-F, --force`: **Force re-sync data from the start**, bypassing incremental up-to-date checks and updating partitions.
* `--strict-quality`: Enforce strict bar validation (aborts if OHLC rules fail or data gaps exist).
* `--dry-run`: Simulate the sync and display planned operations without writing to disk.
* `--json`: Emit output in structured JSON format.

---

### `qdata amfi` (Provider Subcommands)
Inspect and query the official AMFI Mutual Funds master feed:

```bash
# Search mutual funds across Scheme Name, Scheme Code, and ISIN
qdata amfi search "Axis Bluechip"
qdata amfi search "INF846K01164"

# List distinct fund houses (AMCs)
qdata amfi fund-houses

# List schemes with optional filtering or refresh master cache
qdata amfi schemes --fund-house "HDFC Mutual Fund" --limit 25
qdata amfi schemes --refresh
```

> [!TIP]
> **ISIN & Multi-Scheme Handling:** When mutual funds merge, change plans, or undergo AMC reorganization, AMFI assigns a new scheme code while preserving the ISIN. `qdata` resolves either input to the common ISIN and fetches historical records across **all** past and present scheme codes for seamless, complete NAV histories.

---

### `qdata catalog`
Inspect and audit cataloged datasets:

```bash
# List all registered datasets
qdata catalog list
qdata catalog list --layer raw
qdata catalog list --layer adjusted --json

# Show detailed dataset metadata, partition files, and checksums
qdata catalog show AAPL 1min
qdata catalog show INF846K01164 1d
```

---

### `qdata universe`
Manage official benchmark indices (`nifty50`, `niftynext50`, `nifty500`, `niftymidcap150`, `niftybank`) and custom stock baskets:

```bash
# List all universes in the catalog and supported inbuilt presets
qdata universe list

# Create a custom stock universe (via comma-separated string or symbols-file)
qdata universe create tech_basket --symbols "TCS,INFY,HCLTECH,WIPRO"
qdata universe create my_watchlist --symbols-file tickers.txt

# Inspect universe details and constituent symbols
qdata universe show nifty50
qdata universe show tech_basket

# Add or remove symbols from a custom universe (via --symbols or --symbols-file)
qdata universe add tech_basket --symbols "LTIM,TECHM"
qdata universe add tech_basket --symbols-file more_tickers.txt
qdata universe remove tech_basket --symbols "WIPRO"

# Update an inbuilt benchmark index from official upstream exchange sources (requires --force)
qdata universe update nifty50 --force
qdata universe update nifty500 --force

# Delete a custom universe
qdata universe delete tech_basket
```

---

### `qdata inspect`
Audit raw data quality and preview samples:

```bash
qdata inspect AAPL 1min --n-rows 10
qdata inspect 120503 1d
```
Outputs bar count, duplicate counts, NaN rows, OHLC sanity status, maximum detected time gaps, and sample tail records.

---

### `qdata verify`
Cryptographic integrity auditing:

```bash
qdata verify
```
Re-hashes every Parquet partition on disk against `catalog/manifest.json`. If a file has been altered or tampered with, `qdata` flags the mismatch. During sync, any file failing verification is automatically moved to `data/quarantine/`.

---

### `qdata rebuild adjusted`
Regenerate derived corporate-action adjusted layers from immutable raw data:

```bash
qdata rebuild adjusted --symbol AAPL
qdata rebuild adjusted --symbol TCS --dry-run
```

---

### `qdata doctor`
Run full system health checks:

```bash
qdata doctor
```
Verifies storage layout, token permissions (chmod 600 check), stale lock file cleanup, and catalog-to-filesystem consistency.

---

### `qdata auth`
Manage credentials and session tokens:

```bash
# Configure credentials
qdata auth login fyers --client-id <ID> --secret-key <SECRET> --redirect-uri <URI>

# Inspect cached token validity and expiry countdown
qdata auth status fyers

# Forcibly refresh token
qdata auth refresh fyers

# Clear session token
qdata auth logout fyers
```

---

## Data Quality Guarantees

Every bar synced into `qdata` passes through a strict validation pipeline (`validate_bars`):
- **Timestamp Standardization**: All timestamps normalized and stored as UTC microsecond integers (`timestamp[us, tz=UTC]`).
- **Deduplication**: Exact duplicate timestamps are eliminated; newest `ingested_at` entry wins.
- **OHLC Sanity**: Rejects negative/zero prices and verifies that `high >= max(open, close)` and `low <= min(open, close)`.
- **Gap & Anomaly Detection**: Monitors timestamp intervals against expected frequencies and flags missing periods.

---

## License

MIT
