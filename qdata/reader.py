"""
qdata reader module: high-performance, instance-bound market data reader.

Provides the `DataReader` class for quant backtesters, researchers, and pipelines.
Uses catalog-guided O(1) partition pruning, PyArrow columnar projection, and C++ predicate
pushdown to deliver sub-millisecond data loading without global state.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from qdata.catalog import CatalogManager
from qdata.config import get_settings
from qdata.store import (
    CANONICAL_COLUMNS,
    is_monthly_partition,
    normalize_timeframe,
)


def _to_utc(val: Any, tz: Optional[str]) -> Optional[pd.Timestamp]:
    """Parse and convert a datetime input to UTC, localizing naive values to tz or UTC."""
    if val is None:
        return None
    t = pd.to_datetime(val)
    return (t.tz_localize(tz or "UTC") if t.tzinfo is None else t).tz_convert("UTC")


def _empty_result(
    cols: List[str],
    as_arrow: bool,
    set_index: bool,
    tz: Optional[str] = None,
) -> Union[pd.DataFrame, pa.Table]:
    """Build a schema-consistent empty DataFrame or PyArrow Table."""
    if as_arrow:
        fields = [
            pa.field(c, pa.timestamp("us", tz=tz or "UTC") if c == "ts" else pa.float64())
            for c in cols
        ]
        return pa.Table.from_arrays([pa.array([]) for _ in fields], schema=pa.schema(fields))

    df = pd.DataFrame(columns=[c for c in cols if c != "ts" or not set_index])
    if set_index and "ts" in cols:
        df.index = pd.DatetimeIndex([], name="ts", tz=tz or "UTC")
    return df


class Panel:
    """
    Wide-panel cross-sectional market data container.
    Provides fast, direct 2D matrix access (panel.open, panel.high, panel.low,
    panel.close, panel.volume) while preserving the underlying aligned MultiIndex DataFrame.
    """
    def __init__(self, df: pd.DataFrame):
        self._df = df
        self._cache: Dict[str, pd.DataFrame] = {}

    def _get_field(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            if isinstance(self._df.columns, pd.MultiIndex):
                # Search case-insensitively in top level
                matched = None
                for lvl in self._df.columns.levels[0]:
                    if str(lvl).lower() == name:
                        matched = lvl
                        break
                if matched is not None:
                    sub = self._df[matched].copy()
                    sub.columns = sub.columns.str.upper()
                    self._cache[name] = sub
                else:
                    self._cache[name] = pd.DataFrame(index=self._df.index)
            else:
                self._cache[name] = pd.DataFrame(index=self._df.index)
        return self._cache[name]

    @property
    def open(self) -> pd.DataFrame:
        """2D DataFrame [Dates x Symbols] for Open prices."""
        return self._get_field("open")

    @property
    def high(self) -> pd.DataFrame:
        """2D DataFrame [Dates x Symbols] for High prices."""
        return self._get_field("high")

    @property
    def low(self) -> pd.DataFrame:
        """2D DataFrame [Dates x Symbols] for Low prices."""
        return self._get_field("low")

    @property
    def close(self) -> pd.DataFrame:
        """2D DataFrame [Dates x Symbols] for Close prices."""
        return self._get_field("close")

    @property
    def volume(self) -> pd.DataFrame:
        """2D DataFrame [Dates x Symbols] for Volume."""
        return self._get_field("volume")

    @property
    def turnover(self) -> pd.DataFrame:
        """2D DataFrame [Dates x Symbols] for Turnover. Computes close * volume if missing."""
        t = self._get_field("turnover")
        if t.empty and not self.close.empty and not self.volume.empty:
            t = self.close * self.volume
            self._cache["turnover"] = t
        return t

    @property
    def df(self) -> pd.DataFrame:
        """The underlying MultiIndex DataFrame."""
        return self._df

    @property
    def dates(self) -> pd.Index:
        return self._df.index

    @property
    def symbols(self) -> List[str]:
        if isinstance(self._df.columns, pd.MultiIndex):
            return list(self._df.columns.get_level_values(1).unique())
        return list(self._df.columns)

    @property
    def columns(self) -> pd.Index:
        return self._df.columns

    @property
    def index(self) -> pd.Index:
        return self._df.index

    @property
    def loc(self):
        return self._df.loc

    @property
    def iloc(self):
        return self._df.iloc

    def __contains__(self, item) -> bool:
        return item in self._df

    def __len__(self) -> int:
        return len(self._df)

    @property
    def shape(self) -> tuple:
        return self._df.shape

    @property
    def empty(self) -> bool:
        return self._df.empty

    def __getitem__(self, key):
        return self._df[key]

    def to_parquet(self, path: Union[str, Path], **kwargs):
        """Serialize the underlying MultiIndex DataFrame to parquet."""
        return self._df.to_parquet(path, **kwargs)

    def forward_returns(self, periods: int = 1, execution: str = "open_to_open") -> pd.DataFrame:
        """
        Compute point-in-time forward returns without lookahead bias.
        execution modes: 'open_to_open', 'open_to_close', 'close_to_close'.
        """
        if execution == "open_to_open":
            entry = self.open.shift(-1)
            exit_price = self.open.shift(-(1 + periods))
            return (exit_price / entry) - 1.0
        elif execution == "open_to_close":
            entry = self.open.shift(-1)
            exit_price = self.close.shift(-periods)
            return (exit_price / entry) - 1.0
        elif execution == "close_to_close":
            entry = self.close.shift(-1)
            exit_price = self.close.shift(-(1 + periods))
            return (exit_price / entry) - 1.0
        else:
            raise ValueError(f"Unknown execution mode: {execution}")

    def __repr__(self) -> str:
        sym_count = len(self.symbols)
        date_count = len(self.dates)
        return f"<qdata.Panel: {date_count} dates x {sym_count} symbols (OHLCV)>"


class DataReader:
    """
    High-performance market data reader initialized with an explicit data directory.

    Attributes:
    -----------
    data_dir : Path
        Resolved path to the market data directory.
    layer : str
        Default storage layer ('raw' or 'adjusted').
    catalog : CatalogManager
        Bound catalog manager for dataset and instrument queries.
    """

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        layer: str = "raw",
    ) -> None:
        if data_dir is not None:
            self.data_dir = Path(data_dir).resolve()
        else:
            self.data_dir = get_settings().data_dir.resolve()

        if not self.data_dir.exists():
            raise FileNotFoundError(f"qdata directory does not exist: {self.data_dir}")

        self.layer = layer
        self.catalog = CatalogManager(self.data_dir)
        self._datasets_cache: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None

    def __repr__(self) -> str:
        return f"DataReader(data_dir='{self.data_dir}', layer='{self.layer}')"

    def clear_cache(self) -> None:
        """Clear cached catalog metadata."""
        self._datasets_cache = None

    def _get_dataset_meta(self, symbol: str, timeframe: str, layer: str) -> Optional[Dict[str, Any]]:
        """Cached lookup for dataset metadata to eliminate N+1 disk reads in multi-symbol queries."""
        if self._datasets_cache is None:
            df = self.catalog.list_datasets()
            cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
            if not df.empty:
                for _, row in df.iterrows():
                    key = (
                        str(row["symbol"]).upper(),
                        normalize_timeframe(str(row["timeframe"])),
                        str(row["layer"]).lower(),
                    )
                    cache[key] = row.to_dict()
            self._datasets_cache = cache
        return self._datasets_cache.get((symbol.upper(), normalize_timeframe(timeframe), layer.lower()))

    def _resolve_partition_files(
        self,
        symbol: str,
        timeframe: str,
        start_dt: Optional[pd.Timestamp],
        end_dt: Optional[pd.Timestamp],
        layer: str,
    ) -> List[Path]:
        """
        Calculate the exact partition files that overlap [start_dt, end_dt] via date math.
        Avoids recursive directory scanning (rglob / os.walk) for O(1) file selection.
        """
        sym = symbol.upper()
        safe_sym = sym.replace("|", "_").replace(":", "_")
        norm_tf = normalize_timeframe(timeframe)
        base_dir = self.data_dir / layer / sym / norm_tf
        if not base_dir.exists():
            base_dir = self.data_dir / layer / safe_sym / norm_tf

        if not base_dir.exists():
            return []

        # If bounds are unspecified, consult bound catalog first (cached to avoid N+1 disk reads)
        if start_dt is None or end_dt is None:
            try:
                cat_ds = self._get_dataset_meta(sym, norm_tf, layer)
                if cat_ds:
                    if start_dt is None and cat_ds.get("start_ts") is not None:
                        start_dt = pd.to_datetime(cat_ds["start_ts"], utc=True)
                    if end_dt is None and cat_ds.get("end_ts") is not None:
                        end_dt = pd.to_datetime(cat_ds["end_ts"], utc=True)
            except Exception:
                pass

        # If still unbounded, grab all existing parquet files sorted
        if start_dt is None or end_dt is None:
            return sorted(base_dir.rglob("*.parquet"))

        # 1. Yearly partitions (1d)
        if not is_monthly_partition(norm_tf):
            candidate_files = []
            for year in range(start_dt.year, end_dt.year + 1):
                p = base_dir / f"{year}.parquet"
                if p.exists():
                    candidate_files.append(p)
            return candidate_files

        # 2. Monthly partitions (1min and intraday)
        candidate_files = []
        curr_y, curr_m = start_dt.year, start_dt.month
        end_y, end_m = end_dt.year, end_dt.month

        while (curr_y, curr_m) <= (end_y, end_m):
            p = base_dir / str(curr_y) / f"{curr_y:04d}-{curr_m:02d}.parquet"
            if p.exists():
                candidate_files.append(p)
            curr_m += 1
            if curr_m > 12:
                curr_m = 1
                curr_y += 1

        return candidate_files

    def _load_single(
        self,
        symbol: str,
        timeframe: str = "1min",
        start: Optional[Union[datetime, str, pd.Timestamp]] = None,
        end: Optional[Union[datetime, str, pd.Timestamp]] = None,
        columns: Optional[List[str]] = None,
        layer: Optional[str] = None,
        tz: Optional[str] = None,
        set_index: bool = True,
        as_arrow: bool = False,
    ) -> Union[pd.DataFrame, pa.Table]:
        """Internal loader for an individual symbol."""
        norm_tf = normalize_timeframe(timeframe)
        target_layer = layer or self.layer
        target_tz = "Asia/Kolkata" if tz and tz.upper() == "IST" else tz
        start_dt = _to_utc(start, target_tz)
        end_dt = _to_utc(end, target_tz)

        req_cols = list(columns) if columns else list(CANONICAL_COLUMNS)
        files = self._resolve_partition_files(symbol.upper(), norm_tf, start_dt, end_dt, target_layer)
        if not files:
            return _empty_result(req_cols, as_arrow, set_index, target_tz)

        # C++ Pushdown predicate in UTC
        filters = None
        if start_dt is not None:
            filters = (ds.field("ts") >= start_dt)
        if end_dt is not None:
            end_f = (ds.field("ts") <= end_dt)
            filters = (filters & end_f) if filters is not None else end_f

        # Column projection
        load_cols = list(req_cols)
        if set_index and "ts" not in load_cols:
            load_cols.insert(0, "ts")

        try:
            table = ds.dataset(files, format="parquet").to_table(columns=load_cols, filter=filters)
        except Exception:
            return _empty_result(req_cols, as_arrow, set_index, target_tz)

        if table.num_rows == 0:
            return _empty_result(req_cols, as_arrow, set_index, target_tz)

        # Zero-copy PyArrow handoff with in-place schema cast
        if as_arrow:
            if target_tz and "ts" in table.column_names:
                idx = table.schema.get_field_index("ts")
                table = table.set_column(idx, "ts", pc.cast(table["ts"], pa.timestamp("us", tz=target_tz)))
            return table

        # Pandas formatting
        df = table.to_pandas()
        if "ts" in df.columns:
            if not df["ts"].is_monotonic_increasing:
                df = df.sort_values("ts")

            if norm_tf == "1d":
                if target_tz and target_tz != "UTC":
                    df["ts"] = df["ts"].dt.tz_localize(None).dt.normalize().dt.tz_localize(target_tz)
                else:
                    df["ts"] = df["ts"].dt.normalize()
            elif target_tz:
                df["ts"] = df["ts"].dt.tz_convert(target_tz)

            if set_index:
                df = df.set_index("ts")
                df.index.name = "ts"
                if columns and "ts" not in columns:
                    df = df[[c for c in columns if c in df.columns]]

        return df

    def get_universe(self, name: str) -> List[str]:
        """Retrieve constituent symbols for a universe from catalog."""
        return self.catalog.get_universe_symbols(name)

    def list_universes(self) -> List[Dict[str, Any]]:
        """List all universes available in the catalog."""
        return self.catalog.list_universes()

    def load(
        self,
        symbol: Optional[Union[str, Sequence[str]]] = None,
        universe: Optional[str] = None,
        timeframe: str = "1min",
        start: Optional[Union[datetime, str, pd.Timestamp]] = None,
        end: Optional[Union[datetime, str, pd.Timestamp]] = None,
        columns: Optional[List[str]] = None,
        layer: Optional[str] = None,
        tz: Optional[str] = None,
        set_index: bool = True,
        as_arrow: bool = False,
        panel: bool = False,
        as_panel: bool = False,
    ) -> Union[pd.DataFrame, pa.Table, Dict[str, Union[pd.DataFrame, pa.Table]]]:
        """
        High-performance market data loader for backtesting and quantitative research.

        When a single symbol string is passed, returns a pd.DataFrame (or pa.Table).
        When a sequence of symbols is passed, returns a Dict[str, pd.DataFrame / pa.Table].
        If universe is passed, expands universe constituents from catalog.
        If panel=True, returns a wide panel DataFrame.
        """
        if universe:
            univ_symbols = self.get_universe(universe)
            if not univ_symbols:
                raise ValueError(f"Universe '{universe}' not found or contains no symbols in catalog.")
            symbol = univ_symbols
        elif symbol is None:
            raise ValueError("Either 'symbol' or 'universe' must be specified.")

        if panel or as_panel:
            return self.load_panel(
                symbols=symbol,
                timeframe=timeframe,
                fields=columns,
                start=start,
                end=end,
                layer=layer,
                tz=tz,
            )

        # Fast path for single symbol
        if isinstance(symbol, str):
            return self._load_single(
                symbol=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
                columns=columns,
                layer=layer,
                tz=tz,
                set_index=set_index,
                as_arrow=as_arrow,
            )

        # Multi-symbol handling -> Returns dictionary of streams
        symbols = [s.strip().upper() for s in symbol]
        if not symbols:
            return {}

        max_workers = min(16, max(1, len(symbols)))
        results: Dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_sym = {
                executor.submit(
                    self._load_single,
                    symbol=sym,
                    timeframe=timeframe,
                    start=start,
                    end=end,
                    columns=columns,
                    layer=layer,
                    tz=tz,
                    set_index=set_index,
                    as_arrow=as_arrow,
                ): sym
                for sym in symbols
            }
            for fut in future_to_sym:
                sym = future_to_sym[fut]
                results[sym] = fut.result()

        return results

    def load_panel(
        self,
        symbols: Optional[Union[str, Sequence[str]]] = None,
        universe: Optional[str] = None,
        timeframe: str = "1d",
        fields: Optional[Union[str, Sequence[str]]] = None,
        start: Optional[Union[datetime, str, pd.Timestamp]] = None,
        end: Optional[Union[datetime, str, pd.Timestamp]] = None,
        layer: Optional[str] = None,
        tz: Optional[str] = None,
        as_panel: bool = True,
    ) -> Union[Panel, pd.DataFrame]:
        """
        Load cross-sectional market data for multiple symbols into a wide panel.

        Parameters:
        -----------
        symbols : Optional[Union[str, Sequence[str]]]
            List of ticker symbols (or single string / comma-separated string).
        universe : Optional[str]
            Universe name to expand constituents from catalog.
        timeframe : str
            Bar timeframe (e.g. '1d', '1min'). Defaults to '1d'.
        fields : Optional[Union[str, Sequence[str]]]
            Column fields to load (e.g. ['open', 'high', 'low', 'close', 'volume'] or 'close').
            Defaults to all canonical OHLCV fields.
        start : Optional[Union[datetime, str, pd.Timestamp]]
            Start datetime bound (inclusive).
        end : Optional[Union[datetime, str, pd.Timestamp]]
            End datetime bound (inclusive).
        layer : Optional[str]
            Storage layer ('raw' or 'adjusted'). Defaults to reader's layer.
        tz : Optional[str]
            Target timezone string (e.g. 'Asia/Kolkata', 'IST', 'UTC').
        as_panel : bool
            If True (default), returns a `Panel` instance providing `.close`, `.open`, `.volume` access.
            If False, returns raw MultiIndex `pd.DataFrame`.

        Returns:
        --------
        Union[Panel, pd.DataFrame]
        """
        target_tz = "Asia/Kolkata" if tz and tz.upper() == "IST" else tz
        norm_tf = normalize_timeframe(timeframe)
        target_layer = layer or self.layer

        # Parse universe or symbols
        if universe:
            univ_symbols = self.get_universe(universe)
            if not univ_symbols:
                raise ValueError(f"Universe '{universe}' not found or contains no symbols in catalog.")
            symbols = univ_symbols
        elif symbols is None:
            raise ValueError("Either 'symbols' or 'universe' must be specified.")

        # Parse symbols
        if isinstance(symbols, str):
            sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
        else:
            sym_list = [str(s).strip().upper() for s in symbols if str(s).strip()]
        sym_list = list(dict.fromkeys(sym_list))

        # Parse fields
        if fields is None:
            field_list = [c for c in CANONICAL_COLUMNS if c not in ("ts", "provider", "ingested_at")]
        elif isinstance(fields, str):
            field_list = [f.strip().lower() for f in fields.split(",") if f.strip()]
        else:
            field_list = [str(f).strip().lower() for f in fields if str(f).strip()]
        field_list = [f for f in field_list if f != "ts"]
        if not field_list:
            field_list = [c for c in CANONICAL_COLUMNS if c not in ("ts", "provider", "ingested_at")]
        field_list = list(dict.fromkeys(field_list))

        # Expected columns MultiIndex (field, symbol)
        expected_cols = pd.MultiIndex.from_tuples(
            [(f, s) for f in field_list for s in sym_list],
            names=["field", "symbol"],
        )

        if not sym_list:
            empty_idx = pd.DatetimeIndex([], name="ts", tz=target_tz or "UTC")
            return pd.DataFrame(index=empty_idx, columns=expected_cols)

        # Parallel load single symbol streams
        max_workers = min(16, max(1, len(sym_list)))
        load_cols = list(field_list)
        if "ts" not in load_cols:
            load_cols.insert(0, "ts")

        dfs: Dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_sym = {
                executor.submit(
                    self._load_single,
                    symbol=sym,
                    timeframe=norm_tf,
                    start=start,
                    end=end,
                    columns=load_cols,
                    layer=target_layer,
                    tz=tz,
                    set_index=True,
                    as_arrow=False,
                ): sym
                for sym in sym_list
            }
            for fut in future_to_sym:
                sym = future_to_sym[fut]
                dfs[sym] = fut.result()

        # Combine into wide panel
        valid_dfs = {s: d for s, d in dfs.items() if d is not None and not d.empty}
        if valid_dfs:
            # Concat with keys=symbol -> MultiIndex: (symbol, field)
            merged = pd.concat(valid_dfs, axis=1)
            merged.columns.names = ["symbol", "field"]
            merged = merged.swaplevel(axis=1)
            merged.columns.names = ["field", "symbol"]
            panel = merged.reindex(columns=expected_cols)
        else:
            empty_idx = pd.DatetimeIndex([], name="ts", tz=target_tz or "UTC")
            panel = pd.DataFrame(index=empty_idx, columns=expected_cols)

        panel = panel.sort_index()
        panel.index.name = "ts"
        return Panel(panel) if as_panel else panel

    def list_symbols(self, layer: Optional[str] = None) -> List[str]:
        """List all symbols stored in this data directory."""
        target_layer = layer or self.layer
        layer_dir = self.data_dir / target_layer
        if not layer_dir.exists():
            return []
        return sorted([d.name for d in layer_dir.iterdir() if d.is_dir()])

    def list_timeframes(self, symbol: str, layer: Optional[str] = None) -> List[str]:
        """List all available timeframes for a given symbol."""
        target_layer = layer or self.layer
        sym_dir = self.data_dir / target_layer / symbol.strip().upper()
        if not sym_dir.exists():
            return []
        return sorted([d.name for d in sym_dir.iterdir() if d.is_dir()])

    def dataset_info(
        self,
        symbol: str,
        timeframe: str = "1min",
        layer: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get catalog metadata for a dataset."""
        target_layer = layer or self.layer
        return self.catalog.get_dataset(symbol, timeframe, layer=target_layer)


def load_panel(
    symbols: Union[str, Sequence[str]],
    timeframe: str = "1d",
    fields: Optional[Union[str, Sequence[str]]] = None,
    start: Optional[Union[datetime, str, pd.Timestamp]] = None,
    end: Optional[Union[datetime, str, pd.Timestamp]] = None,
    layer: Optional[str] = None,
    tz: Optional[str] = None,
    data_dir: Optional[Union[str, Path]] = None,
    reader: Optional[DataReader] = None,
    as_panel: bool = True,
) -> Union[Panel, pd.DataFrame]:
    """
    Load cross-sectional market data for multiple symbols into a wide Panel.

    Convenience function that instantiates a DataReader and delegates to DataReader.load_panel.
    """
    r = reader or DataReader(data_dir=data_dir, layer=layer or "raw")
    return r.load_panel(
        symbols=symbols,
        timeframe=timeframe,
        fields=fields,
        start=start,
        end=end,
        layer=layer,
        tz=tz,
        as_panel=as_panel,
    )


__all__ = ["DataReader", "load_panel", "Panel"]
