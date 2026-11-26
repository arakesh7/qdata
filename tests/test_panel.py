import pytest
import pandas as pd
import numpy as np
from qdata import Panel


@pytest.fixture
def sample_multiindex_df():
    dates = pd.date_range("2024-01-01", periods=10, freq="B", name="ts")
    symbols = ["RELIANCE", "TCS", "INFY"]
    fields = ["open", "high", "low", "close", "volume"]

    cols = pd.MultiIndex.from_tuples(
        [(f, s) for f in fields for s in symbols],
        names=["field", "symbol"]
    )
    np.random.seed(42)
    data = np.random.rand(10, len(cols)) * 100 + 1000
    return pd.DataFrame(data, index=dates, columns=cols)


def test_panel_attribute_access(sample_multiindex_df):
    panel = Panel(sample_multiindex_df)

    assert panel.close.shape == (10, 3)
    assert panel.open.shape == (10, 3)
    assert panel.high.shape == (10, 3)
    assert panel.low.shape == (10, 3)
    assert panel.volume.shape == (10, 3)
    assert panel.turnover.shape == (10, 3)

    assert list(panel.close.columns) == ["RELIANCE", "TCS", "INFY"]
    assert panel.dates.equals(sample_multiindex_df.index)
    assert set(panel.symbols) == {"RELIANCE", "TCS", "INFY"}
    assert panel.shape == sample_multiindex_df.shape
    assert not panel.empty


def test_panel_indexing_compatibility(sample_multiindex_df):
    panel = Panel(sample_multiindex_df)
    # Direct dictionary/column access
    close_sub = panel["close"]
    assert close_sub.shape == (10, 3)


def test_panel_forward_returns(sample_multiindex_df):
    panel = Panel(sample_multiindex_df)
    fwd = panel.forward_returns(periods=1, execution="open_to_open")
    assert fwd.shape == (10, 3)
    assert pd.isna(fwd.iloc[-1, 0])
