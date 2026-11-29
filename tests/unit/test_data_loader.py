import pandas as pd
import pytest
from src.config import (
    DISCOVERY_START,
    DISCOVERY_END,
    VALIDATION_START,
    VALIDATION_END,
    HOLDOUT_START,
    WF_DEV_START,
    WF_DEV_END,
    WF_DEFAULT_PURGE_HOURS,
    WF_DEV_BLOCKS,
    STANDARD_FRICTION_COST,
    STRESS_FRICTION_COST,
)
from src.data_loader import load_ohlcv

def test_partitioning_constants():
    # Verify SPEC-EVAL-001 constants (2026-09 data extension)
    assert DISCOVERY_START == "2020-01-01"
    assert DISCOVERY_END == "2025-04-30"
    assert VALIDATION_START == "2025-05-01"
    assert VALIDATION_END == "2026-03-31"
    assert HOLDOUT_START == "2026-04-01"


def test_wf_dev_universe_and_holdout_seal_v1():
    assert WF_DEV_START == "2020-01-01"
    assert WF_DEV_END == "2026-03-31"
    assert WF_DEFAULT_PURGE_HOURS == 168
    assert STANDARD_FRICTION_COST == 0.0040
    assert STRESS_FRICTION_COST == 0.0060
    assert pd.Timestamp(WF_DEV_END) < pd.Timestamp(HOLDOUT_START)

    assert len(WF_DEV_BLOCKS) == 6
    assert WF_DEV_BLOCKS[0][1] == WF_DEV_START
    assert WF_DEV_BLOCKS[-1][2] == WF_DEV_END
    for i in range(len(WF_DEV_BLOCKS) - 1):
        end_cur = pd.Timestamp(WF_DEV_BLOCKS[i][2])
        start_next = pd.Timestamp(WF_DEV_BLOCKS[i + 1][1])
        assert end_cur + pd.Timedelta(days=1) == start_next, "WF blocks must be contiguous and non-overlapping"


def test_load_ohlcv_multi_file(tmp_path, monkeypatch):
    symbol_dir = tmp_path / "TEST_1m"
    symbol_dir.mkdir()

    # Create two monthly CSV files
    df1 = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=10, freq="1min"),
        "open": 100, "high": 105, "low": 95, "close": 102, "volume": 10
    })
    df2 = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01 00:10:00", periods=10, freq="1min"),
        "open": 102, "high": 108, "low": 101, "close": 107, "volume": 20
    })
    df1.to_csv(symbol_dir / "TEST_OHLC_202401.csv", index=False)
    df2.to_csv(symbol_dir / "TEST_OHLC_202402.csv", index=False)

    monkeypatch.setattr("src.data_loader.get_symbol_dir", lambda sym, tf: symbol_dir)
    res = load_ohlcv(symbol="TEST", timeframe="1m")
    assert len(res) == 20
    assert res.index.name == "datetime"
    assert res.index[0] == pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    assert res.index[-1] == pd.Timestamp("2024-01-01 00:19:00", tz="UTC")
