"""Shared test fixtures. Every number in these tests is invented; none comes from a site's data."""

import json

import pandas as pd
import pytest

from utils.config import ENV_CONFIG_OVERRIDES, ENV_CONFIG_PATH, load_config

T0 = pd.Timestamp("2030-01-01 08:00", tz="UTC")   # an invented time zero (ED arrival)


def hours(h: float) -> pd.Timestamp:
    return T0 + pd.to_timedelta(float(h), unit="h")


@pytest.fixture
def make_cfg(tmp_path, monkeypatch):
    """make_cfg(**settings) -> StudyConfig reading a config file in tmp_path, outputs in tmp_path."""
    monkeypatch.delenv(ENV_CONFIG_PATH, raising=False)
    monkeypatch.delenv(ENV_CONFIG_OVERRIDES, raising=False)

    def _make(**settings):
        raw = {"site_name": "TEST", "data_directory": str(tmp_path), "timezone": "America/Chicago",
               "cohort_mode": "ohca_icd", "final_dir": str(tmp_path / "final"),
               "intermediate_dir": str(tmp_path / "inter")} | settings
        path = tmp_path / "config.json"
        path.write_text(json.dumps(raw))
        return load_config(path)

    return _make
