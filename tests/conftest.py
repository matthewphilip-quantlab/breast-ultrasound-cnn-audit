"""Shared fixtures."""

import pandas as pd
import pytest

from src.data.common import ROOT, load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def manifest(cfg):
    return pd.read_csv(ROOT / cfg["paths"]["manifest"], keep_default_na=False)
