"""Shared helpers for the data scripts."""

import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path="configs/data.yaml"):
    """Load the YAML data configuration."""
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path):
    """Return the SHA-256 hex digest of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
