"""Contract checks ensuring .env.example remains synchronized with runtime config."""

from __future__ import annotations

from pathlib import Path


def test_env_example_contains_expected_keys() -> None:
    env_file = Path(".env.example")
    assert env_file.exists()
    content = env_file.read_text(encoding="utf-8")
    for expected_key in ("DATABASE_URL=", "MER_DEVICE=", "MER_ENABLE_HF_DOWNLOAD="):
        assert expected_key in content
