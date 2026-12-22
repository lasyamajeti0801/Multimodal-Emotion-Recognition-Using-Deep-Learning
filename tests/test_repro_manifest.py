"""Unit tests for reproducibility manifest capture."""

from __future__ import annotations

from ml.common.repro_manifest import collect_repro_manifest, format_manifest_markdown
from ml.common.seed import set_global_seed


def test_collect_and_format_manifest() -> None:
    set_global_seed(123)
    m = collect_repro_manifest(seed=123)
    d = m.to_dict()
    assert d["seed"] == 123
    assert d["torch_version"]
    assert d["numpy_version"]
    md = format_manifest_markdown(m)
    assert "| Seed | `123`" in md
    assert "| PyTorch |" in md
