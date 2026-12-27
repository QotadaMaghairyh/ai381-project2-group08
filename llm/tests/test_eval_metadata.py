"""Tests for evaluation report metadata."""

import hashlib
from copy import deepcopy
from datetime import datetime

import pytest

from llm.eval.metadata import (
    build_metadata,
    compare_metadata,
    file_hash,
    validate_metadata,
)


@pytest.fixture
def metadata(tmp_path, monkeypatch):
    golden = tmp_path / "golden.jsonl"
    sources = tmp_path / "sources.json"

    golden.write_text("test dataset", encoding="utf-8")
    sources.write_text('["churn.md"]', encoding="utf-8")

    monkeypatch.setattr(
        "llm.eval.metadata.git_commit_sha",
        lambda: "a" * 40,
    )

    return build_metadata(
        golden,
        sources,
        "test-model:latest",
        {"temperature": 0, "seed": 42},
    )


def test_file_hash(tmp_path):
    path = tmp_path / "data.txt"
    path.write_bytes(b"test data")

    assert file_hash(path) == hashlib.sha256(
        b"test data"
    ).hexdigest()


def test_metadata_generation(metadata):
    assert metadata["golden_dataset_hash"] == hashlib.sha256(
        b"test dataset"
    ).hexdigest()

    assert metadata["approved_sources_hash"] == hashlib.sha256(
        b'["churn.md"]'
    ).hexdigest()

    assert metadata["llm_model"] == "test-model:latest"
    assert metadata["git_commit_sha"] == "a" * 40
    assert metadata["runtime_configuration"] == {
        "temperature": 0,
        "seed": 42,
    }

    timestamp = datetime.fromisoformat(
        metadata["evaluation_timestamp"]
    )

    assert timestamp.utcoffset().total_seconds() == 0


@pytest.mark.parametrize("field,value", [
    ("golden_dataset_hash", "invalid"),
    ("approved_sources_hash", "invalid"),
    ("git_commit_sha", "invalid"),
    ("llm_model", ""),
    ("llm_model", "private@example.com"),
    ("runtime_configuration", {}),
    ("runtime_configuration", {"api_key": "test-secret"}),
    ("runtime_configuration", {"password": "test-secret"}),
    ("runtime_configuration", {"temperature": "secret"}),
    ("runtime_configuration", {"temperature": float("nan")}),
    ("runtime_configuration", {"temperature": float("inf")}),
    ("runtime_configuration", {"seed": True}),
    ("evaluation_timestamp", "invalid"),
    ("evaluation_timestamp", "2026-12-25T12:00:00"),
])
def test_invalid_metadata_rejected(metadata, field, value):
    metadata[field] = value

    with pytest.raises(ValueError):
        validate_metadata(metadata)


def test_compatible_metadata(metadata):
    assert compare_metadata(
        metadata, deepcopy(metadata)
    ) == []
