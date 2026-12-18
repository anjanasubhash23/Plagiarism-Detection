import json
from pathlib import Path

import pytest

from srot.canonical import split_sentences

ROOT = Path(__file__).resolve().parents[1]


def all_corpus_sentences() -> list[str]:
    rows = [
        json.loads(line)
        for line in (ROOT / "data/corpus/manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return [
        sentence
        for row in rows
        if row["path"]
        for sentence in split_sentences((ROOT / row["path"]).read_text(encoding="utf-8"))
    ]


@pytest.fixture(scope="session")
def corpus_sentences() -> list[str]:
    """Every 4th corpus sentence (~140, all four topics): broad but fast."""
    return all_corpus_sentences()[::4]


@pytest.fixture(autouse=True)
def offline_llm(tmp_path, monkeypatch):
    """No test may reach a real LLM: empty temporary cache + offline mode."""
    monkeypatch.setenv("SROT_LLM_CACHE_DIR", str(tmp_path / "llm_cache"))
    monkeypatch.setenv("SROT_LLM_OFFLINE", "1")
