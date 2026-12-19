from datetime import date
from pathlib import Path

import pytest

from chronorag.pipeline import ChronoRAG

CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"
TODAY = date(2026, 12, 17)


@pytest.fixture(scope="session")
def rag():
    return ChronoRAG.from_dir(CORPUS, embedder="hashing", generator="extractive")
