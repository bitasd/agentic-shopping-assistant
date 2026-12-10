from pathlib import Path

import pytest

from recsys.catalog import Catalog

ARTIFACTS = Path("artifacts")
needs_artifacts = pytest.mark.skipif(
    not (ARTIFACTS / "faiss.index").exists(),
    reason="run `uv run --extra build python -m recsys.build` first",
)


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog.load("data/catalog.parquet")
