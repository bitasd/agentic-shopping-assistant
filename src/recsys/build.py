"""Offline build: data -> embeddings -> FAISS index; carts -> co-occurrence/lift.

    uv run --extra build python -m recsys.build [--regen-data]

Writes artifacts/ (faiss.index, embeddings.npy, cooc.npz, manifest.json). The server only
*loads* these, so sentence-transformers/torch never ship in the runtime image.
"""

from __future__ import annotations

import os

# torch and faiss each ship their own OpenMP runtime; on macOS loading both in one process
# segfaults when OpenMP spins up multiple threads. Single-threaded is plenty for 300 items.
# Must be set before either library is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from recsys import data
from recsys.catalog import Catalog
from recsys.complements import cooccurrence, lift_matrix
from recsys.substitutes import build_index, product_text

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-d, small and fast on CPU
MIN_SUPPORT = 3


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--regen-data", action="store_true")
    args = ap.parse_args()

    if args.regen_data or not (args.data_dir / "catalog.parquet").exists():
        data.main(args.data_dir)
    catalog = Catalog.load(args.data_dir / "catalog.parquet")
    carts = pd.read_parquet(args.data_dir / "carts.parquet")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    from sentence_transformers import SentenceTransformer  # heavy import, build-time only

    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    texts = [product_text(catalog.products[pid]) for pid in catalog.ids]
    emb = model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    np.save(args.out / "embeddings.npy", emb.astype("float32"))
    faiss.write_index(build_index(emb), str(args.out / "faiss.index"))
    print(f"embeddings: {emb.shape} in {time.perf_counter() - t0:.1f}s")

    C, counts, n_carts = cooccurrence(carts, catalog)
    lift = lift_matrix(C, counts, n_carts, MIN_SUPPORT)
    np.savez_compressed(args.out / "cooc.npz", lift=lift, counts=counts, C=C, n_carts=n_carts)
    print(f"co-occurrence: {n_carts} carts, {(lift > 0).sum() // 2} item pairs with "
          f"support >= {MIN_SUPPORT}")

    manifest = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "embed_model": EMBED_MODEL,
        "embed_dim": int(emb.shape[1]),
        "n_products": len(catalog),
        "n_carts": n_carts,
        "min_support": MIN_SUPPORT,
        "catalog_sha": _sha(args.data_dir / "catalog.parquet"),
        "carts_sha": _sha(args.data_dir / "carts.parquet"),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {args.out}/ (manifest: {manifest['catalog_sha']})")


if __name__ == "__main__":
    main()
