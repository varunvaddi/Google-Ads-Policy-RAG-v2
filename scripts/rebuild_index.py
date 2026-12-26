"""
Remove scraping leftovers and duplicate sections, then rebuild the search indexes.

Run from the project root:  python scripts/rebuild_index.py
Undo:  git checkout data/processed/chunks.json
       cp data/embeddings/backup/* data/embeddings/
"""

import json
import pickle
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CHUNKS = Path("data/processed/chunks.json")
OUT = Path("data/embeddings")
JUNK_TITLES = {"was this helpful?", "need help?", "report an ad", "troubleshooter"}
FOOTER = re.compile(r"was this (article )?helpful\??|send feedback|how can we improve it\??", re.I)


def clean(chunks):
    kept, seen = [], set()
    for chunk in chunks:
        if chunk["metadata"]["hierarchy"][-1].strip().lower() in JUNK_TITLES:
            continue
        text = FOOTER.sub("", chunk["content"]).strip()
        # the same section is filed under two folders: compare without the path line
        body = " ".join(re.sub(r"^Policy:.*\n", "", text).split())
        if len(body) < 80 or body in seen:
            continue
        seen.add(body)
        kept.append({**chunk, "content": text})
    return kept


def main():
    import faiss
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from src.retrieval.bm25_search import BM25Search

    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    kept = clean(chunks)
    print(f"Chunks: {len(chunks)} -> {len(kept)}")

    OUT.mkdir(parents=True, exist_ok=True)
    backup = OUT / "backup"
    if not backup.exists():
        backup.mkdir()
        for f in OUT.iterdir():
            if f.is_file():
                shutil.copy(f, backup / f.name)

    texts = [c["content"] for c in kept]
    vectors = SentenceTransformer("BAAI/bge-large-en-v1.5").encode(
        texts, normalize_embeddings=True, show_progress_bar=True).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    CHUNKS.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    np.save(OUT / "embeddings.npy", vectors)
    faiss.write_index(index, str(OUT / "faiss.index"))
    with open(OUT / "bm25.pkl", "wb") as f:
        pickle.dump(BM25Okapi([BM25Search._tokenize(None, t) for t in texts]), f)
    (OUT / "metadata.json").write_text(json.dumps([c["metadata"] for c in kept]))
    print("Indexes rebuilt.")


if __name__ == "__main__":
    main()
