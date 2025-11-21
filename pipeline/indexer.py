# pipeline/indexer.py
import os, faiss, numpy as np
from pathlib import Path
INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "faiss_index")
os.makedirs(INDEX_DIR, exist_ok=True)
INDEX_FILE = os.path.join(INDEX_DIR, "index.faiss")
META_FILE = os.path.join(INDEX_DIR, "meta.npy")  # to hold metadata (doc_id, chunk_id)

DIM = 384  # all-MiniLM-L6-v2 dim

def create_index():
    index = faiss.IndexFlatL2(DIM)
    return index

def save_index(index, meta):
    faiss.write_index(index, INDEX_FILE)
    # meta is list of (doc_id, chunk_id)
    import numpy as np
    np.save(META_FILE, np.array(meta, dtype=np.int64))

def load_index():
    if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
        index = faiss.read_index(INDEX_FILE)
        meta = list(np.load(META_FILE).tolist())
        return index, meta
    else:
        return create_index(), []

# utilities
def add_embeddings(index, meta, embeddings, metadata_pairs):
    # embeddings: np.array (n, DIM)
    index.add(embeddings)
    meta.extend(metadata_pairs)
    return index, meta

def search(index, meta, query_emb, top_k=4):
    if index.ntotal == 0:
        return []
    D, I = index.search(query_emb.reshape(1, -1), top_k)
    results = []
    for idx in I[0]:
        if idx == -1: continue
        results.append(meta[idx])  # (doc_id, chunk_id)
    return results
