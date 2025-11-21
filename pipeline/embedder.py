# pipeline/embedder.py
from sentence_transformers import SentenceTransformer
import numpy as np

EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")  # fast, free

def embed_texts(texts):
    # texts: list[str]
    embs = EMBED_MODEL.encode(texts, convert_to_numpy=True)
    return embs.astype("float32")
