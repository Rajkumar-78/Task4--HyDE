from pathlib import Path
import json, re, time
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "chunks.jsonl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def load_chunks(path=DATA):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

class Retrieval:
    def __init__(self, chunks=None):
        self.chunks = chunks or load_chunks()
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.model = SentenceTransformer(MODEL_NAME)
        self.vectors = self.model.encode([c["text"] for c in self.chunks],
                                         normalize_embeddings=True)
    def bm25_search(self, query, top_k=3):
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in order]
    def vector_search(self, query, top_k=3):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.vectors @ q
        order = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in order]
    def show(self, indices):
        return [self.chunks[i] for i in indices]

def hit_at_k(indices, expected_id, chunks, k=3):
    return any(chunks[i]["id"] == expected_id for i in indices[:k])

def print_table(headers, rows):
    widths = [max(len(str(x)) for x in [h] + [r[i] for r in rows]) for i,h in enumerate(headers)]
    print(" | ".join(h.ljust(widths[i]) for i,h in enumerate(headers)))
    print("-+-".join("-"*w for w in widths))
    for row in rows:
        print(" | ".join(str(v).ljust(widths[i]) for i,v in enumerate(row)))
