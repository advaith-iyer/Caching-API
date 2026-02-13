import time
import hashlib
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel
from cachetools import TTLCache
from sentence_transformers import SentenceTransformer

app = FastAPI()

# -----------------------------
# CONFIG
# -----------------------------
MODEL_COST_PER_1M = 0.40
AVG_TOKENS = 300
TTL_SECONDS = 86400
CACHE_MAX = 2000
SIM_THRESHOLD = 0.95

# -----------------------------
# CACHE STORAGE
# -----------------------------
cache = TTLCache(maxsize=CACHE_MAX, ttl=TTL_SECONDS)
embedding_store = {}

# -----------------------------
# ANALYTICS
# -----------------------------
stats = {
    "totalRequests": 0,
    "cacheHits": 0,
    "cacheMisses": 0
}

# -----------------------------
# EMBEDDING MODEL
# -----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# REQUEST SCHEMA
# -----------------------------
class QueryRequest(BaseModel):
    query: str
    application: str

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def md5_hash(text):
    return hashlib.md5(text.encode()).hexdigest()

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def fake_llm_call(query):
    time.sleep(0.8)  # simulate API latency
    return f"Moderation result for: {query}"

# -----------------------------
# MAIN ENDPOINT
# -----------------------------
@app.get("/")
def root():
    return {"status": "Caching API running"}

@app.post("/")
def query_endpoint(req: QueryRequest):

    start = time.time()
    stats["totalRequests"] += 1

    key = md5_hash(req.query)

    # ---------- EXACT MATCH ----------
    if key in cache:
        stats["cacheHits"] += 1
        return {
            "answer": cache[key]["answer"],
            "cached": True,
            "latency": int((time.time() - start) * 1000),
            "cacheKey": key
        }

    # ---------- SEMANTIC MATCH ----------
    query_emb = embed_model.encode(req.query)

    for existing_key, emb in embedding_store.items():
        if cosine_similarity(query_emb, emb) > SIM_THRESHOLD:
            stats["cacheHits"] += 1
            return {
                "answer": cache[existing_key]["answer"],
                "cached": True,
                "latency": int((time.time() - start) * 1000),
                "cacheKey": existing_key
            }

    # ---------- CACHE MISS ----------
    stats["cacheMisses"] += 1

    response = fake_llm_call(req.query)

    cache[key] = {"answer": response}
    embedding_store[key] = query_emb

    return {
        "answer": response,
        "cached": False,
        "latency": int((time.time() - start) * 1000),
        "cacheKey": key
    }

# -----------------------------
# ANALYTICS ENDPOINT
# -----------------------------
@app.get("/analytics")
def analytics():

    total = stats["totalRequests"]
    hits = stats["cacheHits"]
    misses = stats["cacheMisses"]

    hit_rate = hits / total if total else 0

    baseline_cost = (total * AVG_TOKENS * MODEL_COST_PER_1M) / 1_000_000
    actual_cost = (misses * AVG_TOKENS * MODEL_COST_PER_1M) / 1_000_000
    savings = baseline_cost - actual_cost

    return {
        "hitRate": round(hit_rate, 2),
        "totalRequests": total,
        "cacheHits": hits,
        "cacheMisses": misses,
        "cacheSize": len(cache),
        "costSavings": round(savings, 2),
        "savingsPercent": round(hit_rate * 100, 2),
        "strategies": [
            "exact match",
            "semantic similarity",
            "LRU eviction",
            "TTL expiration"
        ]
    }
