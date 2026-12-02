"""Embed every task's intent string (text-embedding-3-large), L2-normalize, and cache.

The task distance of a pair is ||e(theta) - e(theta')||_2 of the normalized embeddings.

    python embed_tasks.py --run_dir runs/check5 --budget 4.0
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from common import Ledger, dump_json, load_api_key

EMBED_MODEL = "text-embedding-3-large"


def text_key(text):
    return hashlib.sha256(f"{EMBED_MODEL}|{text}".encode()).hexdigest()


def load_embeddings(run_dir):
    p = Path(run_dir) / "embeddings.json"
    return json.load(open(p)) if p.exists() else {"model": EMBED_MODEL, "vectors": {}}


def task_distance(emb, a, b):
    va, vb = np.array(emb["vectors"][text_key(a)]), np.array(emb["vectors"][text_key(b)])
    return float(np.linalg.norm(va - vb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--budget", type=float, required=True)
    args = ap.parse_args()
    run = Path(args.run_dir)
    if not load_api_key():
        sys.exit("OPENAI_API_KEY not found")
    from openai import OpenAI
    client = OpenAI()
    tasks = json.load(open(run / "tasks.json"))["tasks"]
    emb = load_embeddings(run)
    texts = sorted({t["goal"] for t in tasks if text_key(t["goal"]) not in emb["vectors"]})
    ledger = Ledger(run / "spend.json", args.budget)
    for i in range(0, len(texts), 100):
        ledger.check()
        batch = texts[i:i + 100]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        ledger.add(EMBED_MODEL, resp.usage.prompt_tokens, 0, 0, "embedding")
        for t, d in zip(batch, resp.data):
            v = np.array(d.embedding, dtype=float)
            emb["vectors"][text_key(t)] = (v / np.linalg.norm(v)).tolist()
        emb["response_model"] = resp.model
    dump_json(emb, run / "embeddings.json")
    print(f"embedded {len(texts)} new intents ({len(emb['vectors'])} total); spent ${ledger.spent:.4f}")


if __name__ == "__main__":
    main()
