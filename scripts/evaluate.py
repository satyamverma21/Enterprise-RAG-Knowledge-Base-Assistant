"""Run retrieval metrics against evaluation/questions.json.

Each item is: {"question": str, "relevant_chunk_ids": [str]}.
The runner intentionally uses the live API so embedding, Qdrant, and reranking latency are measured together.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request


def request(url, token, question, limit=10):
    query = urllib.parse.urlencode({"query": question, "limit": limit})
    req = urllib.request.Request(f"{url}/documents/search?{query}", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.loads(response.read())


def main():
    dataset = json.load(open("evaluation/questions.json", encoding="utf-8"))
    if len(dataset) < 100:
        raise SystemExit("evaluation/questions.json must contain at least 100 labelled questions")
    base = os.getenv("API_URL", "http://localhost:8000")
    token = os.environ["EVAL_TOKEN"]
    recalls, reciprocal, ndcgs, latencies = [], [], [], []
    for item in dataset:
        started = time.perf_counter(); result = request(base, token, item["question"]); latencies.append(time.perf_counter() - started)
        actual = [f'{entry["chunk"]["document_id"]}:{entry["chunk"]["chunk_index"]}' for entry in result["results"]]
        relevant = set(item["relevant_chunk_ids"])
        hits = [i for i, chunk_id in enumerate(actual, 1) if chunk_id in relevant]
        recalls.append(bool(hits)); reciprocal.append(1 / hits[0] if hits else 0); ndcgs.append(sum(1 / __import__("math").log2(i + 1) for i in hits))
    report = {"questions": len(dataset), "recall_at_k": sum(recalls) / len(recalls), "mrr": sum(reciprocal) / len(reciprocal), "ndcg": sum(ndcgs) / len(ndcgs), "mean_latency_ms": sum(latencies) / len(latencies) * 1000}
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
