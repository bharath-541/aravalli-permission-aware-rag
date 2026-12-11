"""Retrieval-only 300-question benchmark; no Groq calls."""
import json
import random
import statistics
import time
from pathlib import Path

from backend.retriever import _vectors, retrieve_with_vectors

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    questions = json.loads((DATA / "eval_questions.json").read_text())
    rng = random.Random(42)
    allowed_sets = []
    for item in questions:
        other = [f"PRJ-{i:03d}" for i in range(1, 901)
                 if f"PRJ-{i:03d}" != item["expected_project_id"]]
        allowed_sets.append([item["expected_project_id"], *rng.sample(other, 11)])
    results = []
    for technique in ("dense", "hybrid", "hybrid_rerank"):
        samples = {strategy: {"hits": [], "counts": [], "latencies": []}
                   for strategy in ("P1", "P2", "P3", "P4")}
        for index, item in enumerate(questions):
            embed_start = time.perf_counter()
            vectors = _vectors(item["question"], technique)
            embed_ms = (time.perf_counter() - embed_start) * 1000
            for strategy in samples:
                start = time.perf_counter()
                chunks = retrieve_with_vectors(allowed_sets[index], strategy, technique, vectors)
                sample = samples[strategy]
                sample["latencies"].append(embed_ms + (time.perf_counter() - start) * 1000)
                sample["hits"].append(any(c["chunk_id"] == item["expected_chunk_id"] for c in chunks))
                sample["counts"].append(len(chunks))
            if (index + 1) % 25 == 0:
                print(f"{technique}: {index+1}/300 questions, all P1-P4", flush=True)
        for strategy, sample in samples.items():
            hits, counts, latencies = sample["hits"], sample["counts"], sample["latencies"]
            ordered = sorted(latencies)
            row = {
                "strategy": strategy, "technique": technique,
                "questions": len(questions), "recall_at_5": round(sum(hits) / len(hits), 4),
                "average_permitted_chunks": round(statistics.mean(counts), 2),
                "p50_latency_ms": round(statistics.median(latencies), 1),
                "p95_latency_ms": round(ordered[int(.95 * (len(ordered)-1))], 1),
            }
            results.append(row)
            DATA.mkdir(exist_ok=True)
            (DATA / "benchmark_results.json").write_text(json.dumps({
                "dataset_questions": len(questions), "results": results,
                "status": "complete" if len(results) == 12 else "partial",
                "note": "Measured on this synthetic 9k-chunk dataset; not the PDF's published Table 82.1 values.",
            }, indent=2))
            print(row, flush=True)
    print("| Strategy | Technique | Recall@5 | Permitted /5 | p50 ms | p95 ms |")
    print("|---|---|---:|---:|---:|---:|")
    for row in results:
        print(f"| {row['strategy']} | {row['technique']} | {row['recall_at_5']:.1%} | "
              f"{row['average_permitted_chunks']} | {row['p50_latency_ms']} | {row['p95_latency_ms']} |")


if __name__ == "__main__":
    main()
