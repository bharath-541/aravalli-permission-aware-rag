"""One-command dataset, live RBAC, and Qdrant seeding."""
import argparse
import json
import random
import uuid
from pathlib import Path

import psycopg
from fastembed import LateInteractionTextEmbedding, SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from backend.auth import settings
from pipeline.build_dataset import build

DATA = Path(__file__).resolve().parents[1] / "data"
COLLECTION = "aravalli_chunks"
DENSE = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE = "Qdrant/bm25"
COLBERT = "colbert-ir/colbertv2.0"


def seed_postgres():
    rng = random.Random(42)
    with psycopg.connect(settings().postgres_dsn) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS user_project_assignments (
            user_id TEXT NOT NULL, project_id TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'engineer', granted_at TIMESTAMPTZ DEFAULT NOW(),
            PRIMARY KEY (user_id, project_id))""")
        conn.execute("DELETE FROM user_project_assignments")
        for i in range(1, 21):
            user_id = f"eng_{i:02d}"
            count = 12 if i <= 18 else (8 if i == 19 else 16)
            pool = list(range(2, 901)) if i == 2 else list(range(1, 901))
            projects = rng.sample(pool, count)
            if i == 1 and 1 not in projects:
                projects[0] = 1
            for project in projects:
                conn.execute("INSERT INTO user_project_assignments (user_id, project_id) VALUES (%s,%s)",
                             (user_id, f"PRJ-{project:03d}"))
    print("Postgres: seeded 20 engineers (average 12 projects); eng_zero has none", flush=True)


def create_collection(client, recreate):
    if client.collection_exists(COLLECTION):
        if not recreate:
            print("Qdrant collection exists; continuing upserts", flush=True)
            return
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(size=384, distance=models.Distance.COSINE),
            "colbert": models.VectorParams(
                size=128, distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM),
                hnsw_config=models.HnswConfigDiff(m=0),
            ),
        },
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field in ("project_id", "client_id", "confidentiality_level"):
        client.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD)
    print("Qdrant: collection and keyword indexes created", flush=True)


def seed_qdrant(recreate=False, batch_size=50, resume=False):
    if batch_size != 50:
        raise ValueError("Batch size is fixed at 50 for the 8 GiB demo instance")
    chunks = json.loads((DATA / "chunks.json").read_text())
    client = QdrantClient(url=settings().qdrant_url, api_key=settings().qdrant_api_key, timeout=120)
    create_collection(client, recreate)
    start_index = client.count(COLLECTION, exact=True).count if resume else 0
    if start_index % batch_size:
        raise ValueError("Cannot resume from an incomplete 50-point batch")
    print(f"Resuming at chunk {start_index}/{len(chunks)}", flush=True)
    dense = TextEmbedding(model_name=DENSE, cache_dir="/models/fastembed")
    sparse = SparseTextEmbedding(model_name=SPARSE, cache_dir="/models/fastembed")
    colbert = LateInteractionTextEmbedding(model_name=COLBERT, cache_dir="/models/fastembed", threads=2)
    for start in range(start_index, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [x["text"] for x in batch]
        dense_vectors = list(dense.embed(texts))
        sparse_vectors = list(sparse.embed(texts))
        colbert_vectors = list(colbert.embed(texts))
        points = []
        for row, dv, sv, cv in zip(batch, dense_vectors, sparse_vectors, colbert_vectors, strict=True):
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, row["chunk_id"])),
                vector={
                    "dense": dv.tolist(),
                    "bm25": models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist()),
                    "colbert": cv.tolist(),
                },
                payload=row,
            ))
        client.upsert(COLLECTION, points=points, wait=True)
        print(f"Qdrant: {min(start+batch_size,len(chunks))}/{len(chunks)} chunks", flush=True)
    print(f"Qdrant: complete; collection count {client.count(COLLECTION, exact=True).count}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-chunks", type=int, default=9000)
    p.add_argument("--num-projects", type=int, default=900)
    p.add_argument("--recreate", action="store_true")
    p.add_argument("--skip-dataset", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not args.skip_dataset or not (DATA / "chunks.json").exists():
        build(args.total_chunks, args.num_projects)
    seed_postgres()
    seed_qdrant(recreate=args.recreate, resume=args.resume)


if __name__ == "__main__":
    main()
