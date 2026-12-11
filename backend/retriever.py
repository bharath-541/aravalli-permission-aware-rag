"""P1-P4 permission strategies composed with dense, hybrid and ColBERT retrieval."""
from functools import lru_cache

from fastembed import LateInteractionTextEmbedding, SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from backend.auth import settings

COLLECTION = "aravalli_chunks"


@lru_cache
def client():
    return QdrantClient(url=settings().qdrant_url, api_key=settings().qdrant_api_key, timeout=90)


@lru_cache
def dense_model():
    return TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", cache_dir="/models/fastembed")


@lru_cache
def sparse_model():
    return SparseTextEmbedding(model_name="Qdrant/bm25", cache_dir="/models/fastembed")


@lru_cache
def colbert_model():
    return LateInteractionTextEmbedding(model_name="colbert-ir/colbertv2.0", cache_dir="/models/fastembed")


def project_filter(projects):
    return models.Filter(must=[models.FieldCondition(
        key="project_id", match=models.MatchAny(any=list(projects)))])


def _vectors(query, technique):
    dense = next(iter(dense_model().query_embed(query))).tolist()
    if technique == "dense":
        return dense, None, None
    sparse = next(iter(sparse_model().query_embed(query)))
    sv = models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist())
    if technique == "hybrid":
        return dense, sv, None
    cv = next(iter(colbert_model().query_embed(query))).tolist()
    return dense, sv, cv


def _search(vectors, technique, limit, filt):
    dense, sparse, colbert = vectors
    common = {"collection_name": COLLECTION, "limit": limit, "with_payload": True}
    if technique == "dense":
        response = client().query_points(query=dense, using="dense", query_filter=filt, **common)
    else:
        first = [
            models.Prefetch(query=dense, using="dense", limit=max(20, limit), filter=filt),
            models.Prefetch(query=sparse, using="bm25", limit=max(20, limit), filter=filt),
        ]
        if technique == "hybrid":
            response = client().query_points(
                prefetch=first, query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=filt, **common)
        else:
            fused = models.Prefetch(
                prefetch=first, query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=max(20, limit), filter=filt)
            response = client().query_points(
                prefetch=fused, query=colbert, using="colbert", query_filter=filt, **common)
    return response.points


def retrieve(query, allowed_projects, strategy="P3", technique="hybrid_rerank", top_k=5):
    """Return only current permitted chunks; no database call for zero permissions."""
    if not allowed_projects:
        return []
    return retrieve_with_vectors(allowed_projects, strategy, technique,
                                 _vectors(query, technique), top_k)


def retrieve_with_vectors(allowed_projects, strategy, technique, vectors, top_k=5):
    """Reuse one query embedding across benchmark strategies."""
    if not allowed_projects:
        return []
    if strategy not in {"P1", "P2", "P3", "P4"}:
        raise ValueError("Unknown strategy")
    if technique not in {"dense", "hybrid", "hybrid_rerank"}:
        raise ValueError("Unknown technique")
    allowed = set(allowed_projects)
    if strategy == "P1":
        points = _search(vectors, technique, 20, None)
    elif strategy == "P2":
        points = _search(vectors, technique, 200, None)
    elif strategy == "P3":
        points = _search(vectors, technique, top_k, project_filter(allowed_projects))
    else:
        points = []
        for project in allowed_projects:
            points.extend(_search(vectors, technique, top_k, project_filter([project])))
        points.sort(key=lambda item: item.score, reverse=True)
    # A final authorization assertion protects against a bad Qdrant filter or payload.
    return [{**point.payload, "score": point.score} for point in points
            if point.payload and point.payload.get("project_id") in allowed][:top_k]
