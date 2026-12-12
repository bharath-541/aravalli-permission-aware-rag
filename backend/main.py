"""Zero-trust, permission-aware RAG HTTP API."""
import logging
import re
import time
from typing import Literal

import psycopg
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from backend.auth import allowed_projects, require_admin, settings, user_id_from_request
from backend.cache import get_answer, put_answer
from backend.llm import NO_INFO, audit, synthesize
from backend.retriever import retrieve

logging.basicConfig(level=logging.INFO, format="%(message)s")
app = FastAPI(title="Aravalli Permission-Aware RAG", version="1.0.0")
Strategy = Literal["P1", "P2", "P3", "P4"]
Technique = Literal["dense", "hybrid", "hybrid_rerank"]


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    strategy: Strategy = "P3"
    technique: Technique = "hybrid_rerank"


class Compare(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    left_strategy: Strategy = "P1"
    left_technique: Technique = "dense"
    right_strategy: Strategy = "P3"
    right_technique: Technique = "hybrid_rerank"


class Assignment(BaseModel):
    user_id: str = Field(pattern=r"^eng_(?:0[1-9]|1[0-9]|20|zero)$")
    project_id: str = Field(pattern=r"^PRJ-\d{3}$")


def _query(query, strategy, technique, user_id, projects):
    start = time.perf_counter()
    explicit_projects = set(re.findall(r"\bPRJ-\d{3}\b", query.upper()))
    if not projects or not explicit_projects.issubset(set(projects)):
        chunks, answer, cache_hit = [], NO_INFO, False
    else:
        # A named project narrows both retrieval and the cache scope. Engineers
        # sharing that project then see the same authorized context and cache entry.
        search_projects = sorted(explicit_projects) if explicit_projects else projects
        cached = get_answer(query, strategy, technique, search_projects)
        if cached is not None:
            chunks, answer, cache_hit = cached["chunks"], cached["answer"], True
        else:
            try:
                chunks = retrieve(query, search_projects, strategy, technique)
                answer = synthesize(query, chunks)
            except Exception as exc:
                logging.exception("RAG query failed")
                raise HTTPException(503, "Retrieval or synthesis unavailable") from exc
            # Do not release an LLM answer with invented or missing source citations.
            valid_citations = {(c["project_id"], c["chunk_id"]) for c in chunks}
            cited = set(re.findall(r"\[([^\[\]|]+)\s*\|\s*([^\[\]|]+)\]", answer))
            cited = {(p.strip(), c.strip()) for p, c in cited}
            if answer != NO_INFO and (not cited or not cited.issubset(valid_citations)):
                answer = NO_INFO
            cache_hit = False
            put_answer(query, strategy, technique, search_projects, answer, chunks)
    latency = (time.perf_counter() - start) * 1000
    audit(user_id, strategy, technique, projects, chunks, cache_hit, latency)
    return {"answer": answer, "chunks": chunks, "cache_hit": cache_hit,
            "latency_ms": round(latency, 2), "strategy": strategy, "technique": technique,
            "allowed_project_count": len(projects)}


@app.get("/health")
def health():
    status = {"api": "ok", "postgres": "down", "qdrant": "down"}
    try:
        with psycopg.connect(settings().postgres_dsn, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        status["postgres"] = "ok"
    except psycopg.Error:
        pass
    try:
        QdrantClient(url=settings().qdrant_url, api_key=settings().qdrant_api_key, timeout=2).get_collections()
        status["qdrant"] = "ok"
    except Exception:
        pass
    if status["postgres"] != "ok" or status["qdrant"] != "ok":
        raise HTTPException(503, status)
    return status


@app.get("/projects")
def projects(request: Request):
    user_id = user_id_from_request(request)
    return {"user_id": user_id, "project_ids": allowed_projects(user_id)}


@app.post("/query")
def query(body: Query, request: Request):
    user_id = user_id_from_request(request)
    projects = allowed_projects(user_id)
    return _query(body.query, body.strategy, body.technique, user_id, projects)


@app.post("/compare")
def compare(body: Compare, request: Request):
    user_id = user_id_from_request(request)
    projects = allowed_projects(user_id)
    return {
        "left": _query(body.query, body.left_strategy, body.left_technique, user_id, projects),
        "right": _query(body.query, body.right_strategy, body.right_technique, user_id, projects),
    }


@app.post("/admin/grant")
def grant(body: Assignment, request: Request):
    require_admin(request)
    with psycopg.connect(settings().postgres_dsn) as conn:
        conn.execute("INSERT INTO user_project_assignments (user_id,project_id) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                     (body.user_id, body.project_id))
    return {"user_id": body.user_id, "project_ids": allowed_projects(body.user_id)}


@app.post("/admin/revoke")
def revoke(body: Assignment, request: Request):
    require_admin(request)
    with psycopg.connect(settings().postgres_dsn) as conn:
        conn.execute("DELETE FROM user_project_assignments WHERE user_id=%s AND project_id=%s",
                     (body.user_id, body.project_id))
    return {"user_id": body.user_id, "project_ids": allowed_projects(body.user_id)}
