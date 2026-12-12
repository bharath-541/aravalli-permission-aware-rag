"""Shared semantic-answer cache guarded by live project permissions."""
import hashlib
import json

import redis

from backend.auth import settings


def cache_key(query, strategy, technique, search_projects):
    normalized = " ".join(query.casefold().split())
    return "answer:" + hashlib.sha256(
        json.dumps([normalized, strategy, technique, sorted(set(search_projects))],
                   separators=(",", ":")).encode()).hexdigest()


def get_answer(query, strategy, technique, search_projects):
    try:
        raw = redis.from_url(settings().redis_url, socket_timeout=2).get(
            cache_key(query, strategy, technique, search_projects))
        if not raw:
            return None
        value = json.loads(raw)
        projects = set(value.get("cited_project_ids", []))
        chunk_projects = {x.get("project_id") for x in value.get("chunks", [])}
        if projects.issubset(set(search_projects)) and chunk_projects.issubset(set(search_projects)):
            return value
    except (redis.RedisError, ValueError, TypeError):
        pass
    return None


def put_answer(query, strategy, technique, search_projects, answer, chunks):
    value = {
        "answer": answer,
        "cited_project_ids": sorted({c["project_id"] for c in chunks}),
        "cited_chunk_ids": [c["chunk_id"] for c in chunks],
        "chunks": chunks,
    }
    try:
        redis.from_url(settings().redis_url, socket_timeout=2).setex(
            cache_key(query, strategy, technique, search_projects), 3600, json.dumps(value))
    except redis.RedisError:
        pass
