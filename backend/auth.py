import hmac

import jwt
import psycopg
from fastapi import HTTPException, Request
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    groq_api_key: str = ""
    postgres_dsn: str = "postgresql://aravalli:change-me@localhost:5432/aravalli"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    redis_url: str = "redis://localhost:6379/0"
    jwt_secret: str = ""
    admin_token: str = ""
    demo_password: str = ""
    auth_test_mode: bool = False


@lru_cache
def settings() -> Settings:
    return Settings()


def user_id_from_request(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        try:
            payload = jwt.decode(auth[7:], settings().jwt_secret, algorithms=["HS256"])
            user_id = payload["sub"]
            if not isinstance(user_id, str) or not user_id:
                raise ValueError("invalid subject")
            return user_id
        except (jwt.PyJWTError, KeyError, ValueError) as exc:
            raise HTTPException(401, "Invalid bearer token") from exc
    if settings().auth_test_mode:
        user_id = request.headers.get("X-User-Id", "")
        if user_id:
            return user_id
    raise HTTPException(401, "Authentication required")


def allowed_projects(user_id: str) -> list[str]:
    try:
        with psycopg.connect(settings().postgres_dsn, connect_timeout=3) as conn:
            rows = conn.execute(
                "SELECT project_id FROM user_project_assignments WHERE user_id=%s ORDER BY project_id",
                (user_id,),
            ).fetchall()
        return [row[0] for row in rows]
    except psycopg.Error:
        return []


def require_admin(request: Request):
    token = settings().admin_token
    supplied = request.headers.get("X-Admin-Token", "")
    if not token or not hmac.compare_digest(token, supplied):
        raise HTTPException(403, "Admin token required")
