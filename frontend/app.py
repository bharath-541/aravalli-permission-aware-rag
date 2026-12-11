"""Password-gated Streamlit lab for tomorrow's live demo."""
import hmac
import json
import os
from pathlib import Path

import httpx
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Aravalli RAG Lab", page_icon="🏗️", layout="wide")
API = os.getenv("API_URL", "http://api:8000")
ADMIN = os.getenv("ADMIN_TOKEN", "")
PASSWORD = os.getenv("DEMO_PASSWORD", "")
DATA = Path(__file__).resolve().parents[1] / "data"
QUESTIONS = DATA / "eval_questions.json"
DEFAULT_QUESTION = (json.loads(QUESTIONS.read_text())[0]["question"] if QUESTIONS.exists()
                    else "What is the approved concrete grade for PRJ-001?")


def call(method, path, user_id=None, payload=None, admin=False):
    headers = {"X-User-Id": user_id or "eng_01"}
    if admin:
        headers["X-Admin-Token"] = ADMIN
    response = httpx.request(method, API + path, json=payload, headers=headers, timeout=120)
    response.raise_for_status()
    return response.json()


def show_result(result):
    st.markdown(result["answer"])
    a, b, c = st.columns(3)
    a.metric("Authorized chunks", len(result["chunks"]))
    b.metric("Latency", f"{result['latency_ms']:.0f} ms")
    c.metric("Cache", "hit" if result["cache_hit"] else "miss")
    for chunk in result["chunks"]:
        with st.expander(f"{chunk['project_id']}  |  {chunk['chunk_id']}  |  score {chunk['score']:.3f}"):
            st.write(chunk["text"])


st.title("Aravalli Permission-Aware RAG Lab")
st.caption("900 client projects · live Postgres RBAC · Qdrant prefiltering · grounded Groq answers")
if not PASSWORD:
    st.error("Demo password is not configured.")
    st.stop()
if not st.session_state.get("authenticated"):
    candidate = st.text_input("Demo password", type="password")
    if st.button("Enter lab"):
        if hmac.compare_digest(candidate, PASSWORD):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password")
    st.stop()

with st.sidebar:
    st.header("Engineer and permissions")
    user = st.selectbox("Engineer", [f"eng_{i:02d}" for i in range(1, 21)] + ["eng_zero"])
    try:
        active = call("GET", "/projects", user)["project_ids"]
    except Exception as exc:
        st.error(f"API unavailable: {exc}")
        st.stop()
    st.caption(f"{len(active)} live project assignments")
    st.write(" · ".join(f"`{p}`" for p in active) if active else "No project access")
    strategy = st.selectbox("Permission strategy", ["P3", "P1", "P2", "P4"])
    technique = st.selectbox("RAG technique", ["hybrid_rerank", "dense", "hybrid"])
    if active:
        to_revoke = st.selectbox("Revoke project access", active)
        if st.button("Revoke selected project"):
            try:
                call("POST", "/admin/revoke", user,
                     {"user_id": user, "project_id": to_revoke}, admin=True)
                st.success(f"Revoked {to_revoke} immediately")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    with st.expander("Restore a project for demo"):
        to_grant = st.text_input("Project ID", value="PRJ-001")
        if st.button("Grant project"):
            try:
                call("POST", "/admin/grant", user,
                     {"user_id": user, "project_id": to_grant}, admin=True)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

chat, compare, benchmark = st.tabs(["Chat & Citations", "Side-by-Side Compare", "Benchmark Results"])
with chat:
    st.subheader("Ask within current permissions")
    question = st.text_input("Question", value=DEFAULT_QUESTION)
    if st.button("Ask", key="ask"):
        try:
            show_result(call("POST", "/query", user,
                             {"query": question, "strategy": strategy, "technique": technique}))
        except Exception as exc:
            st.error(str(exc))
with compare:
    st.subheader("One question, two retrieval configurations")
    cq = st.text_input("Comparison question", value=DEFAULT_QUESTION)
    left, right = st.columns(2)
    with left:
        ls = st.selectbox("Left strategy", ["P1", "P2", "P3", "P4"])
        lt = st.selectbox("Left technique", ["dense", "hybrid", "hybrid_rerank"])
    with right:
        rs = st.selectbox("Right strategy", ["P3", "P1", "P2", "P4"])
        rt = st.selectbox("Right technique", ["hybrid_rerank", "dense", "hybrid"])
    if st.button("Compare"):
        try:
            result = call("POST", "/compare", user, {
                "query": cq, "left_strategy": ls, "left_technique": lt,
                "right_strategy": rs, "right_technique": rt})
            with left:
                st.markdown(f"### {ls} + {lt}")
                show_result(result["left"])
            with right:
                st.markdown(f"### {rs} + {rt}")
                show_result(result["right"])
        except Exception as exc:
            st.error(str(exc))
with benchmark:
    st.subheader("Measured retrieval results on 300 deterministic questions")
    path = DATA / "benchmark_results.json"
    if path.exists():
        rows = json.loads(path.read_text())["results"]
        st.dataframe(rows, use_container_width=True)
        st.plotly_chart(px.bar(rows, x="strategy", y="recall_at_5", color="technique",
                               barmode="group", title="Recall@5 by permission strategy"),
                        use_container_width=True)
        st.plotly_chart(px.bar(rows, x="strategy", y="p95_latency_ms", color="technique",
                               barmode="group", title="p95 retrieval latency"),
                        use_container_width=True)
    else:
        st.info("The 300-question benchmark has not completed yet.")
