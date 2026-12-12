# Aravalli Permission-Aware RAG

A zero-trust RAG lab for the Aravalli Engineering Consultants case study. The four folders follow the presentation order:

1. **`pipeline/` — Data:** Build 9,000 civil-engineering chunks across 900 projects, 300 distinct design needles and 300 questions; seed Postgres and Qdrant in one command.
2. **`backend/` — Core engine:** FastAPI checks live Postgres permissions on every request, queries Qdrant through P1–P4 and three retrieval techniques, guards Redis answer-cache hits, and synthesizes cited answers with Groq.
3. **`frontend/` — Demo UI:** Password-gated Streamlit lab for chat, side-by-side comparisons, live revocation and benchmark charts.
4. **`evaluation/` — Proof:** Four integration security tests and a retrieval-only 300-question benchmark.

```mermaid
flowchart LR
  U[Streamlit Lab] --> A[FastAPI]
  A --> P[(Postgres live RBAC)]
  A --> C[(Redis guarded cache)]
  A --> Q[(Qdrant dense + BM25 + ColBERT)]
  A --> G[Groq cited synthesis]
  D[Hugging Face civil engineering data] --> S[Dataset + needles]
  S --> Q
  S --> B[300-question benchmark]
  B --> Q
```

## Run with Docker Compose

Copy `.env.example` to `.env` and set `GROQ_API_KEY`, `POSTGRES_PASSWORD`, `QDRANT_API_KEY`, `JWT_SECRET`, `ADMIN_TOKEN`, and `DEMO_PASSWORD`. Never commit `.env`. The UI is password protected; port 8000 is private to the Compose network. Keep `AUTH_TEST_MODE=true` only for this isolated presentation lab; production callers should use signed JWTs.

```bash
docker compose up -d --build
docker compose run --rm api python -m pipeline.seed_all --total-chunks 9000 --num-projects 900 --recreate
docker compose run --rm api python -m pytest -q evaluation/test_security.py
docker compose run --rm api python -m evaluation.benchmark
docker compose ps
```

Open `http://<EC2-public-IP>:8501` and enter `DEMO_PASSWORD`. First model download and embedding can take substantially longer than subsequent runs. `seed_all.py` fixes Qdrant upserts at **50 points** to keep memory steady on the 8 GiB demo server. The EC2 host has a **2 GiB swapfile** for transient model-loading peaks. Check seeding progress with `docker compose logs -f api` when run as a long-lived container, or the command output when using `docker compose run`.

If an ingestion run is interrupted after complete 50-point batches, resume without recreating the collection or rebuilding the dataset:

```bash
docker compose run --rm api python -m pipeline.seed_all --skip-dataset --resume
```

### EC2 setup

Use Ubuntu 24.04, Docker Engine and Compose plugin, an encrypted 50 GiB gp3 root disk, an SSM instance profile, and a security group allowing only TCP 8501 for the password-gated lab. The stack's Qdrant, Postgres, Redis, and API have no public ports. The account's Free Plan rejected `t3.xlarge`; the live demo uses `m7i-flex.large` (2 vCPU, 8 GiB). The original `t3.xlarge` target requires an eligible paid plan. Stop or terminate the demo instance after the presentation to avoid exhausting credits.

## API contract

| Endpoint | Input | Result |
|---|---|---|
| `GET /health` | none | Dependency health or HTTP 503 |
| `GET /projects` | JWT or test `X-User-Id` | Current project IDs from Postgres |
| `POST /query` | `query`, `strategy` P1–P4, `technique` | Grounded answer, chunks, cache status, latency |
| `POST /compare` | One question plus left/right strategy and technique | Side-by-side results with one live permission lookup |
| `POST /admin/grant`, `/admin/revoke` | `user_id`, `project_id`, `X-Admin-Token` | Updated live assignments |

`P3 + hybrid_rerank` is the default. `P1` searches the global top 20 then filters; `P2` searches the global top 200 then filters; `P3` filters inside Qdrant; `P4` makes a filtered search per assigned project and merges scores. `dense` uses MiniLM cosine; `hybrid` fuses dense and BM25 via RRF; `hybrid_rerank` applies ColBERT MaxSim to the fused candidates. All embedding runs locally on CPU. The API checks returned payload project IDs again before exposing them.

## Why prefiltering matters

With 12 assigned projects of 900, random global results would contain `12/900 = 1.33%` permitted chunks. A global top 20 would average **0.27** permitted chunks; top 200 would average **2.67**. The reference case measures better P1/P2 results because engineers often mention their own projects. Post-filtering still starves the LLM of context on generic questions.

| Strategy | Reference recall | Permitted / 5 | Reference p95 | 900-project operations | Staff reassignment |
|---|---:|---:|---:|---|---|
| P1 global 20, post-filter | 61% | 2.1 | 140 ms | One index, weak recall | Live RBAC changes apply immediately |
| P2 global 200, post-filter | 83% | 4.6 | 310 ms | One index, more work/query | Live RBAC changes apply immediately |
| P3 filtered Qdrant search | 92% | 5.0 | 180 ms | One index, project payload index | Live RBAC changes apply immediately |
| P4 per-project search | 93% | 5.0 | 420 ms | Per-project query/index overhead | Reassignment changes fan-out |

The table above reports the **case study's supplied results**. `evaluation/benchmark.py` measures this implementation's synthetic 9,000-chunk dataset and writes its separate results to `data/benchmark_results.json`. It runs retrieval only and makes zero Groq calls. Its permission sets include each question's target project plus 11 deterministic other projects, so each expected needle is authorized. It reports Recall@5, permitted chunks out of five, and p50/p95 latencies for all 12 combinations. The two datasets and hardware are different, so matching the case study percentages is not expected.

## Secondary leakage controls

- **Shared answer cache:** The key includes the normalized question, retrieval configuration, and effective search projects. A question naming `PRJ-001` searches only that authorized project, so two engineers assigned to it can reuse the same answer. A hit is served only when every cached cited project and returned chunk project is within the current search scope. Generic questions use the engineer's full live project set as their cache scope.
- **Conversation memory:** No cross-request memory is persisted; the LLM receives only the current authorized chunks.
- **Generated summaries and citation titles:** No separate unfiltered summary index exists; each citation uses validated `project_id` and `chunk_id` from returned authorized payloads.
- **Application-only filtering:** P3/P4 place `project_id IN allowed_projects` inside Qdrant. All strategies run a final project assertion before returning chunks.
- **Prompt injection and stale permissions:** Retrieved text is treated as data, citations are validated against actual chunks, permissions are fetched on every request, and zero permissions bypass Qdrant entirely.

Security tests cover cross-project queries, immediate revocation, zero-access fail-closed behavior and shared-cache isolation. The test suite replaces the LLM response with deterministic cited text so it verifies authorization without consuming Groq calls.

## Capacity Planning & Scaling

| Tier | Data | Suggested deployment | Notes |
|---|---:|---|---|
| Presentation | 9,000 chunks / 900 projects | `m7i-flex.large`, 8 GiB + 2 GiB swap | 50-point upserts; verify live security and one-query comparisons |
| Final benchmark | 50,000 chunks / 900 projects | At least 4 vCPU / 16 GiB, sized after profiling | Run `pipeline.seed_all --total-chunks 50000 --recreate`; monitor disk and model RAM |
| Case scale | 1.2 million chunks / 900 projects | Separate Qdrant cluster and application workers | Shard by tenant/project where useful, quantize vectors, use SSD storage, model memory budgets, and load-test filtered HNSW and ColBERT candidate stages |

The 1.2M tier is a capacity plan, not a claim that this single-host demo has been tested at that scale. ColBERT multivectors substantially increase storage; monitor collection size before increasing the dataset. For sustained service, disable demo header auth, place the UI behind HTTPS, rotate demo credentials, restrict ingress and use a managed secret store.
