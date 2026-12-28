# Cloud Deployment Guide — Diagnostic Odyssey

This guide describes how to deploy the production stack cleanly using free/low-cost managed services without bundling large datasets or ML training dependencies.

## Target Architecture

```text
User Browser
    │
    ▼
Static Frontend (Vercel / Cloudflare Pages / Netlify)
    │  window.API_BASE_URL = "https://your-api.onrender.com"
    │  X-API-Key (optional, sessionStorage)
    ▼
FastAPI API Container (Render / Railway / Fly.io)
    ├── Redis (Upstash / Managed Redis) ── Cache (TTL+LRU) + Distributed Rate Limiting
    ├── Neo4j AuraDB (Bolt+S URI)       ── Clinical Knowledge Graph (2.64M+ MIMIC-IV nodes)
    ├── Groq Cloud API                  ── LLM Inference (SSE streaming + retry/backoff)
    └── NCBI PubMed E-Utilities         ── Live literature retrieval (10s timeout)
```

## 1. Environment Variables (API Service)

| Variable | Required | Example / Default | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | Yes | `gsk_...` | Groq LLM authentication |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Active Groq model ID |
| `NEO4J_URI` | Yes | `neo4j+s://<id>.databases.neo4j.io` | Neo4j AuraDB or self-hosted URI |
| `NEO4J_USER` | Yes | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | Yes | `...` | Neo4j password |
| `ENTREZ_EMAIL` | Recommended | `team@yourdomain.com` | Required by NCBI Entrez policy |
| `ENTREZ_API_KEY` | Recommended | `...` | Raises PubMed limit from 3 to 10 req/s |
| `REDIS_URL` | Recommended | `rediss://...` | Enables shared cache & multi-replica rate limiting |
| `ALLOWED_ORIGINS` | Yes | `https://your-app.vercel.app` | Strict CORS allowlist (never `*` in prod) |
| `API_AUTH_KEY` | Recommended | `<32+ random bytes>` | Enables constant-time `X-API-Key` auth on LLM routes |
| `RATE_LIMIT_REQUESTS` | No | `20` | Max inference calls per IP per window |
| `RATE_LIMIT_WINDOW_SECONDS` | No | `60` | Sliding window duration in seconds |
| `MAX_PATIENT_TEXT_CHARS` | No | `20000` | Input payload guard (returns HTTP `413` above limit) |

## 2. Backend Deployment (Render / Railway / Fly.io)

1. Point the platform at the root [`Dockerfile`](Dockerfile) (it already uses the lean `backend/requirements-api.txt`, non-root user, pre-downloaded NLTK data, and `/health` check).
2. Set all required environment variables from the table above.
3. Configure the platform health check path to **`/health`**.
4. Point Prometheus / Grafana (or uptime alerts) at **`/metrics`**.

## 3. Frontend Deployment (Vercel / Cloudflare Pages)

1. Deploy only the `frontend/` directory as a static site.
2. Inject your deployed API URL before the main script runs (or update the fallback in `frontend/index.html`):
   ```html
   <script>window.API_BASE_URL = "https://your-api.onrender.com";</script>
   ```
3. Add that exact frontend origin to the API's `ALLOWED_ORIGINS`.

## 4. Optional Neo4j Hybrid Search Indexes

Your live API automatically checks for the `medical_entity_name_ft` fulltext index and falls back safely if absent. To enable fast fuzzy matching on `MedicalEntity.name`:

```bash
python backend/setup_neo4j_indexes.py
```

To also build the 384-d cosine vector index over existing `MedicalEntity.embedding` vectors (run during off-peak hours; monitor with `SHOW INDEXES;`):

```bash
python backend/setup_neo4j_indexes.py --with-vector
```

## 5. Production Hardening Checklist

- [ ] `API_AUTH_KEY` set to a strong random secret (for public demos, swap to JWT/OAuth2 + user accounts).
- [ ] `ALLOWED_ORIGINS` restricted strictly to your deployed frontend domain (no `null` or `localhost`).
- [ ] `REDIS_URL` configured so cache hits and sliding-window rate limits are shared across API replicas.
- [ ] HTTPS enforced on both frontend and API (reverse proxy passes `X-Forwarded-For` for accurate per-IP limiting).
- [ ] `.env` never committed (only `.env.example`).
- [ ] De-identified clinical notes only unless HIPAA/IRB-compliant hosting and BAAs are in place.
