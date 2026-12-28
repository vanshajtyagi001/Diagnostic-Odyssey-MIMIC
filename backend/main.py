import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

from Bio import Entrez
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError
from neo4j import GraphDatabase
import nltk
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from pydantic import BaseModel
import textstat

try:
    from cache import HybridTTLCache
    from security import SlidingWindowRateLimiter, get_client_ip, verify_api_key
except ImportError:
    from backend.cache import HybridTTLCache
    from backend.security import SlidingWindowRateLimiter, get_client_ip, verify_api_key

load_dotenv()


# --- 1. STRUCTURED JSON LOGGING ---
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields") and isinstance(record.extra_fields, dict):
            payload.update(record.extra_fields)
        return json.dumps(payload, default=str)


def setup_logger() -> logging.Logger:
    log = logging.getLogger("diagnostic_odyssey")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        log.addHandler(handler)
    log.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    log.propagate = False
    return log


logger = setup_logger()


# --- 2. CONFIGURATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_TIMEOUT_SECONDS = float(os.environ.get("GROQ_TIMEOUT_SECONDS", "60.0"))
GROQ_MAX_RETRIES = int(os.environ.get("GROQ_MAX_RETRIES", "3"))

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD")

Entrez.email = os.environ.get("ENTREZ_EMAIL", "your-email@example.com")
Entrez.api_key = os.environ.get("ENTREZ_API_KEY")
PUBMED_TIMEOUT_SECONDS = float(os.environ.get("PUBMED_TIMEOUT_SECONDS", "10.0"))

NEO4J_CACHE_TTL_SECONDS = int(os.environ.get("NEO4J_CACHE_TTL_SECONDS", "3600"))
PUBMED_CACHE_TTL_SECONDS = int(os.environ.get("PUBMED_CACHE_TTL_SECONDS", "86400"))

API_AUTH_KEY = os.environ.get("API_AUTH_KEY", "")
RATE_LIMIT_REQUESTS = int(os.environ.get("RATE_LIMIT_REQUESTS", "20"))
RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", "60"))
MAX_PATIENT_TEXT_CHARS = int(os.environ.get("MAX_PATIENT_TEXT_CHARS", "20000"))
FULLTEXT_INDEX_NAME = "medical_entity_name_ft"

_default_origins = "http://127.0.0.1:5500,http://localhost:5500,null"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

# --- 3. SETUP CLIENTS, CACHE, RATE LIMITER & METRICS ---
groq_client = Groq(api_key=GROQ_API_KEY, timeout=GROQ_TIMEOUT_SECONDS)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
cache = HybridTTLCache(max_size=int(os.environ.get("CACHE_MAX_SIZE", "512")))
rate_limiter = SlidingWindowRateLimiter(
    max_requests=RATE_LIMIT_REQUESTS,
    window_seconds=RATE_LIMIT_WINDOW_SECONDS,
    redis_client=getattr(cache, "_redis_client", None),
)
_metrics_lock = threading.Lock()
_metrics_state: Dict[str, Any] = {
    "requests_total": 0,
    "analyze_total": 0,
    "stream_total": 0,
    "chat_total": 0,
    "errors_total": 0,
    "last_total_latency_ms": 0.0,
    "last_ttft_ms": 0.0,
}
_fulltext_available: Optional[bool] = None


def _inc_metric(key: str, value: float = 1) -> None:
    with _metrics_lock:
        _metrics_state[key] += value


def _set_metric(key: str, value: float) -> None:
    with _metrics_lock:
        _metrics_state[key] = value


# --- 4. RESILIENT HELPER FUNCTIONS ---
def call_groq_with_retry(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_retries: int = GROQ_MAX_RETRIES,
) -> str:
    """Calls Groq chat completions with explicit timeout and exponential backoff."""
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = groq_client.chat.completions.create(
                messages=messages,
                model=GROQ_MODEL,
                temperature=temperature,
            )
            return response.choices[0].message.content or ""
        except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
            last_error = exc
        except APIStatusError as exc:
            if exc.status_code not in (429, 500, 502, 503, 504):
                raise
            last_error = exc

        if attempt < max_retries:
            wait_s = min(1.5 * (2 ** attempt), 12.0)
            logger.warning(
                "Groq request failed; retrying.",
                extra={"extra_fields": {"attempt": attempt + 1, "wait_s": wait_s, "error": str(last_error)}},
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Groq request failed after {max_retries + 1} attempts: {last_error}")


def stream_groq_with_retry(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_retries: int = GROQ_MAX_RETRIES,
) -> Iterator[str]:
    """Yields token deltas from Groq streaming chat completions with retry on transient errors."""
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        emitted_any = False
        try:
            stream = groq_client.chat.completions.create(
                messages=messages,
                model=GROQ_MODEL,
                temperature=temperature,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    emitted_any = True
                    yield delta
            return
        except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
            last_error = exc
        except APIStatusError as exc:
            if exc.status_code not in (429, 500, 502, 503, 504):
                raise
            last_error = exc

        if emitted_any or attempt >= max_retries:
            break
        wait_s = min(1.5 * (2 ** attempt), 12.0)
        logger.warning(
            "Groq stream failed before first token; retrying.",
            extra={"extra_fields": {"attempt": attempt + 1, "wait_s": wait_s, "error": str(last_error)}},
        )
        time.sleep(wait_s)

    raise RuntimeError(f"Groq stream failed: {last_error}")


def _build_report_prompt(total_context: str) -> str:
    return f"""Act as an Expert Clinical AI. Analyze this patient's data comprehensively. 
        
        OUTPUT FORMAT (You MUST use STRICT Markdown EXACTLY as shown below):
        
        ### 1. Patient Summary
        [Write a detailed summary here on this new line]

        ### 2. Key Symptoms & Problems
        * [Symptom 1]
        * [Symptom 2]

        ### 3. Potential Diagnosis
        [Write the detailed diagnosis reasoning here on this new line]

        ### 4. Treatment & Recommendations
        * [Treatment step 1]
        * [Treatment step 2]

        ### 5. Relevance of Past Hospital History
        [Write the relevance here on this new line]

        ### 6. Global Literature & References
        * [PMID-XXXXX](https://pubmed.ncbi.nlm.nih.gov/XXXXX/) - [Brief description]
        
        Context provided:
        {total_context}"""


def _format_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


def save_to_neo4j(text: str, disease: str) -> None:
    """Persists a newly analyzed note as a background task so API latency stays low."""
    query = """
    MERGE (e:MedicalEntity {name: toLower($disease)})
    CREATE (p:Patient {id: $p_id})
    CREATE (n:ClinicalNote {id: $n_id, description: $text, type: "Uploaded/Typed File"})
    MERGE (p)-[:HAS_NOTE]->(n)
    MERGE (n)-[:MENTIONS]->(e)
    """
    try:
        with driver.session() as session:
            session.run(
                query,
                disease=disease,
                p_id=str(uuid.uuid4())[:8],
                n_id=f"upload-{uuid.uuid4().hex[:12]}",
                text=text[:500],
            )
        logger.info(
            "Saved new patient note to Neo4j.",
            extra={"extra_fields": {"disease": disease}},
        )
    except Exception as exc:
        logger.warning(
            "Neo4j background save failed.",
            extra={"extra_fields": {"disease": disease, "error": str(exc)}},
        )


def _format_neo4j_record(record: Any) -> str:
    patient_id = record["PatientID"]
    description = record["Description"]
    if description:
        return f"Past Patient {patient_id}: {description}"
    note_type = record["NoteType"] or "ClinicalNote"
    matched_entity = record["MatchedEntity"] or "Unknown Entity"
    category = record["Category"] or "MedicalEntity"
    return f"Past Patient {patient_id} [{note_type}]: Mentioned '{matched_entity}' ({category})"


def _has_fulltext_index(session: Any) -> bool:
    global _fulltext_available
    if _fulltext_available is not None:
        return _fulltext_available
    try:
        rec = session.run(
            "SHOW INDEXES YIELD name, type WHERE name = $name AND type = 'FULLTEXT' RETURN count(*) AS c",
            name=FULLTEXT_INDEX_NAME,
        ).single()
        _fulltext_available = bool(rec and rec["c"] > 0)
    except Exception:
        _fulltext_available = False
    return _fulltext_available


def fetch_neo4j_context(disease_name: str) -> Tuple[str, bool, List[str]]:
    """Fetches similar past patient records using exact index -> optional FULLTEXT -> CONTAINS fallback."""
    cached = cache.get("neo4j", disease_name)
    if cached is not None:
        return str(cached), True, []

    exact_query = """
    MATCH (p:Patient)-[:HAS_NOTE]->(n:ClinicalNote)-[:MENTIONS]->(e:MedicalEntity)
    WHERE e.name IN [toUpper($disease_name), toLower($disease_name), $disease_name]
    RETURN p.id AS PatientID, n.description AS Description, n.type AS NoteType,
           e.name AS MatchedEntity, e.category AS Category
    LIMIT 3
    """
    fulltext_query = """
    CALL db.index.fulltext.queryNodes($index_name, $disease_name) YIELD node AS e, score
    MATCH (p:Patient)-[:HAS_NOTE]->(n:ClinicalNote)-[:MENTIONS]->(e)
    RETURN p.id AS PatientID, n.description AS Description, n.type AS NoteType,
           e.name AS MatchedEntity, e.category AS Category
    ORDER BY score DESC
    LIMIT 3
    """
    fallback_query = """
    MATCH (p:Patient)-[:HAS_NOTE]->(n:ClinicalNote)-[:MENTIONS]->(e:MedicalEntity)
    WHERE toLower(e.name) CONTAINS toLower($disease_name)
    RETURN p.id AS PatientID, n.description AS Description, n.type AS NoteType,
           e.name AS MatchedEntity, e.category AS Category
    LIMIT 3
    """
    try:
        with driver.session() as session:
            rows = list(session.run(exact_query, disease_name=disease_name))
            if not rows and _has_fulltext_index(session):
                rows = list(session.run(fulltext_query, index_name=FULLTEXT_INDEX_NAME, disease_name=disease_name))
            if not rows:
                rows = list(session.run(fallback_query, disease_name=disease_name))
        if rows:
            text = "\n".join(_format_neo4j_record(r) for r in rows)
        else:
            text = f"No past local patients found for {disease_name} in Graph."
        cache.set("neo4j", disease_name, text, ttl_seconds=NEO4J_CACHE_TTL_SECONDS)
        return text, False, []
    except Exception as exc:
        warning = f"Neo4j retrieval degraded: {exc}"
        logger.warning(warning, extra={"extra_fields": {"disease": disease_name}})
        return f"Neo4j Fetch Error: {exc}", False, [warning]


def fetch_pubmed_context(disease_name: str) -> Tuple[str, bool, List[str]]:
    """Fetches up to 3 recent PubMed titles with TTL caching and graceful error reporting."""
    cached = cache.get("pubmed", disease_name)
    if cached is not None:
        return str(cached), True, []

    try:
        handle = Entrez.esearch(
            db="pubmed",
            term=f"{disease_name}[Title/Abstract]",
            retmax=3,
            sort="pub date",
        )
        record = Entrez.read(handle)
        handle.close()
        id_list = record.get("IdList", [])
        if not id_list:
            return "", False, []

        handle = Entrez.efetch(db="pubmed", id=id_list, retmode="xml")
        papers = Entrez.read(handle)
        handle.close()
        text = "\n".join(
            f"PMID-{p['MedlineCitation']['PMID']}: {p['MedlineCitation']['Article']['ArticleTitle']}"
            for p in papers.get("PubmedArticle", [])
        )
        if text:
            cache.set("pubmed", disease_name, text, ttl_seconds=PUBMED_CACHE_TTL_SECONDS)
        return text, False, []
    except Exception as exc:
        warning = f"PubMed retrieval degraded: {exc}"
        logger.warning(warning, extra={"extra_fields": {"disease": disease_name}})
        return "", False, [warning]


def calculate_metrics(ai_ans: str, context: str, query: str) -> Dict[str, Any]:
    ans_w = set(nltk.word_tokenize(ai_ans.lower())) if ai_ans else set()
    ctx_w = set(nltk.word_tokenize(context.lower())) if context else set()
    q_w = set(nltk.word_tokenize(query.lower())) if query else set()
    consistency = len(ans_w & ctx_w) / len(ans_w) if ans_w else 0
    relevancy = min(len(ans_w & q_w) / len(q_w), 1.0) if q_w else 0
    ctx_rel = min(len(ctx_w & q_w) / len(q_w), 1.0) if q_w else 0
    tokens = nltk.word_tokenize(ai_ans) if ai_ans else []
    diversity = len(set(tokens)) / len(tokens) if tokens else 0
    smoothie = SmoothingFunction().method1
    bleu = sentence_bleu([list(ctx_w)], list(ans_w), smoothing_function=smoothie) if ctx_w and ans_w else 0
    try:
        readability = textstat.flesch_reading_ease(ai_ans)
    except Exception:
        readability = 0
    return {
        "factual_consistency": round(consistency, 2),
        "relevancy": round(relevancy, 2),
        "context_relevance": round(ctx_rel, 2),
        "lexical_diversity": round(diversity, 2),
        "bleu_score": round(bleu, 4),
        "flesch_reading_ease": round(readability, 1),
    }


def _check_neo4j_health() -> Tuple[bool, Optional[str]]:
    try:
        with driver.session() as session:
            result = session.run("RETURN 1 AS ok").single()
            if result and result["ok"] == 1:
                return True, None
        return False, "Unexpected Neo4j health query result"
    except Exception as exc:
        return False, str(exc)


def _fetch_graph_data_sync() -> Dict[str, Any]:
    query = """
    MATCH (p:Patient)-[:HAS_NOTE]->(:ClinicalNote)-[:MENTIONS]->(e:MedicalEntity)

    WITH p, e ORDER BY elementId(p) DESC LIMIT 25

    RETURN DISTINCT elementId(p) AS source_id, labels(p)[0] AS source_label, properties(p) AS source_props,
           "DIAGNOSED_WITH" AS rel_type,
           elementId(e) AS target_id, labels(e)[0] AS target_label, properties(e) AS target_props
    """
    nodes_dict: Dict[Any, Dict[str, Any]] = {}
    edges: List[Dict[str, Any]] = []

    def get_label(lbl: str, props: Dict[str, Any]) -> str:
        if lbl == "MedicalEntity":
            return str(props.get("name", "Disease")).capitalize()
        if lbl == "Patient":
            return f"Patient {props.get('id', '')}"
        if lbl == "ClinicalNote":
            return "Clinical Note"
        return lbl

    with driver.session() as session:
        result = session.run(query)
        for record in result:
            s_id = record["source_id"]
            s_lbl = record["source_label"]
            if s_id not in nodes_dict:
                nodes_dict[s_id] = {
                    "id": s_id,
                    "label": get_label(s_lbl, record["source_props"]),
                    "group": s_lbl,
                }

            t_id = record["target_id"]
            t_lbl = record["target_label"]
            if t_id not in nodes_dict:
                nodes_dict[t_id] = {
                    "id": t_id,
                    "label": get_label(t_lbl, record["target_props"]),
                    "group": t_lbl,
                }

            edges.append({"from": s_id, "to": t_id, "label": record["rel_type"]})

    return {"nodes": list(nodes_dict.values()), "edges": edges}


# --- 5. DATA MODELS ---
class PatientInput(BaseModel):
    patient_text: str


class ChatInput(BaseModel):
    context: str
    question: str


# --- 6. FASTAPI APP SETUP ---
@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "Starting Diagnostic Odyssey API.",
        extra={
            "extra_fields": {
                "groq_model": GROQ_MODEL,
                "cache_backend": cache.backend,
                "allowed_origins": ALLOWED_ORIGINS,
            }
        },
    )
    yield
    driver.close()
    logger.info("Closed Neo4j driver cleanly on shutdown.")


app = FastAPI(title="Diagnostic Odyssey Enterprise API", lifespan=lifespan)

_PROTECTED_PATHS = {"/analyze-patient", "/analyze-patient/stream", "/chat"}


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    _inc_metric("requests_total")
    rate_headers: Dict[str, str] = {}

    if request.method != "OPTIONS" and request.url.path in _PROTECTED_PATHS:
        try:
            verify_api_key(request, API_AUTH_KEY)
        except HTTPException as exc:
            resp = JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=exc.headers)
            resp.headers["X-Content-Type-Options"] = "nosniff"
            resp.headers["X-Frame-Options"] = "DENY"
            resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
            return resp

        allowed, remaining, retry_after = rate_limiter.allow(get_client_ip(request))
        rate_headers = {
            "X-RateLimit-Limit": str(rate_limiter.max_requests),
            "X-RateLimit-Remaining": str(remaining),
            "X-RateLimit-Window": str(rate_limiter.window_seconds),
        }
        if not allowed:
            resp = JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded. Try again in {retry_after}s."},
                headers={**rate_headers, "Retry-After": str(retry_after)},
            )
            resp.headers["X-Content-Type-Options"] = "nosniff"
            resp.headers["X-Frame-Options"] = "DENY"
            resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
            return resp

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    for k, v in rate_headers.items():
        response.headers[k] = v
    return response


# Registered after the security middleware so that it wraps it: otherwise the 401 and 429
# responses go out without CORS headers and the browser reports them as a failed connection.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials="*" not in ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Retry-After"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint reporting Neo4j connectivity, model config, and cache metrics."""
    neo4j_ok, neo4j_err = await asyncio.to_thread(_check_neo4j_health)
    payload: Dict[str, Any] = {
        "status": "ok" if neo4j_ok else "degraded",
        "neo4j": "ok" if neo4j_ok else f"error: {neo4j_err}",
        "groq_model": GROQ_MODEL,
        "groq_configured": bool(GROQ_API_KEY),
        "auth_enabled": bool(API_AUTH_KEY),
        "rate_limit": {
            "requests": rate_limiter.max_requests,
            "window_seconds": rate_limiter.window_seconds,
            "backend": "redis" if rate_limiter._redis is not None else "memory",
        },
        "cache": cache.stats(),
    }
    return payload


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    """Lightweight Prometheus-compatible text exposition metrics endpoint."""
    cache_stats = cache.stats()
    with _metrics_lock:
        snapshot = dict(_metrics_state)
    lines = [
        "# HELP odyssey_requests_total Total HTTP requests handled.",
        "# TYPE odyssey_requests_total counter",
        f"odyssey_requests_total {snapshot['requests_total']}",
        "# HELP odyssey_analyze_requests_total Total /analyze-patient requests.",
        "# TYPE odyssey_analyze_requests_total counter",
        f"odyssey_analyze_requests_total {snapshot['analyze_total']}",
        "# HELP odyssey_stream_requests_total Total /analyze-patient/stream requests.",
        "# TYPE odyssey_stream_requests_total counter",
        f"odyssey_stream_requests_total {snapshot['stream_total']}",
        "# HELP odyssey_chat_requests_total Total /chat requests.",
        "# TYPE odyssey_chat_requests_total counter",
        f"odyssey_chat_requests_total {snapshot['chat_total']}",
        "# HELP odyssey_errors_total Total server errors on inference endpoints.",
        "# TYPE odyssey_errors_total counter",
        f"odyssey_errors_total {snapshot['errors_total']}",
        "# HELP odyssey_cache_hits_total Cache hits across Neo4j and PubMed.",
        "# TYPE odyssey_cache_hits_total counter",
        f"odyssey_cache_hits_total {cache_stats['hits']}",
        "# HELP odyssey_cache_misses_total Cache misses across Neo4j and PubMed.",
        "# TYPE odyssey_cache_misses_total counter",
        f"odyssey_cache_misses_total {cache_stats['misses']}",
        "# HELP odyssey_rate_limited_total Total requests rejected with HTTP 429.",
        "# TYPE odyssey_rate_limited_total counter",
        f"odyssey_rate_limited_total {rate_limiter.limited_total}",
        "# HELP odyssey_last_total_latency_ms Most recent end-to-end analysis latency in ms.",
        "# TYPE odyssey_last_total_latency_ms gauge",
        f"odyssey_last_total_latency_ms {snapshot['last_total_latency_ms']:.1f}",
        "# HELP odyssey_last_ttft_ms Most recent streaming Time-To-First-Token in ms.",
        "# TYPE odyssey_last_ttft_ms gauge",
        f"odyssey_last_ttft_ms {snapshot['last_ttft_ms']:.1f}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


async def _timed_neo4j(disease: str) -> Tuple[Tuple[str, bool, List[str]], float]:
    t0 = time.perf_counter()
    res = await asyncio.to_thread(fetch_neo4j_context, disease)
    return res, (time.perf_counter() - t0) * 1000.0


async def _timed_pubmed(disease: str) -> Tuple[Tuple[str, bool, List[str]], float]:
    t0 = time.perf_counter()
    try:
        res = await asyncio.wait_for(
            asyncio.to_thread(fetch_pubmed_context, disease),
            timeout=PUBMED_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        warning = f"PubMed retrieval timed out after {PUBMED_TIMEOUT_SECONDS}s; continuing without live literature."
        logger.warning(warning, extra={"extra_fields": {"disease": disease}})
        res = ("", False, [warning])
    return res, (time.perf_counter() - t0) * 1000.0


@app.post("/analyze-patient")
async def analyze_patient(data: PatientInput, background_tasks: BackgroundTasks):
    request_id = uuid.uuid4().hex[:12]
    total_start = time.perf_counter()
    warnings: List[str] = []

    patient_text = data.patient_text.strip()
    if not patient_text:
        raise HTTPException(status_code=400, detail="patient_text must not be empty.")
    if len(patient_text) > MAX_PATIENT_TEXT_CHARS:
        raise HTTPException(status_code=413, detail=f"patient_text exceeds {MAX_PATIENT_TEXT_CHARS} characters.")
    _inc_metric("analyze_total")

    try:
        t0 = time.perf_counter()
        disease = (
            await asyncio.to_thread(
                call_groq_with_retry,
                [
                    {
                        "role": "user",
                        "content": f"Reply ONLY with the primary disease or medical condition in this text (1-3 words). Do not say anything else: {patient_text[:1000]}",
                    }
                ],
                0.1,
            )
        ).strip()
        extract_ms = (time.perf_counter() - t0) * 1000.0

        # Run Neo4j + PubMed retrieval concurrently so wall-clock time is max(neo4j, pubmed) instead of sum
        neo4j_outcome, pubmed_outcome = await asyncio.gather(
            _timed_neo4j(disease),
            _timed_pubmed(disease),
            return_exceptions=True,
        )

        if isinstance(neo4j_outcome, Exception):
            warning = f"Neo4j retrieval failed: {neo4j_outcome}"
            warnings.append(warning)
            local_data, neo4j_hit, neo4j_ms = f"Neo4j Fetch Error: {neo4j_outcome}", False, 0.0
        else:
            (local_data, neo4j_hit, neo4j_warnings), neo4j_ms = neo4j_outcome
            warnings.extend(neo4j_warnings)

        if isinstance(pubmed_outcome, Exception):
            warning = f"PubMed retrieval failed: {pubmed_outcome}"
            warnings.append(warning)
            global_data, pubmed_hit, pubmed_ms = "", False, 0.0
        else:
            (global_data, pubmed_hit, pubmed_warnings), pubmed_ms = pubmed_outcome
            warnings.extend(pubmed_warnings)

        # Persist the new patient note asynchronously AFTER sending the HTTP response
        background_tasks.add_task(save_to_neo4j, patient_text, disease)

        total_context = (
            f"Current Patient:\n{patient_text}\n\n"
            f"Past Hospital Graph History:\n{local_data}\n\n"
            f"Global Literature:\n{global_data}"
        )

        report_prompt = _build_report_prompt(total_context)

        t0 = time.perf_counter()
        ai_answer = await asyncio.to_thread(
            call_groq_with_retry,
            [{"role": "user", "content": report_prompt}],
            0.2,
        )
        llm_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        metrics = await asyncio.to_thread(
            calculate_metrics,
            ai_answer,
            total_context,
            f"Diagnosis and treatment for {disease}",
        )
        eval_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - total_start) * 1000.0
        _set_metric("last_total_latency_ms", total_ms)
        telemetry = {
            "request_id": request_id,
            "model": GROQ_MODEL,
            "cache_hits": {"neo4j": neo4j_hit, "pubmed": pubmed_hit},
            "latency_ms": {
                "extract": round(extract_ms, 1),
                "neo4j": round(neo4j_ms, 1),
                "pubmed": round(pubmed_ms, 1),
                "llm": round(llm_ms, 1),
                "eval": round(eval_ms, 1),
                "total": round(total_ms, 1),
            },
            "warnings": warnings,
        }

        logger.info(
            "Analyzed patient note.",
            extra={
                "extra_fields": {
                    "endpoint": "/analyze-patient",
                    "request_id": request_id,
                    "disease": disease,
                    "cache_hits": telemetry["cache_hits"],
                    "latency_ms": telemetry["latency_ms"],
                    "warnings_count": len(warnings),
                }
            },
        )

        return {
            "status": "success",
            "disease_detected": disease,
            "ai_report": ai_answer,
            "metrics": metrics,
            "raw_context": total_context,
            "telemetry": telemetry,
        }
    except HTTPException:
        raise
    except Exception as exc:
        _inc_metric("errors_total")
        logger.error(
            "Patient analysis failed.",
            extra={
                "extra_fields": {
                    "endpoint": "/analyze-patient",
                    "request_id": request_id,
                    "error": str(exc),
                }
            },
        )
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/analyze-patient/stream")
async def analyze_patient_stream(data: PatientInput, background_tasks: BackgroundTasks):
    """Streams analysis progress and token-by-token LLM output via Server-Sent Events (SSE)."""
    patient_text = data.patient_text.strip()
    if not patient_text:
        raise HTTPException(status_code=400, detail="patient_text must not be empty.")
    if len(patient_text) > MAX_PATIENT_TEXT_CHARS:
        raise HTTPException(status_code=413, detail=f"patient_text exceeds {MAX_PATIENT_TEXT_CHARS} characters.")
    _inc_metric("stream_total")

    request_id = uuid.uuid4().hex[:12]

    async def event_generator():
        total_start = time.perf_counter()
        warnings: List[str] = []
        loop = asyncio.get_running_loop()

        try:
            yield _format_sse("stage", {"stage": "extracting", "request_id": request_id})
            t0 = time.perf_counter()
            disease = (
                await asyncio.to_thread(
                    call_groq_with_retry,
                    [
                        {
                            "role": "user",
                            "content": f"Reply ONLY with the primary disease or medical condition in this text (1-3 words). Do not say anything else: {patient_text[:1000]}",
                        }
                    ],
                    0.1,
                )
            ).strip()
            extract_ms = (time.perf_counter() - t0) * 1000.0
            yield _format_sse("disease", {"disease_detected": disease})

            yield _format_sse("stage", {"stage": "retrieving"})
            neo4j_outcome, pubmed_outcome = await asyncio.gather(
                _timed_neo4j(disease),
                _timed_pubmed(disease),
                return_exceptions=True,
            )

            if isinstance(neo4j_outcome, Exception):
                warning = f"Neo4j retrieval failed: {neo4j_outcome}"
                warnings.append(warning)
                local_data, neo4j_hit, neo4j_ms = f"Neo4j Fetch Error: {neo4j_outcome}", False, 0.0
            else:
                (local_data, neo4j_hit, neo4j_warnings), neo4j_ms = neo4j_outcome
                warnings.extend(neo4j_warnings)

            if isinstance(pubmed_outcome, Exception):
                warning = f"PubMed retrieval failed: {pubmed_outcome}"
                warnings.append(warning)
                global_data, pubmed_hit, pubmed_ms = "", False, 0.0
            else:
                (global_data, pubmed_hit, pubmed_warnings), pubmed_ms = pubmed_outcome
                warnings.extend(pubmed_warnings)

            yield _format_sse(
                "retrieval",
                {
                    "cache_hits": {"neo4j": neo4j_hit, "pubmed": pubmed_hit},
                    "latency_ms": {"neo4j": round(neo4j_ms, 1), "pubmed": round(pubmed_ms, 1)},
                    "warnings": warnings,
                },
            )

            # Persist asynchronously after the stream completes
            background_tasks.add_task(save_to_neo4j, patient_text, disease)

            total_context = (
                f"Current Patient:\n{patient_text}\n\n"
                f"Past Hospital Graph History:\n{local_data}\n\n"
                f"Global Literature:\n{global_data}"
            )
            report_prompt = _build_report_prompt(total_context)

            yield _format_sse("stage", {"stage": "synthesizing"})
            queue: "asyncio.Queue[Tuple[str, Any]]" = asyncio.Queue()
            llm_start = time.perf_counter()

            def _produce_tokens() -> None:
                try:
                    for delta in stream_groq_with_retry([{"role": "user", "content": report_prompt}], 0.2):
                        loop.call_soon_threadsafe(queue.put_nowait, ("token", delta))
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

            producer = asyncio.create_task(asyncio.to_thread(_produce_tokens))
            chunks: List[str] = []
            ttft_ms: Optional[float] = None

            while True:
                kind, payload = await queue.get()
                if kind == "token":
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - total_start) * 1000.0
                    chunks.append(payload)
                    yield _format_sse("token", {"delta": payload})
                elif kind == "error":
                    await producer
                    raise payload
                else:
                    break

            await producer
            llm_ms = (time.perf_counter() - llm_start) * 1000.0
            ai_answer = "".join(chunks)

            t0 = time.perf_counter()
            metrics = await asyncio.to_thread(
                calculate_metrics,
                ai_answer,
                total_context,
                f"Diagnosis and treatment for {disease}",
            )
            eval_ms = (time.perf_counter() - t0) * 1000.0
            total_ms = (time.perf_counter() - total_start) * 1000.0
            _set_metric("last_total_latency_ms", total_ms)
            _set_metric("last_ttft_ms", ttft_ms if ttft_ms is not None else total_ms)

            telemetry = {
                "request_id": request_id,
                "model": GROQ_MODEL,
                "streaming": True,
                "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else round(total_ms, 1),
                "cache_hits": {"neo4j": neo4j_hit, "pubmed": pubmed_hit},
                "latency_ms": {
                    "extract": round(extract_ms, 1),
                    "neo4j": round(neo4j_ms, 1),
                    "pubmed": round(pubmed_ms, 1),
                    "llm": round(llm_ms, 1),
                    "eval": round(eval_ms, 1),
                    "total": round(total_ms, 1),
                },
                "warnings": warnings,
            }

            logger.info(
                "Streamed patient analysis.",
                extra={
                    "extra_fields": {
                        "endpoint": "/analyze-patient/stream",
                        "request_id": request_id,
                        "disease": disease,
                        "ttft_ms": telemetry["ttft_ms"],
                        "cache_hits": telemetry["cache_hits"],
                        "latency_ms": telemetry["latency_ms"],
                        "warnings_count": len(warnings),
                    }
                },
            )

            yield _format_sse(
                "complete",
                {
                    "status": "success",
                    "disease_detected": disease,
                    "ai_report": ai_answer,
                    "metrics": metrics,
                    "raw_context": total_context,
                    "telemetry": telemetry,
                },
            )
        except Exception as exc:
            _inc_metric("errors_total")
            logger.error(
                "Streaming patient analysis failed.",
                extra={
                    "extra_fields": {
                        "endpoint": "/analyze-patient/stream",
                        "request_id": request_id,
                        "error": str(exc),
                    }
                },
            )
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat")
async def chat_with_report(data: ChatInput):
    question = data.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty.")
    _inc_metric("chat_total")
    try:
        chat_prompt = (
            f"Background Context (Patient + Literature):\n{data.context}\n\n"
            f"Doctor's Follow-up Question: {question}\n\n"
            "Provide a concise, direct medical answer based ONLY on the context."
        )
        reply = await asyncio.to_thread(
            call_groq_with_retry,
            [{"role": "user", "content": chat_prompt}],
            0.3,
        )
        return {"reply": reply}
    except Exception as exc:
        logger.error(
            "Chat endpoint failed.",
            extra={"extra_fields": {"endpoint": "/chat", "error": str(exc)}},
        )
        raise HTTPException(status_code=500, detail=str(exc))


# --- GRAPH VISUALIZATION ENDPOINT ---
@app.get("/graph-data")
async def get_graph_data():
    """Fetches nodes and edges from Neo4j to visualize on frontend."""
    try:
        return await asyncio.to_thread(_fetch_graph_data_sync)
    except Exception as exc:
        logger.error(
            "Graph data fetch failed.",
            extra={"extra_fields": {"endpoint": "/graph-data", "error": str(exc)}},
        )
        raise HTTPException(status_code=500, detail=str(exc))
