"""Automated unit & integration tests for Diagnostic Odyssey API (zero network/API cost)."""

import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import httpx
from fastapi.testclient import TestClient

# Ensure test imports work without touching real external services
os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("NEO4J_PASSWORD", "test-password")

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from cache import HybridTTLCache  # noqa: E402
from security import SlidingWindowRateLimiter  # noqa: E402
import main  # noqa: E402


# --- 1. Cache Unit Tests ---
def test_cache_normalization_and_stats():
    cache = HybridTTLCache(max_size=4)
    assert cache.backend == "memory"
    assert cache.get("neo4j", "Diabetes Mellitus") is None

    cache.set("neo4j", "  Diabetes   Mellitus ", "cached-result", ttl_seconds=30)
    assert cache.get("neo4j", "diabetes mellitus") == "cached-result"

    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == 0.5
    assert stats["memory_entries"] == 1


def test_cache_lru_eviction():
    cache = HybridTTLCache(max_size=2)
    cache.set("neo4j", "a", "1", ttl_seconds=30)
    cache.set("neo4j", "b", "2", ttl_seconds=30)
    # Touch "a" so "b" becomes least recently used
    assert cache.get("neo4j", "a") == "1"
    cache.set("neo4j", "c", "3", ttl_seconds=30)

    assert cache.get("neo4j", "b") is None
    assert cache.get("neo4j", "a") == "1"
    assert cache.get("neo4j", "c") == "3"


def test_cache_ttl_expiration():
    cache = HybridTTLCache(max_size=4)
    cache.set("pubmed", "sepsis", "papers", ttl_seconds=0.05)
    assert cache.get("pubmed", "sepsis") == "papers"
    time.sleep(0.08)
    assert cache.get("pubmed", "sepsis") is None


def test_cache_redis_fallback_on_unreachable_url():
    cache = HybridTTLCache(max_size=4, redis_url="redis://127.0.0.1:6399/0")
    assert cache.backend == "memory"


# --- 2. Formatting & Metrics Unit Tests ---
def test_format_neo4j_record_with_description():
    rec = {
        "PatientID": "p1",
        "Description": "Shortness of breath and wheezing.",
        "NoteType": "Uploaded/Typed File",
        "MatchedEntity": "asthma",
        "Category": None,
    }
    assert main._format_neo4j_record(rec) == "Past Patient p1: Shortness of breath and wheezing."


def test_format_neo4j_record_without_description_uses_metadata():
    rec = {
        "PatientID": "90000001",
        "Description": None,
        "NoteType": "Radiology",
        "MatchedEntity": "DIABETES MELLITUS",
        "Category": "Disease_disorder",
    }
    assert (
        main._format_neo4j_record(rec)
        == "Past Patient 90000001 [Radiology]: Mentioned 'DIABETES MELLITUS' (Disease_disorder)"
    )


def test_calculate_metrics_ranges_and_empty_case():
    empty = main.calculate_metrics("", "", "")
    assert empty["factual_consistency"] == 0
    assert empty["relevancy"] == 0
    assert empty["bleu_score"] == 0

    metrics = main.calculate_metrics(
        ai_ans="Diagnosis and treatment for diabetes mellitus includes insulin and diet.",
        context="Patient has diabetes mellitus. Treatment includes insulin and diet.",
        query="Diagnosis and treatment for diabetes mellitus",
    )
    assert 0.0 <= metrics["factual_consistency"] <= 1.0
    assert 0.0 <= metrics["relevancy"] <= 1.0
    assert 0.0 <= metrics["context_relevance"] <= 1.0
    assert 0.0 <= metrics["lexical_diversity"] <= 1.0
    assert 0.0 <= metrics["bleu_score"] <= 1.0


# --- 3. API Endpoint Tests (Mocked External Dependencies) ---
@pytest.fixture()
def client(monkeypatch):
    # Fresh in-memory cache & rate limiter for every test
    monkeypatch.setattr(main, "cache", HybridTTLCache(max_size=64))
    monkeypatch.setattr(main, "rate_limiter", SlidingWindowRateLimiter(max_requests=50, window_seconds=60))
    monkeypatch.setattr(main, "API_AUTH_KEY", "")
    monkeypatch.setattr(main, "save_to_neo4j", MagicMock())
    monkeypatch.setattr(main, "driver", MagicMock())
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_ok_and_degraded(client, monkeypatch):
    monkeypatch.setattr(main, "_check_neo4j_health", lambda: (True, None))
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["neo4j"] == "ok"
    assert "cache" in body

    monkeypatch.setattr(main, "_check_neo4j_health", lambda: (False, "connection refused"))
    resp_deg = client.get("/health")
    assert resp_deg.status_code == 200
    assert resp_deg.json()["status"] == "degraded"


def test_analyze_patient_blank_returns_400(client):
    resp = client.post("/analyze-patient", json={"patient_text": "   "})
    assert resp.status_code == 400


def test_analyze_patient_caches_and_schedules_bg_save(client, monkeypatch):
    save_mock = MagicMock()
    monkeypatch.setattr(main, "save_to_neo4j", save_mock)

    llm_calls = []

    def fake_groq(messages, temperature=0.2, max_retries=3):
        llm_calls.append(temperature)
        if temperature == 0.1:
            return "Diabetes mellitus"
        return "### 1. Patient Summary\nControlled diabetes mellitus case."

    monkeypatch.setattr(main, "call_groq_with_retry", fake_groq)

    # Simulate Neo4j + PubMed raw lookup functions populating the cache
    neo4j_hits = {"calls": 0}
    pubmed_hits = {"calls": 0}

    def fake_neo4j(disease):
        cached = main.cache.get("neo4j", disease)
        if cached is not None:
            return cached, True, []
        neo4j_hits["calls"] += 1
        text = "Past Patient 1001 [Radiology]: Mentioned 'DIABETES MELLITUS' (Disease_disorder)"
        main.cache.set("neo4j", disease, text, ttl_seconds=60)
        return text, False, []

    def fake_pubmed(disease):
        cached = main.cache.get("pubmed", disease)
        if cached is not None:
            return cached, True, []
        pubmed_hits["calls"] += 1
        text = "PMID-123456: Diabetes Mellitus Review"
        main.cache.set("pubmed", disease, text, ttl_seconds=60)
        return text, False, []

    monkeypatch.setattr(main, "fetch_neo4j_context", fake_neo4j)
    monkeypatch.setattr(main, "fetch_pubmed_context", fake_pubmed)

    r1 = client.post("/analyze-patient", json={"patient_text": "Patient with polyuria."})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "success"
    assert d1["disease_detected"] == "Diabetes mellitus"
    assert d1["telemetry"]["cache_hits"] == {"neo4j": False, "pubmed": False}
    assert set(["status", "disease_detected", "ai_report", "metrics", "raw_context", "telemetry"]).issubset(d1.keys())

    r2 = client.post("/analyze-patient", json={"patient_text": "Patient with polyuria."})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["telemetry"]["cache_hits"] == {"neo4j": True, "pubmed": True}
    assert neo4j_hits["calls"] == 1
    assert pubmed_hits["calls"] == 1
    assert save_mock.call_count == 2


def test_analyze_patient_graceful_pubmed_timeout(client, monkeypatch):
    monkeypatch.setattr(main, "call_groq_with_retry", lambda msgs, temperature=0.2, **kw: "Asthma" if temperature == 0.1 else "### 1. Patient Summary\nAsthma.")
    monkeypatch.setattr(main, "fetch_neo4j_context", lambda d: ("Local record", False, []))
    monkeypatch.setattr(main, "PUBMED_TIMEOUT_SECONDS", 0.05)

    def slow_pubmed(_d):
        time.sleep(0.2)
        return "too late", False, []

    monkeypatch.setattr(main, "fetch_pubmed_context", slow_pubmed)

    resp = client.post("/analyze-patient", json={"patient_text": "Wheezing patient."})
    assert resp.status_code == 200
    warnings = resp.json()["telemetry"]["warnings"]
    assert any("timed out" in w.lower() for w in warnings)


def _parse_sse(raw_text: str):
    events = []
    for block in raw_text.strip().split("\n\n"):
        event = "message"
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            events.append((event, json.loads(data)))
    return events


def test_analyze_patient_stream_blank_returns_400(client):
    resp = client.post("/analyze-patient/stream", json={"patient_text": ""})
    assert resp.status_code == 400


def test_analyze_patient_stream_emits_expected_sse_events(client, monkeypatch):
    monkeypatch.setattr(main, "call_groq_with_retry", lambda msgs, temperature=0.2, **kw: "Sepsis")
    monkeypatch.setattr(main, "fetch_neo4j_context", lambda d: ("Past Patient 9 [Discharge]: Mentioned 'SEPSIS' (Disease)", False, []))
    monkeypatch.setattr(main, "fetch_pubmed_context", lambda d: ("PMID-999: Sepsis Update", True, []))
    monkeypatch.setattr(
        main,
        "stream_groq_with_retry",
        lambda msgs, temperature=0.2, **kw: iter(["### 1. Patient Summary\n", "Early sepsis ", "suspected."]),
    )

    resp = client.post("/analyze-patient/stream", json={"patient_text": "Fever and hypotension."})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events = _parse_sse(resp.text)
    names = [name for name, _ in events]
    assert "stage" in names
    assert "disease" in names
    assert "retrieval" in names
    assert names.count("token") == 3
    assert names[-1] == "complete"

    complete_payload = events[-1][1]
    assert complete_payload["disease_detected"] == "Sepsis"
    assert complete_payload["ai_report"] == "### 1. Patient Summary\nEarly sepsis suspected."
    assert complete_payload["telemetry"]["streaming"] is True
    assert complete_payload["telemetry"]["ttft_ms"] >= 0
    assert complete_payload["telemetry"]["cache_hits"] == {"neo4j": False, "pubmed": True}


def test_chat_endpoint_validation_and_reply(client, monkeypatch):
    assert client.post("/chat", json={"context": "ctx", "question": "  "}).status_code == 400
    monkeypatch.setattr(main, "call_groq_with_retry", lambda msgs, temperature=0.3, **kw: "Start IV fluids.")
    resp = client.post("/chat", json={"context": "ctx", "question": "Next step?"})
    assert resp.status_code == 200
    assert resp.json() == {"reply": "Start IV fluids."}


def test_graph_data_uses_element_id(client, monkeypatch):
    captured = {}

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query):
            captured["query"] = query
            return [
                {
                    "source_id": "4:db:1",
                    "source_label": "Patient",
                    "source_props": {"id": "p1"},
                    "rel_type": "DIAGNOSED_WITH",
                    "target_id": "4:db:2",
                    "target_label": "MedicalEntity",
                    "target_props": {"name": "asthma"},
                }
            ]

    fake_driver = MagicMock()
    fake_driver.session.return_value = FakeSession()
    monkeypatch.setattr(main, "driver", fake_driver)

    resp = client.get("/graph-data")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["nodes"]) == 2
    assert len(data["edges"]) == 1
    assert "elementId(" in captured["query"]
    assert "id(" not in captured["query"].replace("elementId(", "")


# --- 4. Tier 3 Security, Rate Limiting, Input Guard & Metrics Tests ---
def test_sliding_window_rate_limiter_enforces_and_resets():
    rl = SlidingWindowRateLimiter(max_requests=2, window_seconds=0.08)
    assert rl.allow("1.2.3.4") == (True, 1, 0)
    assert rl.allow("1.2.3.4") == (True, 0, 0)
    allowed, remaining, retry_after = rl.allow("1.2.3.4")
    assert allowed is False
    assert remaining == 0
    assert retry_after >= 1
    assert rl.limited_total == 1

    # Different client IP is unaffected
    assert rl.allow("5.6.7.8")[0] is True

    time.sleep(0.1)
    assert rl.allow("1.2.3.4")[0] is True


def test_middleware_api_key_auth_and_public_health(client, monkeypatch):
    monkeypatch.setattr(main, "API_AUTH_KEY", "super-secret-test-key")
    monkeypatch.setattr(main, "_check_neo4j_health", lambda: (True, None))

    # /health remains public even when auth is enabled
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["auth_enabled"] is True

    # Missing or wrong key returns 401
    assert client.post("/chat", json={"context": "ctx", "question": "hi"}).status_code == 401
    assert (
        client.post(
            "/chat",
            json={"context": "ctx", "question": "hi"},
            headers={"X-API-Key": "wrong-key"},
        ).status_code
        == 401
    )

    # Valid key succeeds
    monkeypatch.setattr(main, "call_groq_with_retry", lambda msgs, temperature=0.3, **kw: "ok")
    ok = client.post(
        "/chat",
        json={"context": "ctx", "question": "hi"},
        headers={"X-API-Key": "super-secret-test-key"},
    )
    assert ok.status_code == 200
    assert ok.json() == {"reply": "ok"}


def test_middleware_rate_limit_429_and_headers(client, monkeypatch):
    monkeypatch.setattr(main, "rate_limiter", SlidingWindowRateLimiter(max_requests=2, window_seconds=60))
    monkeypatch.setattr(main, "call_groq_with_retry", lambda msgs, temperature=0.3, **kw: "ok")

    r1 = client.post("/chat", json={"context": "ctx", "question": "q1"})
    r2 = client.post("/chat", json={"context": "ctx", "question": "q2"})
    r3 = client.post("/chat", json={"context": "ctx", "question": "q3"})

    assert r1.status_code == 200
    assert r1.headers["x-ratelimit-limit"] == "2"
    assert r1.headers["x-ratelimit-remaining"] == "1"
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "retry-after" in r3.headers


def test_security_headers_and_payload_size_guard(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_PATIENT_TEXT_CHARS", 50)
    resp = client.post("/analyze-patient", json={"patient_text": "x" * 51})
    assert resp.status_code == 413
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_prometheus_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    body = resp.text
    assert "odyssey_requests_total" in body
    assert "odyssey_cache_hits_total" in body
    assert "odyssey_rate_limited_total" in body
    assert "odyssey_last_ttft_ms" in body


def test_rejected_requests_keep_cors_headers(client, monkeypatch):
    monkeypatch.setattr(main, "API_AUTH_KEY", "test-secret")
    origin = main.ALLOWED_ORIGINS[0]
    response = client.post("/analyze-patient", json={"patient_text": "cough"}, headers={"Origin": origin})
    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == origin


def _rate_limited():
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    return main.RateLimitError("rate limited", response=response, body=None)


def test_falls_back_to_second_model_when_primary_is_rate_limited(monkeypatch):
    calls = []

    def create(**kwargs):
        calls.append(kwargs["model"])
        if kwargs["model"] == main.GROQ_MODEL:
            raise _rate_limited()
        if kwargs.get("stream"):
            return iter([MagicMock(choices=[MagicMock(delta=MagicMock(content="ok"))])])
        return MagicMock(choices=[MagicMock(message=MagicMock(content="ok"))])

    client = MagicMock()
    client.chat.completions.create.side_effect = create
    monkeypatch.setattr(main, "groq_client", client)
    messages = [{"role": "user", "content": "hi"}]

    assert main.call_groq_with_retry(messages) == "ok"
    assert list(main.stream_groq_with_retry(messages)) == ["ok"]
    assert calls == [main.GROQ_MODEL, main.GROQ_FALLBACK_MODEL] * 2
