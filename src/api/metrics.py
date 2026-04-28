"""
M5 — Prometheus Metrics
========================
Prometheus counters and histograms for monitoring the HalluGuard-RAG API.
"""

from prometheus_client import Counter, Histogram, Gauge, Info


# ── System Info ─────────────────────────────────────────────────────────────
SYSTEM_INFO = Info("halluguard", "HalluGuard-RAG system information")
SYSTEM_INFO.info({
    "version": "1.0.0",
    "project": "HalluGuard-RAG",
    "description": "Hallucination-Resistant QA System",
})

# ── Request Metrics ─────────────────────────────────────────────────────────
QUERY_COUNTER = Counter(
    "halluguard_queries_total",
    "Total number of QA queries processed",
    labelnames=["status"],
)

QUERY_LATENCY = Histogram(
    "halluguard_query_latency_seconds",
    "End-to-end query processing latency",
    buckets=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0],
)

# ── Pipeline Stage Latencies ────────────────────────────────────────────────
RETRIEVAL_LATENCY = Histogram(
    "halluguard_retrieval_latency_seconds",
    "Retrieval stage latency (dense + BM25 + reranking)",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
)

GENERATION_LATENCY = Histogram(
    "halluguard_generation_latency_seconds",
    "Generation stage latency (with CDSA)",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)

VERIFICATION_LATENCY = Histogram(
    "halluguard_verification_latency_seconds",
    "Verification and self-repair latency",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)

# ── Quality Metrics ─────────────────────────────────────────────────────────
HALLUCINATION_RATE = Gauge(
    "halluguard_hallucination_rate",
    "Running average hallucination rate",
)

ENTAILMENT_RATE = Gauge(
    "halluguard_entailment_rate",
    "Running average NLI entailment rate",
)

SOURCE_GROUNDING_SCORE = Gauge(
    "halluguard_source_grounding_score",
    "Running average source grounding score",
)

REPAIR_RATE = Gauge(
    "halluguard_repair_rate",
    "Fraction of claims that required self-repair",
)

# ── Ingestion Metrics ───────────────────────────────────────────────────────
DOCUMENTS_INGESTED = Counter(
    "halluguard_documents_ingested_total",
    "Total number of documents ingested",
)

CHUNKS_CREATED = Counter(
    "halluguard_chunks_created_total",
    "Total number of chunks created",
)
