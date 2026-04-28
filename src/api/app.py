"""
M5 — FastAPI Provenance API
=============================
Serves the full HalluGuard-RAG pipeline as a REST API.
Endpoints: /query, /ingest, /health, /metrics
"""

from __future__ import annotations

import time
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import FileResponse, Response
from loguru import logger

from src.config import settings
from src.api.schemas import (
    QueryRequest, QueryResponse, HealthResponse,
    IngestRequest, IngestResponse,
    SourcePassage, ClaimVerification, ProvenanceMap,
    NLILabelEnum,
)
from src.api import metrics as prom


# ── Global Pipeline Components ──────────────────────────────────────────────
_pipeline = {}


def _get_pipeline():
    """Lazy-initialize pipeline components."""
    if "initialized" not in _pipeline:
        from src.ingestion.embedder import Embedder
        from src.ingestion.qdrant_uploader import QdrantUploader
        from src.retrieval.dense_retriever import DenseRetriever
        from src.retrieval.bm25_retriever import BM25Retriever
        from src.retrieval.crr_reranker import CausalRelevanceReranker
        from src.generation.llm_wrapper import LLMWrapper
        from src.generation.phrase_trie import PhraseTrie
        from src.generation.cdsa_processor import CDSALogitsProcessor
        from src.generation.provenance_tracker import ProvenanceTracker
        from src.verification.claim_extractor import ClaimExtractor
        from src.verification.nli_classifier import NLIClassifier
        from src.verification.self_repair import SelfRepairLoop

        _pipeline["embedder"] = Embedder()
        _pipeline["qdrant"] = QdrantUploader()
        _pipeline["dense_retriever"] = DenseRetriever(
            embedder=_pipeline["embedder"],
            qdrant=_pipeline["qdrant"],
        )
        _pipeline["bm25_retriever"] = BM25Retriever()
        _pipeline["reranker"] = CausalRelevanceReranker()
        _pipeline["llm"] = LLMWrapper()
        _pipeline["claim_extractor"] = ClaimExtractor()
        _pipeline["nli_classifier"] = NLIClassifier()
        _pipeline["self_repair"] = SelfRepairLoop(
            claim_extractor=_pipeline["claim_extractor"],
            nli_classifier=_pipeline["nli_classifier"],
            llm_wrapper=_pipeline["llm"],
        )
        _pipeline["provenance_tracker"] = ProvenanceTracker()
        _pipeline["initialized"] = True

        logger.info("Pipeline components initialized")

    return _pipeline


# ── App ─────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("HalluGuard-RAG API starting up...")
    yield
    logger.info("HalluGuard-RAG API shutting down...")


app = FastAPI(
    title="HalluGuard-RAG API",
    description=(
        "Hallucination-Resistant QA System with Causal Relevance Reranking, "
        "Constrained Decoding with Source Anchoring, and Claim-Level NLI "
        "Verification with Self-Repair."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

_DEMO_DIR = Path(__file__).resolve().parent.parent.parent / "demo"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    pipe = _get_pipeline()
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded={
            "embedder": pipe["embedder"]._model is not None,
            "llm": pipe["llm"]._model is not None,
            "reranker": pipe["reranker"]._model is not None,
            "nli_classifier": pipe["nli_classifier"]._model is not None,
            "claim_extractor": pipe["claim_extractor"]._model is not None,
        },
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Full HalluGuard-RAG QA pipeline.

    1. Retrieve passages (dense + BM25 + RRF)
    2. Rerank with CRR
    3. Generate answer with optional CDSA
    4. Verify claims with NLI and self-repair
    """
    start_time = time.time()

    try:
        pipe = _get_pipeline()

        # ── Stage 1: Retrieval ──────────────────────────────────────────
        retrieval_start = time.time()

        from src.retrieval.rrf_fusion import reciprocal_rank_fusion

        # Dense retrieval
        dense_results = pipe["dense_retriever"].retrieve(
            request.question,
            top_k=settings.retrieval.top_k,
            domain_filter=request.domain_filter,
        )

        # BM25 retrieval (if indexed)
        bm25_results = []
        try:
            bm25_results = pipe["bm25_retriever"].retrieve(
                request.question,
                top_k=settings.retrieval.top_k,
            )
        except RuntimeError:
            pass  # BM25 not indexed yet

        # RRF fusion
        if bm25_results:
            fused = reciprocal_rank_fusion(dense_results, bm25_results)
        else:
            fused = dense_results

        # CRR reranking
        reranked = pipe["reranker"].rerank(
            request.question, fused, top_k=request.max_sources
        )

        prom.RETRIEVAL_LATENCY.observe(time.time() - retrieval_start)

        # Convert to passage dicts for downstream modules
        passage_dicts = [
            {
                "text": p.text,
                "passage_id": p.passage_id,
                "source": p.source,
                "domain": p.domain,
                "score": p.score,
            }
            for p in reranked
        ]

        # ── Stage 2: Generation ─────────────────────────────────────────
        gen_start = time.time()

        cdsa_processor = None
        if request.enable_cdsa and passage_dicts:
            from src.generation.phrase_trie import PhraseTrie
            from src.generation.cdsa_processor import CDSALogitsProcessor

            trie = PhraseTrie()
            trie.build_from_passages(passage_dicts, pipe["llm"].tokenizer)
            cdsa_processor = CDSALogitsProcessor(trie)

        gen_result = pipe["llm"].generate(
            question=request.question,
            passages=passage_dicts,
            cdsa_processor=cdsa_processor,
        )

        answer = gen_result["answer"]
        prom.GENERATION_LATENCY.observe(time.time() - gen_start)

        # ── Stage 3: Verification & Repair ──────────────────────────────
        claim_verifications = []
        repaired_answer = answer

        if request.enable_verification and passage_dicts:
            verify_start = time.time()

            report = pipe["self_repair"].verify_and_repair(
                answer=answer,
                question=request.question,
                passages=passage_dicts,
            )

            repaired_answer = report.repaired_answer

            for r in report.claims:
                claim_verifications.append(ClaimVerification(
                    original_claim=r.original_claim,
                    final_claim=r.final_claim,
                    nli_label=NLILabelEnum(r.nli_label.value),
                    confidence=0.0,
                    was_repaired=r.was_repaired,
                ))

            prom.VERIFICATION_LATENCY.observe(time.time() - verify_start)
            prom.ENTAILMENT_RATE.set(
                report.entailed_count / report.total_claims
                if report.total_claims > 0 else 0
            )
            prom.REPAIR_RATE.set(
                report.repaired_count / report.total_claims
                if report.total_claims > 0 else 0
            )

        # ── Build Provenance ────────────────────────────────────────────
        provenance = None
        if cdsa_processor and gen_result.get("provenance"):
            prov_report = pipe["provenance_tracker"].build_report(
                gen_result["provenance"]
            )
            provenance = ProvenanceMap(
                total_tokens=prov_report.total_tokens,
                grounded_tokens=prov_report.grounded_tokens,
                parametric_tokens=prov_report.parametric_tokens,
                source_grounding_score=prov_report.source_grounding_score,
                passage_attribution=prov_report.passage_attribution,
            )
            prom.SOURCE_GROUNDING_SCORE.set(prov_report.source_grounding_score)

        # ── Compute Confidence ──────────────────────────────────────────
        if claim_verifications:
            entailed_ratio = sum(
                1 for cv in claim_verifications
                if cv.nli_label == NLILabelEnum.ENTAILED
            ) / len(claim_verifications)
        else:
            entailed_ratio = 0.5

        sgs = provenance.source_grounding_score if provenance else 0.5
        confidence = 0.6 * entailed_ratio + 0.4 * sgs

        # Hallucination risk
        if confidence >= 0.8:
            risk = "low"
        elif confidence >= 0.5:
            risk = "medium"
        else:
            risk = "high"

        # ── Response ────────────────────────────────────────────────────
        total_time_ms = (time.time() - start_time) * 1000
        prom.QUERY_LATENCY.observe(total_time_ms / 1000)
        prom.QUERY_COUNTER.labels(status="success").inc()

        return QueryResponse(
            answer=repaired_answer,
            question=request.question,
            sources=[
                SourcePassage(
                    text=p.text[:500],
                    score=p.score,
                    source=p.source,
                    domain=p.domain,
                    passage_id=p.passage_id,
                )
                for p in reranked
            ],
            claim_verifications=claim_verifications,
            provenance=provenance,
            confidence_score=round(confidence, 4),
            hallucination_risk=risk,
            processing_time_ms=round(total_time_ms, 2),
        )

    except Exception as e:
        prom.QUERY_COUNTER.labels(status="error").inc()
        logger.error("Query failed: {}", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest):
    """Ingest documents into the vector store."""
    try:
        pipe = _get_pipeline()

        from src.ingestion.document_loader import load_directory
        from src.ingestion.semantic_chunker import SemanticChunker
        from src.ingestion.deduplicator import deduplicate_chunks

        # Load documents
        documents = load_directory(request.directory, domain=request.domain)
        prom.DOCUMENTS_INGESTED.inc(len(documents))

        # Chunk
        chunker = SemanticChunker(embedding_model=pipe["embedder"]._load_model())
        all_chunks = []
        for doc in documents:
            chunks = chunker.chunk_text(doc.text, doc.source, doc.domain)
            all_chunks.extend(chunks)

        chunks_before = len(all_chunks)

        # Deduplicate
        all_chunks = deduplicate_chunks(all_chunks)
        chunks_after = len(all_chunks)

        # Embed
        texts = [c.text for c in all_chunks]
        embeddings = pipe["embedder"].embed_texts(texts)

        # Upload
        pipe["qdrant"].create_collection(
            embedding_dim=embeddings.shape[1],
            recreate=request.recreate_collection,
        )
        uploaded = pipe["qdrant"].upload_chunks(all_chunks, embeddings)

        # Index BM25
        bm25_docs = [
            {"text": c.text, "source": c.source, "domain": c.domain, "passage_id": str(i)}
            for i, c in enumerate(all_chunks)
        ]
        pipe["bm25_retriever"].index(bm25_docs)

        prom.CHUNKS_CREATED.inc(uploaded)

        return IngestResponse(
            documents_loaded=len(documents),
            chunks_created=chunks_before,
            chunks_after_dedup=chunks_after,
            chunks_uploaded=uploaded,
            collection_name=pipe["qdrant"].collection_name,
        )

    except Exception as e:
        logger.error("Ingestion failed: {}", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/", include_in_schema=False)
async def serve_demo_ui():
    """Serve the demo web interface."""
    return FileResponse(_DEMO_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(_DEMO_DIR)), name="demo-static")


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


def start_server():
    """Start the API server."""
    import uvicorn
    uvicorn.run(
        "src.api.app:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=False,
    )


if __name__ == "__main__":
    start_server()
