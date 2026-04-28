"""
M5 — Pydantic Schemas
======================
Request/response models for the FastAPI Provenance API.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Request Models ──────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Incoming question-answering request."""
    question: str = Field(..., description="User question to answer", min_length=1)
    domain_filter: Optional[str] = Field(
        None, description="Optional domain filter (general/regulatory/scientific)"
    )
    enable_cdsa: bool = Field(True, description="Enable Constrained Decoding with Source Anchoring")
    enable_verification: bool = Field(True, description="Enable NLI claim verification and self-repair")
    max_sources: int = Field(5, description="Maximum number of source passages to retrieve", ge=1, le=20)


# ── Response Models ─────────────────────────────────────────────────────────

class NLILabelEnum(str, Enum):
    ENTAILED = "ENTAILED"
    NEUTRAL = "NEUTRAL"
    CONTRADICTED = "CONTRADICTED"


class ClaimVerification(BaseModel):
    """Verification result for a single atomic claim."""
    original_claim: str
    final_claim: str
    nli_label: NLILabelEnum
    confidence: float = Field(ge=0.0, le=1.0)
    was_repaired: bool
    passage_id: str = ""


class SourcePassage(BaseModel):
    """A retrieved source passage."""
    text: str
    score: float
    source: str
    domain: str = "general"
    passage_id: str = ""


class ProvenanceMap(BaseModel):
    """Token-level provenance information."""
    total_tokens: int
    grounded_tokens: int
    parametric_tokens: int
    source_grounding_score: float = Field(ge=0.0, le=1.0)
    passage_attribution: dict[str, int] = {}


class QueryResponse(BaseModel):
    """Complete response with answer, provenance, and verification."""
    answer: str
    question: str
    sources: list[SourcePassage] = []
    claim_verifications: list[ClaimVerification] = []
    provenance: Optional[ProvenanceMap] = None
    confidence_score: float = Field(0.0, ge=0.0, le=1.0)
    hallucination_risk: str = Field(
        "unknown",
        description="Overall hallucination risk: low / medium / high / unknown"
    )
    processing_time_ms: float = 0.0


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "1.0.0"
    models_loaded: dict[str, bool] = {}


class IngestRequest(BaseModel):
    """Document ingestion request."""
    directory: str = Field(..., description="Path to directory containing documents")
    domain: Optional[str] = Field(None, description="Override domain tag for all documents")
    recreate_collection: bool = Field(False, description="Delete and recreate vector collection")


class IngestResponse(BaseModel):
    """Document ingestion result."""
    documents_loaded: int
    chunks_created: int
    chunks_after_dedup: int
    chunks_uploaded: int
    collection_name: str
