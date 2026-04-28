"""
HalluGuard-RAG — Central Configuration
=======================================
All hyperparameters, model paths, and system settings loaded from
environment variables with sensible defaults for local development.
"""

import os
import torch
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


def _resolve_device() -> str:
    """Auto-detect best available device."""
    device_env = os.getenv("DEVICE", "auto")
    if device_env != "auto":
        return device_env
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ModelConfig:
    """Model identifiers and paths."""
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    generator_model: str = os.getenv(
        "GENERATOR_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"
    )
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-12-v2"
    )
    nli_model: str = os.getenv(
        "NLI_MODEL", "cross-encoder/nli-deberta-v3-base"
    )
    claim_extractor_model: str = os.getenv(
        "CLAIM_EXTRACTOR_MODEL", "google/flan-t5-base"
    )
    use_4bit: bool = os.getenv("USE_4BIT_QUANTIZATION", "true").lower() == "true"
    device: str = field(default_factory=_resolve_device)


@dataclass
class QdrantConfig:
    """Qdrant vector database settings."""
    url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection: str = os.getenv("QDRANT_COLLECTION", "halluguard_docs")
    in_memory: bool = os.getenv("QDRANT_IN_MEMORY", "false").lower() == "true"
    local_path: str = os.getenv(
        "QDRANT_LOCAL_PATH", str(DATA_DIR / "qdrant_store")
    )


@dataclass
class ChunkingConfig:
    """Semantic chunking parameters."""
    min_tokens: int = int(os.getenv("CHUNK_MIN_TOKENS", "150"))
    max_tokens: int = int(os.getenv("CHUNK_MAX_TOKENS", "250"))
    similarity_threshold: float = float(
        os.getenv("CHUNK_SIMILARITY_THRESHOLD", "0.75")
    )
    dedup_jaccard_threshold: float = float(
        os.getenv("DEDUP_JACCARD_THRESHOLD", "0.85")
    )


@dataclass
class RetrievalConfig:
    """Retrieval pipeline parameters."""
    top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "20"))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "5"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))


@dataclass
class GenerationConfig:
    """Generation / CDSA parameters."""
    cdsa_lambda: float = float(os.getenv("CDSA_LAMBDA", "1.2"))
    cdsa_ngram_min: int = int(os.getenv("CDSA_NGRAM_MIN", "3"))
    cdsa_ngram_max: int = int(os.getenv("CDSA_NGRAM_MAX", "8"))
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "512"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.3"))


@dataclass
class VerificationConfig:
    """Self-repair loop parameters."""
    max_repair_iterations: int = int(os.getenv("MAX_REPAIR_ITERATIONS", "2"))


@dataclass
class APIConfig:
    """FastAPI server settings."""
    host: str = os.getenv("API_HOST", "0.0.0.0")
    port: int = int(os.getenv("API_PORT", "8000"))


@dataclass
class Settings:
    """Top-level settings aggregating all sub-configs."""
    models: ModelConfig = field(default_factory=ModelConfig)
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    api: APIConfig = field(default_factory=APIConfig)


# Singleton instance
settings = Settings()
