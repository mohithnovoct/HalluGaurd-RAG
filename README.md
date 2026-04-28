# HalluGuard-RAG

**Hallucination-Resistant QA System with Causal Relevance Reranking, Constrained Decoding, and Claim-Level NLI Verification**

> Generative AI Course Project — Department of CSE, AY 2025–26

---

## Overview

HalluGuard-RAG is a hallucination-resistant question-answering system that introduces three novel mechanisms to minimize factual errors in LLM-generated answers:

1. **Causal Relevance Reranking (CRR)** — A cross-encoder reranker trained to score passages by *causal necessity* rather than semantic similarity
2. **Constrained Decoding with Source Anchoring (CDSA)** — Token-level logit adjustment at inference time to maximize grounding in retrieved passages
3. **Claim-Level NLI Verification with Self-Repair (CLNLV-SR)** — Decomposition of answers into atomic claims, NLI verification against evidence, and targeted regeneration of non-entailed claims

## Architecture

```
┌─────────────────┐     ┌────────────────────┐     ┌──────────────────────┐
│  M1: Ingestion   │────▶│  M2: Retrieval      │────▶│  M3: Generation       │
│  & Chunking      │     │  Dense + BM25 + CRR │     │  with CDSA            │
└─────────────────┘     └────────────────────┘     └──────────────────────┘
                                                             │
                                                             ▼
                         ┌────────────────────┐     ┌──────────────────────┐
                         │  M5: Provenance     │◀────│  M4: Verification     │
                         │  API (FastAPI)      │     │  & Self-Repair        │
                         └────────────────────┘     └──────────────────────┘
```

### Module Summary

| Module | Role | Key Technology |
|--------|------|----------------|
| M1: Ingestion | Ingest, chunk, embed, store | sentence-transformers, Qdrant |
| M2: Retrieval | Dense ANN + BM25 + CRR reranking | Qdrant, rank-bm25, DeBERTa |
| M3: Generation | Source-anchored constrained decoding | Mistral-7B, custom LogitsProcessor |
| M4: Verification | Claim decomposition + NLI + self-repair | FLAN-T5, DeBERTa NLI |
| M5: API | REST API with provenance & metrics | FastAPI, Prometheus |

## Setup

### Prerequisites

- Python 3.11+
- NVIDIA GPU recommended (works on CPU with reduced performance)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd QA-RAG

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy environment configuration
cp .env.example .env
# Edit .env with your settings
```

### Models Used (All Free & Local)

| Component | Model | Size |
|-----------|-------|------|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 80MB |
| Generator | `mistralai/Mistral-7B-Instruct-v0.3` | ~4GB (4-bit) |
| Reranker (CRR) | `cross-encoder/ms-marco-MiniLM-L-12-v2` | 120MB |
| NLI Classifier | `cross-encoder/nli-deberta-v3-base` | 350MB |
| Claim Extractor | `google/flan-t5-base` | 990MB |

## Usage

### 1. Ingest Documents

```bash
# Place documents in data/raw/
python run_pipeline.py ingest ./data/raw/
```

### 2. Ask Questions

```bash
python run_pipeline.py query "What caused the fall of the Roman Empire?"
```

### 3. Start API Server

```bash
python run_pipeline.py serve
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 4. API Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is quantum entanglement?"}'
```

### 5. Run Evaluation

```bash
python run_pipeline.py eval --dataset halueval --max-samples 100
```

## Project Structure

```
QA-RAG/
├── src/
│   ├── config.py                  # Central configuration
│   ├── ingestion/                 # M1: Document processing
│   │   ├── document_loader.py     # Multi-format loader
│   │   ├── semantic_chunker.py    # Cosine-similarity chunking
│   │   ├── embedder.py            # Sentence-transformer embeddings
│   │   ├── deduplicator.py        # MinHash LSH deduplication
│   │   └── qdrant_uploader.py     # Vector DB upload
│   ├── retrieval/                 # M2: Two-stage retrieval
│   │   ├── dense_retriever.py     # Qdrant ANN search
│   │   ├── bm25_retriever.py      # BM25 sparse retrieval
│   │   ├── crr_reranker.py        # ★ CRR (Novel Contribution 1)
│   │   └── rrf_fusion.py          # Reciprocal Rank Fusion
│   ├── generation/                # M3: Constrained generation
│   │   ├── phrase_trie.py         # N-gram trie for CDSA
│   │   ├── cdsa_processor.py      # ★ CDSA (Novel Contribution 2)
│   │   ├── llm_wrapper.py         # Mistral-7B inference
│   │   └── provenance_tracker.py  # Token-level attribution
│   ├── verification/              # M4: Claim verification
│   │   ├── claim_extractor.py     # FLAN-T5 decomposition
│   │   ├── nli_classifier.py      # DeBERTa NLI
│   │   └── self_repair.py         # ★ CLNLV-SR (Novel Contribution 3)
│   └── api/                       # M5: REST API
│       ├── app.py                 # FastAPI application
│       ├── schemas.py             # Pydantic models
│       └── metrics.py             # Prometheus metrics
├── eval/                          # Evaluation harness
│   ├── metrics.py                 # All evaluation metrics
│   ├── halueval_harness.py        # HaluEval benchmark
│   └── run_eval.py                # Automated evaluation
├── training/                      # Model training scripts
│   ├── generate_crr_triples.py    # CRR data synthesis
│   ├── train_crr.py               # CRR fine-tuning
│   └── train_nli.py               # NLI fine-tuning
├── docker/Dockerfile              # Container specification
├── requirements.txt               # Dependencies
├── .env.example                   # Configuration template
└── run_pipeline.py                # CLI entry point
```

## Evaluation Metrics

### Standard Metrics
- **ROUGE-L** — Answer recall against reference answers
- **Exact Match** — String equality (case-normalized)
- **BERTScore-F1** — Semantic similarity via BERT embeddings

### Novel Metrics
- **Citation Accuracy** — Fraction of citations supported by cited passage (NLI-based)
- **NLI Entailment Rate** — Fraction of atomic claims ENTAILED by evidence
- **Expected Calibration Error (ECE)** — Confidence-accuracy alignment
- **Source Grounding Score (SGS)** — Fraction of tokens traceable to passages
- **Self-Repair Convergence Rate** — Fraction of non-entailed claims successfully repaired

## Training Custom Models

### CRR Reranker

```bash
# Generate training data from HotpotQA
python -m training.generate_crr_triples --max-samples 180000

# Train (lr=2e-5, batch=32, epochs=3)
python -m training.train_crr --epochs 3
```

### NLI Classifier

```bash
# Train on MNLI + FEVER (lr=1e-5, batch=16, epochs=5)
python -m training.train_nli --epochs 5
```

## Docker

```bash
cd docker
docker build -t halluguard-rag .
docker run -p 8000:8000 halluguard-rag
```

## Key References

- Lewis et al. — RAG (2020)
- Manakul et al. — SelfCheckGPT (2023)
- Gao et al. — RARR (2023)
- Hokamp & Liu — Lexically Constrained Decoding (2017)
- Laurer et al. — DeBERTa NLI (2023)
- HaluEval (Li et al., 2023)

## License

Academic use — Generative AI Course Project, Department of CSE.

## Reproducibility

- All hyperparameters documented in `.env.example` and `src/config.py`
- Random seed: 42 for all dataset splits
- Docker container for full environment specification
- Evaluation harness: `python run_pipeline.py eval` produces all reported numbers
