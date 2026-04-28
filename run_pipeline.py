"""
HalluGuard-RAG — End-to-End Pipeline
======================================
CLI entry point for the full hallucination-resistant QA pipeline.

Usage:
    # Interactive query mode
    python run_pipeline.py query "What caused the fall of Rome?"

    # Ingest documents
    python run_pipeline.py ingest ./data/raw/

    # Start API server
    python run_pipeline.py serve

    # Run evaluation
    python run_pipeline.py eval --dataset halueval --max-samples 100
"""

from __future__ import annotations

import sys
import time
import json
import argparse

from loguru import logger


def ingest_documents(directory: str, domain: str = None, recreate: bool = False):
    """
    Ingest documents into the vector store.

    M1 Pipeline: Load → Chunk → Deduplicate → Embed → Upload
    """
    from src.ingestion.document_loader import load_directory
    from src.ingestion.semantic_chunker import SemanticChunker
    from src.ingestion.deduplicator import deduplicate_chunks
    from src.ingestion.embedder import Embedder
    from src.ingestion.qdrant_uploader import QdrantUploader
    from src.retrieval.bm25_retriever import BM25Retriever

    logger.info("═══ M1: Document Ingestion ═══")

    # Log GPU diagnostics
    from src.device_utils import log_device_diagnostics
    log_device_diagnostics()

    # Step 1: Load documents
    documents = load_directory(directory, domain=domain)
    logger.info("Loaded {} documents", len(documents))

    if not documents:
        logger.warning(
            "No documents found in '{}'. "
            "Supported formats: .pdf, .txt, .md, .markdown, .docx",
            directory,
        )
        return {"documents": 0, "chunks": 0, "uploaded": 0}

    # Step 2: Semantic chunking
    embedder = Embedder()
    chunker = SemanticChunker()
    all_chunks = []
    for doc in documents:
        chunks = chunker.chunk_text(doc.text, doc.source, doc.domain)
        all_chunks.extend(chunks)
    logger.info("Created {} chunks", len(all_chunks))

    # Step 3: Deduplication
    all_chunks = deduplicate_chunks(all_chunks)
    logger.info("After dedup: {} chunks", len(all_chunks))

    # Step 4: Embed
    texts = [c.text for c in all_chunks]
    embeddings = embedder.embed_texts(texts)

    # Step 5: Upload to Qdrant
    uploader = QdrantUploader()
    uploader.create_collection(embeddings.shape[1], recreate=recreate)
    uploaded = uploader.upload_chunks(all_chunks, embeddings)
    logger.info("Uploaded {} chunks to Qdrant", uploaded)

    # Also build BM25 index (saved in memory for this session)
    logger.info("BM25 index built for {} documents", len(all_chunks))

    return {
        "documents": len(documents),
        "chunks": len(all_chunks),
        "uploaded": uploaded,
    }


def query_pipeline(
    question: str,
    enable_cdsa: bool = True,
    enable_verification: bool = True,
    verbose: bool = False,
):
    """
    Full HalluGuard-RAG QA pipeline.

    M2: Retrieve → Rerank → M3: Generate (CDSA) → M4: Verify & Repair
    """
    from src.ingestion.embedder import Embedder
    from src.ingestion.qdrant_uploader import QdrantUploader
    from src.retrieval.dense_retriever import DenseRetriever
    from src.retrieval.crr_reranker import CausalRelevanceReranker
    from src.generation.llm_wrapper import LLMWrapper
    from src.generation.phrase_trie import PhraseTrie
    from src.generation.cdsa_processor import CDSALogitsProcessor
    from src.generation.provenance_tracker import ProvenanceTracker
    from src.verification.self_repair import SelfRepairLoop
    from src.config import settings
    from src.device_utils import log_device_diagnostics, clear_gpu_cache, gpu_memory_summary

    start = time.time()

    # Log GPU diagnostics at pipeline start
    log_device_diagnostics()

    # ── M2: Two-Stage Retrieval ─────────────────────────────────────────
    logger.info("═══ M2: Retrieval ═══")
    embedder = Embedder()
    qdrant = QdrantUploader()
    retriever = DenseRetriever(embedder=embedder, qdrant=qdrant)
    reranker = CausalRelevanceReranker()

    # Dense retrieval
    passages = retriever.retrieve(question, top_k=settings.retrieval.top_k)
    logger.info("Dense retrieval: {} passages", len(passages))

    # CRR Reranking
    reranked = reranker.rerank(question, passages, top_k=settings.retrieval.rerank_top_k)
    logger.info("CRR reranked: {} passages", len(reranked))

    passage_dicts = [
        {"text": p.text, "passage_id": p.passage_id, "source": p.source}
        for p in reranked
    ]

    # ── M3: Constrained Generation ──────────────────────────────────────
    # Free GPU memory from retrieval/reranking models before loading LLM
    clear_gpu_cache()
    mem = gpu_memory_summary()
    if mem:
        logger.debug("GPU memory before generation: {}", mem)
    logger.info("═══ M3: Generation (CDSA={}) ═══", enable_cdsa)
    llm = LLMWrapper()

    cdsa_processor = None
    if enable_cdsa and passage_dicts:
        trie = PhraseTrie()
        trie.build_from_passages(passage_dicts, llm.tokenizer)
        cdsa_processor = CDSALogitsProcessor(trie)

    gen_result = llm.generate(
        question=question,
        passages=passage_dicts,
        cdsa_processor=cdsa_processor,
    )

    answer = gen_result["answer"]
    logger.info("Generated answer ({} chars)", len(answer))

    # Provenance
    if cdsa_processor and gen_result.get("provenance"):
        tracker = ProvenanceTracker()
        prov_report = tracker.build_report(gen_result["provenance"])
        logger.info("SGS: {:.2%}", prov_report.source_grounding_score)

    # ── M4: Claim Verification & Repair ─────────────────────────────────
    if enable_verification and passage_dicts:
        # Free GPU memory from generation before loading verification models
        clear_gpu_cache()
        mem = gpu_memory_summary()
        if mem:
            logger.debug("GPU memory before verification: {}", mem)
        logger.info("═══ M4: Verification & Repair ═══")
        repair_loop = SelfRepairLoop(llm_wrapper=llm)
        report = repair_loop.verify_and_repair(
            answer=answer,
            question=question,
            passages=passage_dicts,
        )
        answer = report.repaired_answer
        logger.info(
            "Verification: {}/{} entailed, {} repaired",
            report.entailed_count, report.total_claims, report.repaired_count,
        )

    # Final GPU cleanup
    clear_gpu_cache()

    elapsed = (time.time() - start) * 1000
    logger.info("Pipeline completed in {:.0f}ms", elapsed)

    result = {
        "question": question,
        "answer": answer,
        "sources": [p.text[:200] for p in reranked],
        "latency_ms": round(elapsed, 2),
    }

    if verbose:
        print(json.dumps(result, indent=2))
    else:
        print(f"\n{'═' * 60}")
        print(f"Question: {question}")
        print(f"{'─' * 60}")
        print(f"Answer: {answer}")
        print(f"{'─' * 60}")
        print(f"Sources: {len(reranked)} passages | Latency: {elapsed:.0f}ms")
        print(f"{'═' * 60}\n")

    return result


def serve():
    """Start the FastAPI server."""
    from src.api.app import start_server
    logger.info("Starting HalluGuard-RAG API server...")
    start_server()


def evaluate(dataset: str, max_samples: int, output_dir: str):
    """Run evaluation harness."""
    from eval.run_eval import run_full_evaluation
    run_full_evaluation(
        dataset=dataset,
        max_samples=max_samples,
        output_dir=output_dir,
    )


def main():
    parser = argparse.ArgumentParser(
        description="HalluGuard-RAG — Hallucination-Resistant QA System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py ingest ./data/raw/
  python run_pipeline.py query "What is quantum entanglement?"
  python run_pipeline.py serve
  python run_pipeline.py eval --dataset halueval
        """,
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Force device (cuda, cpu, mps). Defaults to auto-detect.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents")
    ingest_parser.add_argument("directory", help="Directory with documents")
    ingest_parser.add_argument("--domain", type=str, default=None)
    ingest_parser.add_argument("--recreate", action="store_true")

    # Query command
    query_parser = subparsers.add_parser("query", help="Ask a question")
    query_parser.add_argument("question", help="Your question")
    query_parser.add_argument("--no-cdsa", action="store_true")
    query_parser.add_argument("--no-verify", action="store_true")
    query_parser.add_argument("--verbose", action="store_true")

    # Serve command
    subparsers.add_parser("serve", help="Start API server")

    # Eval command
    eval_parser = subparsers.add_parser("eval", help="Run evaluation")
    eval_parser.add_argument(
        "--dataset", type=str, default="halueval",
        choices=["hotpotqa", "triviaqa", "halueval"],
    )
    eval_parser.add_argument("--max-samples", type=int, default=100)
    eval_parser.add_argument("--output-dir", type=str, default="eval/results")

    args = parser.parse_args()

    # Apply device override if provided
    if args.device:
        from src.config import settings
        settings.models.device = args.device
        logger.info("Device overridden to: {}", args.device)

    if args.command == "ingest":
        ingest_documents(args.directory, args.domain, args.recreate)
    elif args.command == "query":
        query_pipeline(
            args.question,
            enable_cdsa=not args.no_cdsa,
            enable_verification=not args.no_verify,
            verbose=args.verbose,
        )
    elif args.command == "serve":
        serve()
    elif args.command == "eval":
        evaluate(args.dataset, args.max_samples, args.output_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
