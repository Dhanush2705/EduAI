from pathlib import Path
from typing import Any, List, Optional
from sqlalchemy.orm import Session

from models import Document, DocumentChunk
from services.document_processor import extract_document_segments
from services.chunker import chunk_segments
from services.embedding_service import embedding_service
from services.vector_store import vector_store


def ingest_document(db: Session, doc: Document, file_path: Path) -> Document:
    """
    Full RAG ingestion pipeline:
    1. Extract structured text from PDF/DOCX/PPTX/TXT/MD
    2. Clean & preserve headings, page/slide numbers, and detected units
    3. Split into overlapping context-aware chunks
    4. Generate L2-normalized embeddings (OpenAI / Gemini / Local Hybrid)
    5. Store chunks & embeddings in persistent SQLite vector store
    """
    try:
        doc.status = "processing"
        doc.error_message = ""
        db.commit()

        # Remove old chunks if replacing document
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()
        db.commit()

        extracted = extract_document_segments(file_path, doc.file_type)
        segments = extracted["segments"]

        if not segments or extracted["word_count"] == 0:
            doc.status = "error"
            doc.error_message = "No readable text could be extracted from this file. If it is a scanned image PDF, please upload a text-based PDF, DOCX, PPTX, or TXT."
            doc.page_count = extracted.get("page_count", 0)
            doc.word_count = 0
            doc.chunk_count = 0
            db.commit()
            return doc

        raw_chunks = chunk_segments(
            segments=segments,
            default_unit=doc.unit,
            doc_category=doc.doc_category,
            source_filename=doc.original_filename,
        )

        if not raw_chunks:
            doc.status = "error"
            doc.error_message = "Document content was too short to create searchable RAG chunks."
            db.commit()
            return doc

        texts = [c["content"] for c in raw_chunks]
        embeddings, provider_label, embed_dim = embedding_service.embed_texts(texts)

        chunk_models: list[DocumentChunk] = []
        for ch, emb in zip(raw_chunks, embeddings):
            chunk_models.append(
                DocumentChunk(
                    user_id=doc.user_id,
                    subject_id=doc.subject_id,
                    document_id=doc.id,
                    chunk_index=ch["chunk_index"],
                    content=ch["content"],
                    unit=ch["unit"],
                    section_heading=ch["section_heading"],
                    page_number=ch["page_number"],
                    doc_category=ch["doc_category"],
                    source_filename=ch["source_filename"],
                    token_count=ch["token_count"],
                    embedding_provider=provider_label,
                    embedding_dim=embed_dim,
                    embedding_json=emb,
                    keywords=ch["keywords"],
                )
            )

        db.bulk_save_objects(chunk_models)

        unique_units = sorted(set([c["unit"] for c in raw_chunks if c["unit"]] + extracted.get("detected_units", [])))
        doc.page_count = extracted["page_count"]
        doc.word_count = extracted["word_count"]
        doc.chunk_count = len(chunk_models)
        doc.extracted_units = unique_units
        doc.summary = extracted["summary"]
        doc.embedding_provider = provider_label
        doc.status = "ready"
        doc.error_message = ""
        db.commit()
        db.refresh(doc)
        return doc

    except Exception as e:
        db.rollback()
        doc.status = "error"
        doc.error_message = str(e)[:500]
        db.commit()
        return doc


def retrieve_context(
    db: Session,
    user_id: int,
    subject_id: Optional[int] = None,
    scope: str = "subject",
    unit: Optional[str] = None,
    topic: Optional[str] = None,
    document_ids: Optional[List[int]] = None,
    top_k: int = 8,
    min_score: float = 0.05,
) -> list[dict[str, Any]]:
    """
    Retrieves relevant context chunks using metadata filtering + hybrid semantic search.
    """
    if scope == "topic" and topic and topic.strip():
        return vector_store.search(
            db=db,
            user_id=user_id,
            query=topic.strip(),
            subject_id=subject_id,
            unit=unit,
            document_ids=document_ids,
            top_k=top_k,
            min_score=min_score,
        )

    if scope == "unit" and unit and unit.lower() not in ("all", "all units", ""):
        results = vector_store.sample_diverse_chunks(
            db=db,
            user_id=user_id,
            subject_id=subject_id,
            unit=unit,
            document_ids=document_ids,
            limit=top_k,
        )
        if not results:
            # Fallback semantic match mentioning the unit
            results = vector_store.search(
                db=db,
                user_id=user_id,
                query=unit,
                subject_id=subject_id,
                document_ids=document_ids,
                top_k=top_k,
                min_score=0.0,
            )
        return results

    if scope == "syllabus" and subject_id is not None:
        # Prioritize syllabus documents + diverse coverage of unit notes
        syl_chunks = vector_store.search(
            db=db,
            user_id=user_id,
            query="syllabus units topics objectives overview outcomes",
            subject_id=subject_id,
            doc_category="syllabus",
            document_ids=document_ids,
            top_k=max(3, top_k // 2),
            min_score=0.0,
        )
        seen = {c["chunk_id"] for c in syl_chunks}
        diverse = vector_store.sample_diverse_chunks(
            db=db,
            user_id=user_id,
            subject_id=subject_id,
            document_ids=document_ids,
            limit=top_k,
        )
        combined = list(syl_chunks)
        for c in diverse:
            if c["chunk_id"] not in seen and len(combined) < top_k:
                combined.append(c)
                seen.add(c["chunk_id"])
        return combined

    # Default: broad diverse subject retrieval
    if subject_id is not None:
        return vector_store.sample_diverse_chunks(
            db=db,
            user_id=user_id,
            subject_id=subject_id,
            unit=unit,
            document_ids=document_ids,
            limit=top_k,
        )

    return []


def format_sources(chunks: list[dict[str, Any]], max_sources: int = 3) -> list[dict[str, Any]]:
    sources = []
    seen = set()
    for ch in chunks:
        key = (ch.get("document_id"), ch.get("page_number"), ch.get("unit"))
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "document_id": ch.get("document_id"),
            "chunk_id": ch.get("chunk_id"),
            "filename": ch.get("source_filename", "Uploaded Document"),
            "unit": ch.get("unit", "General"),
            "page_number": ch.get("page_number", 1),
            "section": ch.get("section_heading", ""),
            "doc_category": ch.get("doc_category", "study_material"),
            "score": ch.get("score", 0.0),
            "snippet": ch.get("snippet", ""),
        })
        if len(sources) >= max_sources:
            break
    return sources
