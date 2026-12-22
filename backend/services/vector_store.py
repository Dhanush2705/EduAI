import math
import re
from typing import Any, List, Optional
import numpy as np
from sqlalchemy.orm import Session

from models import DocumentChunk
from services.chunker import STOPWORDS
from services.embedding_service import embedding_service, _simple_stem


def _tokenize_bm25(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9_+-]{2,}", (text or "").lower())
    return [_simple_stem(t) for t in toks if t not in STOPWORDS]


class VectorStore:
    """
    Persistent SQLite-backed hybrid vector store with:
    - Strict user_id isolation
    - Metadata filtering (subject_id, unit, doc_category, document_ids)
    - Dense cosine similarity search via NumPy
    - BM25 lexical scoring fusion (hybrid semantic + keyword retrieval)
    - Relevance filtering & source attribution
    """

    def search(
        self,
        db: Session,
        user_id: int,
        query: str,
        subject_id: Optional[int] = None,
        unit: Optional[str] = None,
        doc_category: Optional[str] = None,
        document_ids: Optional[List[int]] = None,
        top_k: int = 6,
        min_score: float = 0.05,
    ) -> list[dict[str, Any]]:
        q = db.query(DocumentChunk).filter(DocumentChunk.user_id == user_id)

        if subject_id is not None:
            q = q.filter(DocumentChunk.subject_id == subject_id)
        if unit and unit.lower() not in ("all", "all units", ""):
            q = q.filter(DocumentChunk.unit == unit)
        if doc_category and doc_category.lower() not in ("all", ""):
            q = q.filter(DocumentChunk.doc_category == doc_category)
        if document_ids:
            q = q.filter(DocumentChunk.document_id.in_(document_ids))

        chunks = q.all()
        if not chunks:
            return []

        query_vec, query_provider = embedding_service.embed_query(query)
        q_arr = np.array(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 1e-8:
            q_arr /= q_norm

        # Prepare BM25 corpus stats
        query_terms = _tokenize_bm25(query)
        doc_tokens_list = [_tokenize_bm25(c.content + " " + (c.section_heading or "") + " " + (c.unit or "")) for c in chunks]
        n_docs = len(chunks)
        avgdl = sum(len(dt) for dt in doc_tokens_list) / max(n_docs, 1)

        df: dict[str, int] = {}
        for dt in doc_tokens_list:
            for t in set(dt):
                df[t] = df.get(t, 0) + 1

        k1, b = 1.5, 0.75
        bm25_raw_scores: list[float] = []
        vec_scores: list[float] = []

        for chunk, doc_tokens in zip(chunks, doc_tokens_list):
            # Dense cosine similarity (only when dimensions match)
            c_emb = chunk.embedding_json
            if isinstance(c_emb, list) and len(c_emb) == len(q_arr):
                c_arr = np.array(c_emb, dtype=np.float32)
                c_norm = float(np.linalg.norm(c_arr))
                cos = float(np.dot(q_arr, c_arr) / c_norm) if c_norm > 1e-8 else 0.0
                cos = max(0.0, cos)
            else:
                cos = 0.0
            vec_scores.append(cos)

            # BM25 lexical score
            score = 0.0
            dl = len(doc_tokens)
            if dl > 0 and query_terms:
                tf_map: dict[str, int] = {}
                for t in doc_tokens:
                    tf_map[t] = tf_map.get(t, 0) + 1
                for qt in query_terms:
                    f = tf_map.get(qt, 0)
                    if f == 0:
                        continue
                    idf = math.log((n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0)
                    denom = f + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
                    score += idf * (f * (k1 + 1.0)) / denom
            bm25_raw_scores.append(score)

        max_bm25 = max(bm25_raw_scores) if bm25_raw_scores else 0.0

        ranked = []
        for chunk, v_score, b_raw in zip(chunks, vec_scores, bm25_raw_scores):
            b_norm = (b_raw / max_bm25) if max_bm25 > 1e-8 else 0.0
            # Hybrid fusion: semantic dense vector + lexical BM25
            hybrid = 0.65 * v_score + 0.35 * b_norm if max_bm25 > 0 else v_score
            # Slight syllabus priority when searching broadly for syllabus coverage
            if doc_category is None and chunk.doc_category == "syllabus" and "syllabus" in query.lower():
                hybrid = min(1.0, hybrid + 0.12)

            if hybrid >= min_score or (max_bm25 == 0 and len(chunks) <= top_k):
                ranked.append({
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "subject_id": chunk.subject_id,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "unit": chunk.unit,
                    "section_heading": chunk.section_heading,
                    "page_number": chunk.page_number,
                    "doc_category": chunk.doc_category,
                    "source_filename": chunk.source_filename,
                    "keywords": chunk.keywords or [],
                    "embedding_provider": chunk.embedding_provider,
                    "vector_score": round(v_score, 4),
                    "bm25_score": round(b_norm, 4),
                    "score": round(hybrid, 4),
                    "snippet": (chunk.content[:260] + "...") if len(chunk.content) > 260 else chunk.content,
                })

        ranked.sort(key=lambda x: x["score"], reverse=True)

        # If strict min_score filtered everything out, return top matches for graceful coverage
        if not ranked and chunks:
            fallback = sorted(
                [
                    {
                        "chunk_id": c.id,
                        "document_id": c.document_id,
                        "subject_id": c.subject_id,
                        "chunk_index": c.chunk_index,
                        "content": c.content,
                        "unit": c.unit,
                        "section_heading": c.section_heading,
                        "page_number": c.page_number,
                        "doc_category": c.doc_category,
                        "source_filename": c.source_filename,
                        "keywords": c.keywords or [],
                        "embedding_provider": c.embedding_provider,
                        "vector_score": round(vs, 4),
                        "bm25_score": 0.0,
                        "score": round(vs, 4),
                        "snippet": (c.content[:260] + "...") if len(c.content) > 260 else c.content,
                    }
                    for c, vs in zip(chunks, vec_scores)
                ],
                key=lambda x: x["score"],
                reverse=True,
            )
            ranked = fallback[:top_k]

        return ranked[:top_k]

    def sample_diverse_chunks(
        self,
        db: Session,
        user_id: int,
        subject_id: int,
        unit: Optional[str] = None,
        document_ids: Optional[List[int]] = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """
        Selects diverse representative chunks evenly spread across units/documents
        for Complete Syllabus or broad Subject question generation.
        """
        q = db.query(DocumentChunk).filter(
            DocumentChunk.user_id == user_id,
            DocumentChunk.subject_id == subject_id,
        )
        if unit and unit.lower() not in ("all", "all units", ""):
            q = q.filter(DocumentChunk.unit == unit)
        if document_ids:
            q = q.filter(DocumentChunk.document_id.in_(document_ids))

        chunks = q.order_by(DocumentChunk.unit, DocumentChunk.document_id, DocumentChunk.chunk_index).all()
        if not chunks:
            return []

        if len(chunks) <= limit:
            selected = chunks
        else:
            step = len(chunks) / limit
            selected = [chunks[int(i * step)] for i in range(limit)]

        return [
            {
                "chunk_id": c.id,
                "document_id": c.document_id,
                "subject_id": c.subject_id,
                "chunk_index": c.chunk_index,
                "content": c.content,
                "unit": c.unit,
                "section_heading": c.section_heading,
                "page_number": c.page_number,
                "doc_category": c.doc_category,
                "source_filename": c.source_filename,
                "keywords": c.keywords or [],
                "embedding_provider": c.embedding_provider,
                "vector_score": 1.0,
                "bm25_score": 1.0,
                "score": 1.0,
                "snippet": (c.content[:260] + "...") if len(c.content) > 260 else c.content,
            }
            for c in selected
        ]


vector_store = VectorStore()
