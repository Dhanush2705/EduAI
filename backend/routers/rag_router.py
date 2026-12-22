from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth import get_current_user
from database import get_db
from models import User, Document, DocumentChunk, Subject
from schemas import RAGSearchRequest
from services.vector_store import vector_store
from services.embedding_service import embedding_service
from services.ai_service import ai_service

router = APIRouter(prefix="/api/rag", tags=["RAG Pipeline"])


@router.post("/search")
def semantic_search(req: RAGSearchRequest, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    results = vector_store.search(
        db=db,
        user_id=current_user.id,
        query=req.query,
        subject_id=req.subject_id,
        unit=req.unit,
        doc_category=req.doc_category,
        document_ids=req.document_ids,
        top_k=req.top_k,
        min_score=req.min_score,
    )
    return {
        "query": req.query,
        "total_results": len(results),
        "embedding_provider": embedding_service.provider,
        "ai_mode": ai_service.get_mode(),
        "results": results,
    }


@router.get("/stats")
def rag_stats(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    total_docs = db.query(func.count(Document.id)).filter(Document.user_id == current_user.id, Document.status == "ready").scalar() or 0
    total_chunks = db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.user_id == current_user.id).scalar() or 0
    total_subjects = db.query(func.count(Subject.id)).filter(Subject.user_id == current_user.id).scalar() or 0
    providers = [
        r[0]
        for r in db.query(DocumentChunk.embedding_provider)
        .filter(DocumentChunk.user_id == current_user.id)
        .distinct()
        .all()
        if r[0]
    ]
    return {
        "total_subjects": total_subjects,
        "indexed_documents": total_docs,
        "total_vectors": total_chunks,
        "embedding_providers": providers or [embedding_service.provider],
        "active_ai": ai_service.get_status(),
    }
