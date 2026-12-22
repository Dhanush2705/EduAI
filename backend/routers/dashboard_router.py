from collections import defaultdict
from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth import get_current_user
from database import get_db
from models import (
    User, Subject, Document, DocumentChunk,
    GeneratedQuestion, QuestionPaper, StudentAttempt, ActivityLog
)
from services.ai_service import ai_service
from services.embedding_service import embedding_service

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("")
def get_dashboard(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    uid = current_user.id

    total_subjects = db.query(func.count(Subject.id)).filter(Subject.user_id == uid).scalar() or 0
    total_docs = db.query(func.count(Document.id)).filter(Document.user_id == uid).scalar() or 0
    total_chunks = db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.user_id == uid).scalar() or 0
    total_questions = db.query(func.count(GeneratedQuestion.id)).filter(GeneratedQuestion.user_id == uid).scalar() or 0
    total_tests = db.query(func.count(QuestionPaper.id)).filter(QuestionPaper.user_id == uid).scalar() or 0
    total_attempts = db.query(func.count(StudentAttempt.id)).filter(StudentAttempt.user_id == uid).scalar() or 0

    avg_score_val = db.query(func.avg(StudentAttempt.score_percent)).filter(StudentAttempt.user_id == uid).scalar()
    avg_score = round(float(avg_score_val), 1) if avg_score_val is not None else 0.0

    # Subjects overview
    subjects = db.query(Subject).filter(Subject.user_id == uid).order_by(Subject.created_at.desc()).all()
    subject_cards = []
    for s in subjects:
        d_cnt = db.query(func.count(Document.id)).filter(Document.subject_id == s.id, Document.user_id == uid).scalar() or 0
        c_cnt = db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.subject_id == s.id, DocumentChunk.user_id == uid).scalar() or 0
        q_cnt = db.query(func.count(GeneratedQuestion.id)).filter(GeneratedQuestion.subject_id == s.id, GeneratedQuestion.user_id == uid).scalar() or 0
        s_avg = db.query(func.avg(StudentAttempt.score_percent)).filter(StudentAttempt.subject_id == s.id, StudentAttempt.user_id == uid).scalar()
        units = sorted({
            u[0] for u in db.query(DocumentChunk.unit).filter(DocumentChunk.subject_id == s.id, DocumentChunk.user_id == uid).distinct().all() if u[0]
        })
        subject_cards.append({
            "id": s.id,
            "name": s.name,
            "code": s.code or "",
            "color": s.color or "#4f46e5",
            "document_count": d_cnt,
            "chunk_count": c_cnt,
            "question_count": q_cnt,
            "avg_score": round(float(s_avg), 1) if s_avg is not None else None,
            "units": units,
        })

    # Recent documents
    recent_docs = [
        {
            "id": d.id,
            "title": d.title,
            "original_filename": d.original_filename,
            "subject_id": d.subject_id,
            "subject_name": d.subject.name if d.subject else "",
            "file_type": d.file_type,
            "doc_category": d.doc_category,
            "unit": d.unit,
            "chunk_count": d.chunk_count,
            "status": d.status,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in db.query(Document).filter(Document.user_id == uid).order_by(Document.created_at.desc()).limit(5).all()
    ]

    # Recent generated tests
    recent_tests = [
        {
            "id": t.id,
            "title": t.title,
            "subject_name": t.subject_name,
            "coverage": t.coverage,
            "difficulty": t.difficulty,
            "total_questions": t.total_questions,
            "total_marks": t.total_marks,
            "duration_minutes": t.duration_minutes,
            "created_at": t.created_at.isoformat() if t.created_at else None,
        }
        for t in db.query(QuestionPaper).filter(QuestionPaper.user_id == uid).order_by(QuestionPaper.created_at.desc()).limit(5).all()
    ]

    # Recent activity feed
    recent_activities = [
        {
            "id": a.id,
            "action_type": a.action_type,
            "title": a.title,
            "detail": a.detail,
            "created_at": a.created_at.isoformat() if a.created_at else None,
        }
        for a in db.query(ActivityLog).filter(ActivityLog.user_id == uid).order_by(ActivityLog.created_at.desc()).limit(8).all()
    ]

    # Performance breakdowns (by Bloom level & by Difficulty)
    attempts = db.query(StudentAttempt).filter(StudentAttempt.user_id == uid).all()
    bloom_buckets: dict[str, list[float]] = defaultdict(list)
    diff_buckets: dict[str, list[float]] = defaultdict(list)
    for a in attempts:
        if a.question:
            bloom_buckets[a.question.bloom_level].append(a.score_percent)
            diff_buckets[a.question.difficulty].append(a.score_percent)

    bloom_performance = [
        {"level": lvl, "avg_score": round(sum(scores) / len(scores), 1), "attempts": len(scores)}
        for lvl, scores in bloom_buckets.items()
    ]
    difficulty_performance = [
        {"difficulty": d, "avg_score": round(sum(scores) / len(scores), 1), "attempts": len(scores)}
        for d, scores in diff_buckets.items()
    ]

    return {
        "user": {
            "full_name": current_user.full_name,
            "institution": current_user.institution,
            "program": current_user.program,
            "semester": current_user.semester,
        },
        "stats": {
            "total_subjects": total_subjects,
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "total_questions": total_questions,
            "total_tests": total_tests,
            "total_attempts": total_attempts,
            "average_score": avg_score,
        },
        "subjects": subject_cards,
        "recent_documents": recent_docs,
        "recent_tests": recent_tests,
        "recent_activities": recent_activities,
        "bloom_performance": bloom_performance,
        "difficulty_performance": difficulty_performance,
        "ai_status": {
            **ai_service.get_status(),
            "embedding_provider": embedding_service.provider,
        },
    }
