from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from auth import get_current_user
from database import get_db
from models import User, Subject, GeneratedQuestion, ActivityLog
from schemas import GenerateQuestionsRequest
from services.question_generator import generate_questions_from_rag

router = APIRouter(prefix="/api/questions", tags=["Question Generation"])


def _serialize_question(q: GeneratedQuestion) -> dict:
    return {
        "id": q.id,
        "subject_id": q.subject_id,
        "subject_name": q.subject_name,
        "unit": q.unit,
        "scope": q.scope,
        "topic_query": q.topic_query,
        "question_type": q.question_type,
        "difficulty": q.difficulty,
        "bloom_level": q.bloom_level,
        "question_text": q.question_text,
        "options": q.options or [],
        "correct_answer": q.correct_answer,
        "explanation": q.explanation,
        "marks": q.marks,
        "key_concepts": q.key_concepts or [],
        "sources": q.sources or [],
        "generation_mode": q.generation_mode,
        "created_at": q.created_at.isoformat() if q.created_at else None,
    }


@router.post("/generate", status_code=status.HTTP_201_CREATED)
def generate_questions(
    req: GenerateQuestionsRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    subject = db.query(Subject).filter(Subject.id == req.subject_id, Subject.user_id == current_user.id).first()
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found.")

    generated_dicts, mode = generate_questions_from_rag(
        db=db,
        user_id=current_user.id,
        subject_id=subject.id,
        subject_name=subject.name,
        scope=req.scope,
        unit=req.unit,
        topic=req.topic,
        question_types=req.question_types,
        difficulty=req.difficulty,
        bloom_levels=req.bloom_levels,
        count=req.count,
        document_ids=req.document_ids,
    )

    if not generated_dicts:
        raise HTTPException(
            status_code=400,
            detail="No indexed study material found for the selected scope. Please upload documents for this subject/unit first.",
        )

    saved_models = []
    for gd in generated_dicts:
        qm = GeneratedQuestion(
            user_id=current_user.id,
            subject_id=subject.id,
            subject_name=subject.name,
            unit=gd.get("unit") or req.unit or "All Units",
            scope=req.scope,
            topic_query=req.topic or "",
            question_type=gd["question_type"],
            difficulty=gd["difficulty"],
            bloom_level=gd["bloom_level"],
            question_text=gd["question_text"],
            options=gd.get("options") or [],
            correct_answer=gd.get("correct_answer") or "",
            explanation=gd.get("explanation") or "",
            marks=gd.get("marks", 2.0),
            key_concepts=gd.get("key_concepts") or [],
            sources=gd.get("sources") or [],
            generation_mode=mode,
        )
        db.add(qm)
        saved_models.append(qm)

    db.flush()
    scope_desc = f"Unit {req.unit}" if req.scope == "unit" and req.unit else (f"Topic '{req.topic}'" if req.scope == "topic" else req.scope.title())
    db.add(
        ActivityLog(
            user_id=current_user.id,
            action_type="generate_questions",
            title=f"Generated {len(saved_models)} questions ({subject.name})",
            detail=f"Scope: {scope_desc} • Difficulty: {req.difficulty} • Mode: {mode}",
            subject_id=subject.id,
        )
    )
    db.commit()

    return {
        "questions": [_serialize_question(q) for q in saved_models],
        "total": len(saved_models),
        "generation_mode": mode,
    }


@router.get("")
def list_questions(
    subject_id: Optional[int] = None,
    unit: Optional[str] = None,
    question_type: Optional[str] = None,
    difficulty: Optional[str] = None,
    bloom_level: Optional[str] = None,
    limit: int = 50,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(GeneratedQuestion).filter(GeneratedQuestion.user_id == current_user.id)
    if subject_id is not None:
        q = q.filter(GeneratedQuestion.subject_id == subject_id)
    if unit and unit.lower() not in ("all", "all units", ""):
        q = q.filter(GeneratedQuestion.unit == unit)
    if question_type and question_type.lower() not in ("all", ""):
        q = q.filter(GeneratedQuestion.question_type == question_type)
    if difficulty and difficulty.lower() not in ("all", "mixed", ""):
        q = q.filter(GeneratedQuestion.difficulty == difficulty)
    if bloom_level and bloom_level.lower() not in ("all", ""):
        q = q.filter(GeneratedQuestion.bloom_level == bloom_level)

    items = q.order_by(GeneratedQuestion.created_at.desc()).limit(min(limit, 200)).all()
    return [_serialize_question(i) for i in items]


@router.delete("/{question_id}")
def delete_question(question_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(GeneratedQuestion).filter(GeneratedQuestion.id == question_id, GeneratedQuestion.user_id == current_user.id).first()
    if not q:
        raise HTTPException(status_code=404, detail="Question not found.")
    db.delete(q)
    db.commit()
    return {"deleted": True}
