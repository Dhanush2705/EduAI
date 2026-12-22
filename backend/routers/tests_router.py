from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from auth import get_current_user
from database import get_db
from models import User, Subject, QuestionPaper, ActivityLog
from schemas import GenerateTestRequest
from services.test_generator import generate_question_paper

router = APIRouter(prefix="/api/tests", tags=["Test Preparation"])


def _serialize_paper_summary(p: QuestionPaper) -> dict:
    return {
        "id": p.id,
        "title": p.title,
        "subject_id": p.subject_id,
        "subject_name": p.subject_name,
        "coverage": p.coverage,
        "unit": p.unit,
        "difficulty": p.difficulty,
        "bloom_levels": p.bloom_levels or [],
        "duration_minutes": p.duration_minutes,
        "total_marks": p.total_marks,
        "total_questions": p.total_questions,
        "sections": p.sections or [],
        "include_answer_key": p.include_answer_key,
        "generation_mode": p.generation_mode,
        "created_at": p.created_at.isoformat() if p.created_at else None,
    }


def _serialize_paper_detail(p: QuestionPaper) -> dict:
    base = _serialize_paper_summary(p)
    base["instructions"] = p.instructions or []
    items = []
    for item in p.items:
        q = item.question
        items.append({
            "order_index": item.order_index,
            "section_name": item.section_name,
            "marks": item.marks,
            "question": {
                "id": q.id,
                "question_type": q.question_type,
                "difficulty": q.difficulty,
                "bloom_level": q.bloom_level,
                "unit": q.unit,
                "question_text": q.question_text,
                "options": q.options or [],
                "correct_answer": q.correct_answer,
                "explanation": q.explanation,
                "key_concepts": q.key_concepts or [],
                "sources": q.sources or [],
                "marks": item.marks,
            },
        })
    base["items"] = items
    return base


@router.post("/generate", status_code=status.HTTP_201_CREATED)
def generate_test(
    req: GenerateTestRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    subject = db.query(Subject).filter(Subject.id == req.subject_id, Subject.user_id == current_user.id).first()
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found.")
    if not req.sections:
        raise HTTPException(status_code=400, detail="Please configure at least one section for the question paper.")

    paper = generate_question_paper(
        db=db,
        user_id=current_user.id,
        subject_id=subject.id,
        subject_name=subject.name,
        title=req.title or "",
        coverage=req.coverage,
        unit=req.unit,
        topic=req.topic,
        difficulty=req.difficulty,
        bloom_levels=req.bloom_levels,
        duration_minutes=req.duration_minutes,
        include_answer_key=req.include_answer_key,
        sections=req.sections,
    )

    if not paper:
        raise HTTPException(
            status_code=400,
            detail="No indexed study materials found for the selected subject/unit. Please upload documents first.",
        )

    db.add(
        ActivityLog(
            user_id=current_user.id,
            action_type="generate_test",
            title=f"Generated Test Paper: {paper.title}",
            detail=f"{paper.total_questions} questions • {paper.total_marks:g} marks • {paper.duration_minutes} mins",
            subject_id=subject.id,
        )
    )
    db.commit()
    db.refresh(paper)
    return _serialize_paper_detail(paper)


@router.get("")
def list_tests(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    papers = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.user_id == current_user.id)
        .order_by(QuestionPaper.created_at.desc())
        .all()
    )
    return [_serialize_paper_summary(p) for p in papers]


@router.get("/{paper_id}")
def get_test(paper_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.id == paper_id, QuestionPaper.user_id == current_user.id)
        .first()
    )
    if not paper:
        raise HTTPException(status_code=404, detail="Question paper not found.")
    return _serialize_paper_detail(paper)


@router.delete("/{paper_id}")
def delete_test(paper_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.id == paper_id, QuestionPaper.user_id == current_user.id)
        .first()
    )
    if not paper:
        raise HTTPException(status_code=404, detail="Question paper not found.")
    db.delete(paper)
    db.commit()
    return {"deleted": True}
