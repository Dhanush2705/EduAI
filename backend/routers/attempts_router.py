from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from auth import get_current_user
from database import get_db
from models import User, GeneratedQuestion, QuestionPaper, StudentAttempt, ActivityLog
from schemas import EvaluateSingleRequest, SubmitTestRequest
from services.evaluator_service import evaluate_student_answer

router = APIRouter(prefix="/api/attempts", tags=["Answer Evaluation"])


def _serialize_attempt(a: StudentAttempt) -> dict:
    q = a.question
    return {
        "id": a.id,
        "question_id": a.question_id,
        "paper_id": a.paper_id,
        "subject_id": a.subject_id,
        "subject_name": q.subject_name if q else "",
        "question_text": q.question_text if q else "",
        "question_type": q.question_type if q else "",
        "difficulty": q.difficulty if q else "",
        "bloom_level": q.bloom_level if q else "",
        "unit": q.unit if q else "",
        "student_answer": a.student_answer,
        "is_correct": a.is_correct,
        "marks_awarded": a.marks_awarded,
        "max_marks": a.max_marks,
        "score_percent": a.score_percent,
        "semantic_score": a.semantic_score,
        "completeness_score": a.completeness_score,
        "clarity_score": a.clarity_score,
        "strengths": a.strengths or [],
        "missing_concepts": a.missing_concepts or [],
        "improvements": a.improvements or [],
        "explanation": a.explanation,
        "reference_answer": a.reference_answer,
        "sources": a.sources or [],
        "evaluation_mode": a.evaluation_mode,
        "created_at": a.created_at.isoformat() if a.created_at else None,
    }


@router.post("/evaluate")
def evaluate_single(
    req: EvaluateSingleRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    question = (
        db.query(GeneratedQuestion)
        .filter(GeneratedQuestion.id == req.question_id, GeneratedQuestion.user_id == current_user.id)
        .first()
    )
    if not question:
        raise HTTPException(status_code=404, detail="Question not found.")

    res = evaluate_student_answer(
        db=db,
        user_id=current_user.id,
        question=question,
        student_answer=req.student_answer,
        max_marks=question.marks,
    )

    attempt = StudentAttempt(
        user_id=current_user.id,
        subject_id=question.subject_id,
        paper_id=req.paper_id,
        question_id=question.id,
        student_answer=req.student_answer,
        is_correct=res["is_correct"],
        marks_awarded=res["marks_awarded"],
        max_marks=res["max_marks"],
        score_percent=res["score_percent"],
        semantic_score=res["semantic_score"],
        completeness_score=res["completeness_score"],
        clarity_score=res["clarity_score"],
        strengths=res["strengths"],
        missing_concepts=res["missing_concepts"],
        improvements=res["improvements"],
        explanation=res["explanation"],
        reference_answer=res["reference_answer"],
        sources=res["sources"],
        evaluation_mode=res["evaluation_mode"],
    )
    db.add(attempt)
    db.add(
        ActivityLog(
            user_id=current_user.id,
            action_type="evaluate",
            title=f"Evaluated answer ({res['marks_awarded']:g}/{res['max_marks']:g} marks)",
            detail=f"{question.subject_name} • {question.bloom_level} • {res['score_percent']}%",
            subject_id=question.subject_id,
        )
    )
    db.commit()
    db.refresh(attempt)
    return _serialize_attempt(attempt)


@router.post("/submit-test")
def submit_test(
    req: SubmitTestRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.id == req.paper_id, QuestionPaper.user_id == current_user.id)
        .first()
    )
    if not paper:
        raise HTTPException(status_code=404, detail="Question paper not found.")

    ans_map = {item.question_id: item.student_answer for item in req.answers}
    evaluated = []
    total_awarded = 0.0
    total_max = 0.0
    all_missing: list[str] = []

    for item in paper.items:
        q = item.question
        if q.user_id != current_user.id:
            continue
        student_ans = ans_map.get(q.id, "")
        res = evaluate_student_answer(
            db=db,
            user_id=current_user.id,
            question=q,
            student_answer=student_ans,
            max_marks=item.marks,
        )
        attempt = StudentAttempt(
            user_id=current_user.id,
            subject_id=q.subject_id,
            paper_id=paper.id,
            question_id=q.id,
            student_answer=student_ans,
            is_correct=res["is_correct"],
            marks_awarded=res["marks_awarded"],
            max_marks=res["max_marks"],
            score_percent=res["score_percent"],
            semantic_score=res["semantic_score"],
            completeness_score=res["completeness_score"],
            clarity_score=res["clarity_score"],
            strengths=res["strengths"],
            missing_concepts=res["missing_concepts"],
            improvements=res["improvements"],
            explanation=res["explanation"],
            reference_answer=res["reference_answer"],
            sources=res["sources"],
            evaluation_mode=res["evaluation_mode"],
        )
        db.add(attempt)
        db.flush()
        total_awarded += res["marks_awarded"]
        total_max += res["max_marks"]
        all_missing.extend(res["missing_concepts"])
        evaluated.append(_serialize_attempt(attempt))

    pct = round((total_awarded / total_max) * 100, 1) if total_max > 0 else 0.0
    grade = (
        "A+" if pct >= 90 else "A" if pct >= 80 else "B+" if pct >= 70
        else "B" if pct >= 60 else "C" if pct >= 50 else "Needs Revision"
    )

    db.add(
        ActivityLog(
            user_id=current_user.id,
            action_type="evaluate",
            title=f"Completed test: {paper.title}",
            detail=f"Score: {total_awarded:g}/{total_max:g} ({pct}%) • Grade: {grade}",
            subject_id=paper.subject_id,
        )
    )
    db.commit()

    unique_missing = list(dict.fromkeys(all_missing))[:8]
    return {
        "paper_id": paper.id,
        "paper_title": paper.title,
        "total_awarded": round(total_awarded, 2),
        "total_max": round(total_max, 2),
        "overall_percent": pct,
        "grade": grade,
        "missing_concepts": unique_missing,
        "results": evaluated,
    }


@router.get("")
def list_attempts(
    subject_id: Optional[int] = None,
    paper_id: Optional[int] = None,
    limit: int = 50,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(StudentAttempt).filter(StudentAttempt.user_id == current_user.id)
    if subject_id is not None:
        q = q.filter(StudentAttempt.subject_id == subject_id)
    if paper_id is not None:
        q = q.filter(StudentAttempt.paper_id == paper_id)
    rows = q.order_by(StudentAttempt.created_at.desc()).limit(min(limit, 200)).all()
    return [_serialize_attempt(a) for a in rows]
