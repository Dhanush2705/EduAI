from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth import get_current_user
from database import get_db
from models import User, Subject, Document, DocumentChunk, GeneratedQuestion, QuestionPaper, ActivityLog
from schemas import SubjectCreate, SubjectUpdate, SubjectOut

router = APIRouter(prefix="/api/subjects", tags=["Subjects"])


def _serialize_subject(db: Session, subject: Subject, user_id: int) -> SubjectOut:
    doc_count = db.query(func.count(Document.id)).filter(Document.subject_id == subject.id, Document.user_id == user_id).scalar() or 0
    chunk_count = db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.subject_id == subject.id, DocumentChunk.user_id == user_id).scalar() or 0
    q_count = db.query(func.count(GeneratedQuestion.id)).filter(GeneratedQuestion.subject_id == subject.id, GeneratedQuestion.user_id == user_id).scalar() or 0
    t_count = db.query(func.count(QuestionPaper.id)).filter(QuestionPaper.subject_id == subject.id, QuestionPaper.user_id == user_id).scalar() or 0

    unit_rows = (
        db.query(DocumentChunk.unit)
        .filter(DocumentChunk.subject_id == subject.id, DocumentChunk.user_id == user_id)
        .distinct()
        .all()
    )
    doc_unit_rows = (
        db.query(Document.unit)
        .filter(Document.subject_id == subject.id, Document.user_id == user_id)
        .distinct()
        .all()
    )
    units = sorted({u[0] for u in unit_rows + doc_unit_rows if u[0]})

    return SubjectOut(
        id=subject.id,
        name=subject.name,
        code=subject.code or "",
        description=subject.description or "",
        color=subject.color or "#4f46e5",
        document_count=doc_count,
        chunk_count=chunk_count,
        question_count=q_count,
        test_count=t_count,
        units=units,
        created_at=subject.created_at,
    )


@router.get("", response_model=list[SubjectOut])
def list_subjects(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    subjects = db.query(Subject).filter(Subject.user_id == current_user.id).order_by(Subject.created_at.desc()).all()
    return [_serialize_subject(db, s, current_user.id) for s in subjects]


@router.post("", response_model=SubjectOut, status_code=status.HTTP_201_CREATED)
def create_subject(req: SubjectCreate, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    subject = Subject(
        user_id=current_user.id,
        name=req.name.strip(),
        code=(req.code or "").strip().upper(),
        description=(req.description or "").strip(),
        color=req.color or "#4f46e5",
    )
    db.add(subject)
    db.flush()
    db.add(
        ActivityLog(
            user_id=current_user.id,
            action_type="subject",
            title=f"Created subject: {subject.name}",
            detail=f"Code: {subject.code}" if subject.code else "New academic subject added.",
            subject_id=subject.id,
        )
    )
    db.commit()
    db.refresh(subject)
    return _serialize_subject(db, subject, current_user.id)


@router.put("/{subject_id}", response_model=SubjectOut)
def update_subject(
    subject_id: int,
    req: SubjectUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    subject = db.query(Subject).filter(Subject.id == subject_id, Subject.user_id == current_user.id).first()
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found.")
    if req.name is not None and req.name.strip():
        subject.name = req.name.strip()
    if req.code is not None:
        subject.code = req.code.strip().upper()
    if req.description is not None:
        subject.description = req.description.strip()
    if req.color is not None:
        subject.color = req.color
    db.commit()
    db.refresh(subject)
    return _serialize_subject(db, subject, current_user.id)


@router.delete("/{subject_id}")
def delete_subject(subject_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    subject = db.query(Subject).filter(Subject.id == subject_id, Subject.user_id == current_user.id).first()
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found.")
    name = subject.name
    # Remove stored files on disk
    import os
    for doc in subject.documents:
        if doc.stored_path and os.path.exists(doc.stored_path):
            try:
                os.remove(doc.stored_path)
            except Exception:
                pass
    db.delete(subject)
    db.commit()
    return {"deleted": True, "message": f"Subject '{name}' and its associated documents were removed."}
