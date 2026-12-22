import shutil
from pathlib import Path
from sqlalchemy.orm import Session

from config import settings
from models import Subject, Document, ActivityLog
from services.rag_service import ingest_document


def load_sample_academic_pack(db: Session, user_id: int) -> dict:
    """
    Creates two realistic academic subjects (DBMS and Operating Systems)
    and ingests sample syllabus & lecture notes through the full RAG pipeline
    for the specified user.
    """
    existing_dbms = (
        db.query(Subject)
        .filter(Subject.user_id == user_id, Subject.code == "CS301")
        .first()
    )
    if existing_dbms and existing_dbms.documents:
        return {"loaded": False, "message": "Sample academic materials are already loaded in your library."}

    # Subject 1: DBMS
    dbms = existing_dbms or Subject(
        user_id=user_id,
        name="Database Management Systems",
        code="CS301",
        description="Relational databases, SQL, ER modeling, normalization, ACID transactions, and B+ Tree indexing.",
        color="#4f46e5",
    )
    if not existing_dbms:
        db.add(dbms)
        db.flush()

    # Subject 2: OS
    existing_os = (
        db.query(Subject)
        .filter(Subject.user_id == user_id, Subject.code == "CS302")
        .first()
    )
    os_subj = existing_os or Subject(
        user_id=user_id,
        name="Operating Systems",
        code="CS302",
        description="Process management, CPU scheduling, synchronization, deadlocks, paging, and virtual memory.",
        color="#0ea5e9",
    )
    if not existing_os:
        db.add(os_subj)
        db.flush()

    user_upload_dir = settings.UPLOAD_DIR / str(user_id)
    user_upload_dir.mkdir(parents=True, exist_ok=True)

    sample_specs = [
        (dbms, "dbms_syllabus.txt", "DBMS Complete Course Syllabus", "syllabus", "auto"),
        (dbms, "dbms_unit1_notes.txt", "DBMS Unit 1 — Architecture & ER Model", "lecture_notes", "Unit 1"),
        (dbms, "dbms_unit3_normalization_notes.txt", "DBMS Units 3 & 4 — Normalization, ACID & Indexing", "study_material", "auto"),
        (os_subj, "os_syllabus_and_notes.txt", "OS Complete Study Notes (Units 1–3)", "lecture_notes", "auto"),
    ]

    ingested_docs = []
    for subj, fname, title, category, unit in sample_specs:
        src = settings.SAMPLE_DOCS_DIR / fname
        if not src.exists():
            continue
        dest = user_upload_dir / f"sample_{subj.id}_{fname}"
        shutil.copyfile(src, dest)
        doc = Document(
            user_id=user_id,
            subject_id=subj.id,
            title=title,
            original_filename=fname,
            stored_path=str(dest),
            file_type="txt",
            doc_category=category,
            unit=unit if unit != "auto" else "General",
            file_size=dest.stat().st_size,
            status="processing",
        )
        db.add(doc)
        db.flush()
        ingest_document(db, doc, dest)
        ingested_docs.append(doc)

    db.add(
        ActivityLog(
            user_id=user_id,
            action_type="upload",
            title="Loaded Sample Academic Pack",
            detail=f"Added DBMS (CS301) and Operating Systems (CS302) with {len(ingested_docs)} indexed documents.",
            subject_id=dbms.id,
        )
    )
    db.commit()
    return {
        "loaded": True,
        "subjects_created": 2,
        "documents_ingested": len(ingested_docs),
        "message": f"Loaded {len(ingested_docs)} sample academic documents into your RAG library.",
    }
