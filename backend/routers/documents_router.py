import os
import re
import uuid
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.orm import Session

from auth import get_current_user
from config import settings
from database import get_db
from models import User, Subject, Document, DocumentChunk, ActivityLog
from schemas import DocumentOut, ChunkOut
from services.rag_service import ingest_document
from services.sample_loader import load_sample_academic_pack

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _safe_filename(name: str) -> str:
    base = Path(name or "document.txt").name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)[:120]


def _serialize_doc(doc: Document) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        subject_id=doc.subject_id,
        subject_name=doc.subject.name if doc.subject else "",
        title=doc.title,
        original_filename=doc.original_filename,
        file_type=doc.file_type,
        doc_category=doc.doc_category,
        unit=doc.unit,
        file_size=doc.file_size,
        page_count=doc.page_count,
        word_count=doc.word_count,
        chunk_count=doc.chunk_count,
        extracted_units=doc.extracted_units or [],
        summary=doc.summary or "",
        embedding_provider=doc.embedding_provider or "local-hybrid",
        status=doc.status,
        error_message=doc.error_message or "",
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.get("", response_model=list[DocumentOut])
def list_documents(
    subject_id: Optional[int] = None,
    unit: Optional[str] = None,
    doc_category: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(Document).filter(Document.user_id == current_user.id)
    if subject_id is not None:
        q = q.filter(Document.subject_id == subject_id)
    if unit and unit.lower() not in ("all", "all units", ""):
        q = q.filter(Document.unit == unit)
    if doc_category and doc_category.lower() not in ("all", ""):
        q = q.filter(Document.doc_category == doc_category)
    docs = q.order_by(Document.created_at.desc()).all()
    return [_serialize_doc(d) for d in docs]


@router.post("/upload", response_model=list[DocumentOut], status_code=status.HTTP_201_CREATED)
async def upload_documents(
    files: List[UploadFile] = File(...),
    subject_id: int = Form(...),
    doc_category: str = Form("study_material"),
    unit: str = Form("General"),
    title_prefix: str = Form(""),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    subject = db.query(Subject).filter(Subject.id == subject_id, Subject.user_id == current_user.id).first()
    if not subject:
        raise HTTPException(status_code=404, detail="Selected subject not found.")

    user_dir = settings.UPLOAD_DIR / str(current_user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    created_docs: list[DocumentOut] = []

    for f in files:
        orig_name = Path(f.filename or "document.txt").name
        ext = Path(orig_name).suffix.lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '{ext}' for '{orig_name}'. Supported: PDF, DOCX, PPTX, TXT, MD.",
            )

        content = await f.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail=f"File '{orig_name}' is empty.")
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"File '{orig_name}' exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
            )

        safe_name = f"{uuid.uuid4().hex[:10]}_{_safe_filename(orig_name)}"
        dest = user_dir / safe_name
        dest.write_bytes(content)

        stem_title = Path(orig_name).stem.replace("_", " ").replace("-", " ").strip()
        final_title = f"{title_prefix.strip()} — {stem_title}" if title_prefix.strip() else stem_title

        doc = Document(
            user_id=current_user.id,
            subject_id=subject.id,
            title=final_title[:220] or orig_name,
            original_filename=orig_name,
            stored_path=str(dest),
            file_type=ext.lstrip("."),
            doc_category=doc_category,
            unit=unit.strip() or "General",
            file_size=len(content),
            status="processing",
        )
        db.add(doc)
        db.flush()

        ingested = ingest_document(db, doc, dest)
        db.add(
            ActivityLog(
                user_id=current_user.id,
                action_type="upload",
                title=f"Uploaded {orig_name}",
                detail=f"Subject: {subject.name} • Unit: {ingested.unit} • {ingested.chunk_count} RAG chunks indexed ({ingested.status})",
                subject_id=subject.id,
            )
        )
        db.commit()
        db.refresh(ingested)
        created_docs.append(_serialize_doc(ingested))

    return created_docs


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == document_id, Document.user_id == current_user.id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return _serialize_doc(doc)


@router.get("/{document_id}/chunks", response_model=list[ChunkOut])
def get_document_chunks(document_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == document_id, Document.user_id == current_user.id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id, DocumentChunk.user_id == current_user.id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )
    return [
        ChunkOut(
            id=c.id,
            document_id=c.document_id,
            chunk_index=c.chunk_index,
            content=c.content,
            unit=c.unit,
            section_heading=c.section_heading or "",
            page_number=c.page_number,
            doc_category=c.doc_category,
            source_filename=c.source_filename,
            token_count=c.token_count,
            embedding_provider=c.embedding_provider,
            embedding_dim=c.embedding_dim,
            keywords=c.keywords or [],
        )
        for c in chunks
    ]


@router.put("/{document_id}", response_model=DocumentOut)
async def update_or_replace_document(
    document_id: int,
    title: Optional[str] = Form(None),
    unit: Optional[str] = Form(None),
    doc_category: Optional[str] = Form(None),
    subject_id: Optional[int] = Form(None),
    file: Optional[UploadFile] = File(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    doc = db.query(Document).filter(Document.id == document_id, Document.user_id == current_user.id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    if subject_id is not None:
        subj = db.query(Subject).filter(Subject.id == subject_id, Subject.user_id == current_user.id).first()
        if not subj:
            raise HTTPException(status_code=404, detail="Target subject not found.")
        doc.subject_id = subj.id
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).update({"subject_id": subj.id})

    if title is not None and title.strip():
        doc.title = title.strip()[:220]
    if unit is not None and unit.strip():
        doc.unit = unit.strip()
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).update({"unit": doc.unit})
    if doc_category is not None and doc_category.strip():
        doc.doc_category = doc_category.strip()
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).update({"doc_category": doc.doc_category})

    db.commit()

    # If a replacement file was uploaded, re-run full RAG ingestion pipeline
    if file and file.filename:
        orig_name = Path(file.filename).name
        ext = Path(orig_name).suffix.lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'.")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Replacement file is empty.")

        old_path = doc.stored_path
        user_dir = settings.UPLOAD_DIR / str(current_user.id)
        user_dir.mkdir(parents=True, exist_ok=True)
        dest = user_dir / f"{uuid.uuid4().hex[:10]}_{_safe_filename(orig_name)}"
        dest.write_bytes(content)

        doc.original_filename = orig_name
        doc.stored_path = str(dest)
        doc.file_type = ext.lstrip(".")
        doc.file_size = len(content)
        db.commit()
        ingest_document(db, doc, dest)

        if old_path and os.path.exists(old_path) and old_path != str(dest):
            try:
                os.remove(old_path)
            except Exception:
                pass

    db.refresh(doc)
    return _serialize_doc(doc)


@router.delete("/{document_id}")
def delete_document(document_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == document_id, Document.user_id == current_user.id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    path = doc.stored_path
    title = doc.title
    db.delete(doc)
    db.commit()
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass
    return {"deleted": True, "message": f"Deleted '{title}' and its RAG vector chunks."}


@router.post("/sample")
def load_samples(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return load_sample_academic_pack(db, current_user.id)
