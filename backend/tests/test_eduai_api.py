import io
import os
import sys
import tempfile
from pathlib import Path

# Point tests at an isolated temporary SQLite database before importing app
tmp_db_dir = tempfile.mkdtemp(prefix="eduai_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(tmp_db_dir, 'test_eduai.db').as_posix()}"

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from docx import Document as DocxDocument
from pptx import Presentation
from main import app
from database import init_db

init_db()
client = TestClient(app)


def _make_docx_bytes(text: str) -> bytes:
    doc = DocxDocument()
    doc.add_heading("Unit 2: Process Synchronization", level=1)
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pptx_bytes(title: str, body: str) -> bytes:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    slide.placeholders[1].text = body
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _register_and_headers(email: str, name: str):
    res = client.post(
        "/api/auth/register",
        json={"full_name": name, "email": email, "password": "password123", "program": "B.Tech CS"},
    )
    assert res.status_code == 201, res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _make_pdf_bytes(text: str) -> bytes:
    """Builds a minimal valid single-page text PDF without external dependencies."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET"
    objs = [
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj",
        "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj",
        "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj",
        f"4 0 obj << /Length {len(stream)} >> stream\n{stream}\nendstream endobj",
        "5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj",
    ]
    out = "%PDF-1.4\n"
    offsets = []
    for obj in objs:
        offsets.append(len(out.encode("latin-1")))
        out += obj + "\n"
    xref_pos = len(out.encode("latin-1"))
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n"
    out += f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    return out.encode("latin-1")


def test_full_eduai_workflow_and_isolation():
    # 1. Health check
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["app_name"] == "EduAI"
    assert "pdf" in health.json()["supported_formats"]
    assert "pptx" in health.json()["supported_formats"]

    # 2. Register User A & User B (for strict isolation testing)
    headers_a = _register_and_headers("alice@university.edu", "Alice Student")
    headers_b = _register_and_headers("bob@university.edu", "Bob Student")

    # 3. Create Subject for Alice
    subj_res = client.post(
        "/api/subjects",
        json={"name": "Database Management Systems", "code": "CS301", "color": "#4f46e5"},
        headers=headers_a,
    )
    assert subj_res.status_code == 201, subj_res.text
    subject_id = subj_res.json()["id"]

    # Bob cannot see Alice's subject
    assert client.get("/api/subjects", headers=headers_b).json() == []

    # 4. Upload TXT, DOCX, PPTX, and PDF academic documents
    txt_content = (
        "Unit 1: Database Fundamentals\n"
        "A Database Management System is software that manages structured data, eliminates redundancy, "
        "and ensures consistency across concurrent users.\n\n"
        "Unit 3: Normalization\n"
        "Boyce-Codd Normal Form (BCNF) is a strict normal form requiring that for every non-trivial "
        "functional dependency X -> Y, X must be a superkey. Third Normal Form (3NF) removes transitive dependencies."
    ).encode("utf-8")

    docx_bytes = _make_docx_bytes(
        "A Mutex lock provides mutual exclusion for protecting a critical section against race conditions. "
        "Semaphores use wait and signal operations to coordinate concurrent threads safely."
    )

    pptx_bytes = _make_pptx_bytes(
        "Unit 4: ACID Properties",
        "Atomicity guarantees all-or-nothing execution. Consistency preserves integrity constraints. "
        "Isolation prevents interference among concurrent transactions. Durability persists committed updates.",
    )

    pdf_bytes = _make_pdf_bytes(
        "Unit 5: Query Optimization and B-Plus Tree Indexing enable fast range lookups in relational databases."
    )

    up = client.post(
        "/api/documents/upload",
        data={"subject_id": str(subject_id), "doc_category": "lecture_notes", "unit": "auto"},
        files=[
            ("files", ("dbms_notes.txt", txt_content, "text/plain")),
            ("files", ("sync_notes.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
            ("files", ("acid_slides.pptx", pptx_bytes, "application/vnd.openxmlformats-officedocument.presentationml.presentation")),
            ("files", ("indexing_guide.pdf", pdf_bytes, "application/pdf")),
        ],
        headers=headers_a,
    )
    assert up.status_code == 201, up.text
    uploaded_docs = up.json()
    assert len(uploaded_docs) == 4
    for d in uploaded_docs:
        assert d["status"] == "ready", f"{d['original_filename']} failed: {d['error_message']}"
        assert d["chunk_count"] >= 1

    # Verify chunk inspection
    doc_id = uploaded_docs[0]["id"]
    chunks_res = client.get(f"/api/documents/{doc_id}/chunks", headers=headers_a)
    assert chunks_res.status_code == 200
    assert len(chunks_res.json()) >= 1

    # Verify Bob is strictly isolated from Alice's documents and RAG search
    assert client.get(f"/api/documents/{doc_id}", headers=headers_b).status_code == 404
    bob_rag = client.post("/api/rag/search", json={"query": "Boyce-Codd Normal Form"}, headers=headers_b)
    assert bob_rag.status_code == 200
    assert bob_rag.json()["total_results"] == 0

    # 5. RAG Semantic Search for Alice
    rag_res = client.post(
        "/api/rag/search",
        json={"query": "What is BCNF and superkey?", "subject_id": subject_id, "top_k": 3},
        headers=headers_a,
    )
    assert rag_res.status_code == 200
    results = rag_res.json()["results"]
    assert len(results) >= 1
    assert "BCNF" in results[0]["content"] or "Normal" in results[0]["content"]

    # 6. Question Generation across multiple formats & Bloom levels
    q_res = client.post(
        "/api/questions/generate",
        json={
            "subject_id": subject_id,
            "scope": "topic",
            "topic": "ACID properties and normalization",
            "question_types": ["mcq", "short_answer", "conceptual", "application", "descriptive", "long_answer", "important"],
            "difficulty": "Mixed",
            "bloom_levels": ["Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"],
            "count": 7,
        },
        headers=headers_a,
    )
    assert q_res.status_code == 201, q_res.text
    qs = q_res.json()["questions"]
    assert len(qs) == 7
    assert {q["question_type"] for q in qs} == {
        "mcq", "short_answer", "conceptual", "application", "descriptive", "long_answer", "important"
    }
    assert all(len(q["sources"]) >= 1 for q in qs)

    # 7. Answer Evaluation (MCQ + Subjective)
    mcq_q = next(q for q in qs if q["question_type"] == "mcq")
    eval_mcq = client.post(
        "/api/attempts/evaluate",
        json={"question_id": mcq_q["id"], "student_answer": mcq_q["correct_answer"]},
        headers=headers_a,
    )
    assert eval_mcq.status_code == 200
    assert eval_mcq.json()["is_correct"] is True
    assert eval_mcq.json()["score_percent"] == 100.0

    open_q = next(q for q in qs if q["question_type"] == "short_answer")
    eval_open = client.post(
        "/api/attempts/evaluate",
        json={
            "question_id": open_q["id"],
            "student_answer": "Atomicity ensures all-or-nothing transactions, consistency maintains integrity, isolation keeps concurrent transactions separate, and durability saves committed data. BCNF requires every determinant to be a superkey.",
        },
        headers=headers_a,
    )
    assert eval_open.status_code == 200
    assert eval_open.json()["score_percent"] > 0

    # 8. Test / Question Paper Generation & Submission
    test_res = client.post(
        "/api/tests/generate",
        json={
            "title": "DBMS Unit Test",
            "subject_id": subject_id,
            "coverage": "syllabus",
            "difficulty": "Mixed",
            "bloom_levels": ["Remember", "Understand", "Apply"],
            "duration_minutes": 45,
            "include_answer_key": True,
            "sections": [
                {"name": "Section A", "question_type": "mcq", "count": 2, "marks_each": 1},
                {"name": "Section B", "question_type": "short_answer", "count": 2, "marks_each": 4},
            ],
        },
        headers=headers_a,
    )
    assert test_res.status_code == 201, test_res.text
    paper = test_res.json()
    assert paper["total_questions"] == 4
    assert paper["total_marks"] == 10.0

    submit_res = client.post(
        "/api/attempts/submit-test",
        json={
            "paper_id": paper["id"],
            "answers": [
                {"question_id": it["question"]["id"], "student_answer": it["question"]["correct_answer"]}
                for it in paper["items"]
            ],
        },
        headers=headers_a,
    )
    assert submit_res.status_code == 200, submit_res.text
    assert submit_res.json()["overall_percent"] >= 60.0

    # 9. Replace document & verify re-indexing
    rep_res = client.put(
        f"/api/documents/{doc_id}",
        data={"title": "DBMS Updated Notes"},
        files={"file": ("dbms_v2.txt", b"Unit 1: Updated DBMS\nIndexing uses B+ Trees for fast range queries and sequential leaf scans.", "text/plain")},
        headers=headers_a,
    )
    assert rep_res.status_code == 200, rep_res.text
    assert rep_res.json()["title"] == "DBMS Updated Notes"
    assert rep_res.json()["status"] == "ready"

    # 10. Dashboard aggregation
    dash = client.get("/api/dashboard", headers=headers_a)
    assert dash.status_code == 200
    stats = dash.json()["stats"]
    assert stats["total_subjects"] == 1
    assert stats["total_documents"] == 4
    assert stats["total_tests"] == 1
    assert stats["total_attempts"] >= 6

    # 11. Demo Login & Sample Pack
    demo = client.post("/api/auth/demo")
    assert demo.status_code == 200
    demo_headers = {"Authorization": f"Bearer {demo.json()['access_token']}"}
    demo_dash = client.get("/api/dashboard", headers=demo_headers)
    assert demo_dash.status_code == 200
    assert demo_dash.json()["stats"]["total_documents"] >= 4
