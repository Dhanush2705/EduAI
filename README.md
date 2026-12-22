# EduAI — AI-Powered Personalised Student Exam Preparation Platform

> Transform your own syllabus, lecture notes, PDF textbooks, presentations, and past papers into exam-ready questions, structured tests, and semantic answer evaluations — powered by **Retrieval-Augmented Generation (RAG)**, **LLMs**, and **Bloom's Taxonomy**.

---

## 1. Architecture Overview

EduAI is a full-stack educational AI application refactored completely from the legacy InterviewAI prototype.

- **Frontend (`frontend/`)**: React 19, Vite, Lucide Icons, custom responsive scholarly design system (`index.css`), printable question papers, upload progress indicators, interactive timed exam mode.
- **Backend (`backend/`)**: FastAPI, SQLAlchemy ORM (SQLite by default, PostgreSQL-ready via `DATABASE_URL`), JWT authentication with `scrypt` password hashing, strict per-user data isolation.
- **Document Processing Pipeline**: Multi-format extraction preserving page/slide numbers, headings, tables, and auto-detected units:
  - **PDF** (`pypdf`)
  - **DOCX** (`python-docx`)
  - **PPTX** (`python-pptx`)
  - **TXT / MD**
- **Hybrid RAG Engine**:
  - Structure-aware overlapping chunking with unit & section metadata
  - Pluggable embeddings: OpenAI `text-embedding-3-small`, Gemini `text-embedding-004`, or built-in offline dense hybrid vectors (`local-hybrid-384`)
  - Persistent SQLite vector store with exact **NumPy cosine similarity + BM25 lexical fusion**
  - Metadata filtering (`subject_id`, `unit`, `doc_category`, `document_ids`) & expandable source citations
- **AI Generation & Evaluation**:
  - Supports **OpenAI (`gpt-4o-mini`)**, **Google Gemini (`gemini-2.5-flash`)**, and an automatic **local RAG extractive fallback** when no API key is configured.

---

## 2. Core Modules

1. **Study Library (Document Upload & Management)**: Subject/unit CRUD, drag-and-drop multi-file upload with progress bars, category tagging (Syllabus, Study Material, Lecture Notes, Textbook, Reference, Previous Paper, Assignment), chunk inspector, file replacement, deletion, and one-click sample academic pack (DBMS & OS).
2. **RAG Semantic Search Explorer**: Interactive search console showing ranked retrieved chunks, hybrid/vector/BM25 match scores, unit/page attribution, and pipeline stats.
3. **AI Question Generator**: Generate grounded questions by **Subject**, **Specific Unit**, **Complete Syllabus**, or **Custom Topic** across **7 formats** (MCQ, Short Answer, Long Answer, Descriptive, Conceptual, Application-Based, Important Exam), **4 difficulty levels** (Easy, Medium, Hard, Mixed), and **6 Bloom's Taxonomy levels** (Remember, Understand, Apply, Analyse, Evaluate, Create).
4. **Intelligent Test Builder**: Build structured multi-section question papers with custom marks allocation, duration, instructions, toggleable answer keys, print-ready exam layout, and interactive timed attempts.
5. **Answer Evaluation & Analytics**: Exact grading for MCQs + context-grounded semantic rubric evaluation for subjective answers (marks awarded, semantic match, completeness, clarity, missing concepts, strengths, improvements, model answers) plus Bloom/difficulty performance history.
6. **Student Dashboard**: Welcome banner, KPIs, subject overview cards, recent documents, recent tests, activity feed, quick shortcuts, and performance charts.

---

## 3. Running Locally

### Prerequisites
- Python 3.10+
- Node.js 18+

### Step 1: Configure Environment (Optional LLM Keys)
Copy `.env.example` to `.env` and optionally add `GEMINI_API_KEY` or `OPENAI_API_KEY`. Without a key, EduAI runs out-of-the-box in **Local RAG Mode**.

### Step 2: Start Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
python main.py
```
Backend API: `http://127.0.0.1:8000` (Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`)

### Step 3: Start Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Frontend App: `http://localhost:5173`

> Tip: Click **"Try Demo Student"** on the Sign In screen to immediately explore EduAI pre-loaded with sample DBMS & Operating Systems syllabus and lecture notes.

---

## 4. Key API Endpoints

| Area | Endpoint |
| --- | --- |
| Health | `GET /api/health` |
| Auth | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/demo`, `GET /api/auth/me` |
| Dashboard | `GET /api/dashboard` |
| Subjects | `GET/POST /api/subjects`, `PUT/DELETE /api/subjects/{id}` |
| Documents | `GET /api/documents`, `POST /api/documents/upload`, `GET /api/documents/{id}/chunks`, `PUT/DELETE /api/documents/{id}`, `POST /api/documents/sample` |
| RAG | `POST /api/rag/search`, `GET /api/rag/stats` |
| Questions | `POST /api/questions/generate`, `GET /api/questions`, `DELETE /api/questions/{id}` |
| Tests | `POST /api/tests/generate`, `GET /api/tests`, `GET/DELETE /api/tests/{id}` |
| Evaluation | `POST /api/attempts/evaluate`, `POST /api/attempts/submit-test`, `GET /api/attempts` |

---

## 5. Automated Testing

```bash
cd backend
pytest -v
```
