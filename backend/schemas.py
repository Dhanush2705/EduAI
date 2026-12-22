from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, EmailStr, Field


# ---------- Auth ----------
class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)
    institution: Optional[str] = ""
    program: Optional[str] = ""
    semester: Optional[str] = ""


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: int
    full_name: str
    email: str
    institution: str = ""
    program: str = ""
    semester: str = ""
    is_demo: bool = False
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------- Subjects ----------
class SubjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    code: Optional[str] = ""
    description: Optional[str] = ""
    color: Optional[str] = "#4f46e5"


class SubjectUpdate(BaseModel):
    name: Optional[str] = None
    code: Optional[str] = None
    description: Optional[str] = None
    color: Optional[str] = None


class SubjectOut(BaseModel):
    id: int
    name: str
    code: str = ""
    description: str = ""
    color: str = "#4f46e5"
    document_count: int = 0
    chunk_count: int = 0
    question_count: int = 0
    test_count: int = 0
    units: List[str] = []
    created_at: Optional[datetime] = None


# ---------- Documents ----------
class DocumentOut(BaseModel):
    id: int
    subject_id: int
    subject_name: str = ""
    title: str
    original_filename: str
    file_type: str
    doc_category: str
    unit: str
    file_size: int
    page_count: int
    word_count: int
    chunk_count: int
    extracted_units: List[str] = []
    summary: str = ""
    embedding_provider: str = "local-hybrid"
    status: str
    error_message: str = ""
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ChunkOut(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    content: str
    unit: str
    section_heading: str
    page_number: int
    doc_category: str
    source_filename: str
    token_count: int
    embedding_provider: str
    embedding_dim: int
    keywords: List[str] = []


# ---------- RAG ----------
class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    subject_id: Optional[int] = None
    unit: Optional[str] = None
    doc_category: Optional[str] = None
    document_ids: Optional[List[int]] = None
    top_k: int = Field(default=6, ge=1, le=20)
    min_score: float = Field(default=0.05, ge=0.0, le=1.0)


# ---------- Questions ----------
class GenerateQuestionsRequest(BaseModel):
    subject_id: int
    scope: str = Field(default="subject")  # subject, unit, syllabus, topic
    unit: Optional[str] = None
    topic: Optional[str] = ""
    question_types: List[str] = Field(default_factory=lambda: ["mcq", "short_answer"])
    # mcq, short_answer, long_answer, descriptive, conceptual, application, important
    difficulty: str = Field(default="Mixed")  # Easy, Medium, Hard, Mixed
    bloom_levels: List[str] = Field(default_factory=lambda: ["Remember", "Understand", "Apply"])
    # Remember, Understand, Apply, Analyse, Evaluate, Create
    count: int = Field(default=5, ge=1, le=25)
    document_ids: Optional[List[int]] = None


# ---------- Tests / Question Papers ----------
class TestSectionConfig(BaseModel):
    name: str
    question_type: str  # mcq, short_answer, long_answer, descriptive, conceptual, application, important
    count: int = Field(ge=1, le=25)
    marks_each: float = Field(gt=0, le=50)
    bloom_level: Optional[str] = None


class GenerateTestRequest(BaseModel):
    title: Optional[str] = ""
    subject_id: int
    coverage: str = Field(default="syllabus")  # syllabus, unit, topic, subject
    unit: Optional[str] = None
    topic: Optional[str] = ""
    difficulty: str = Field(default="Mixed")
    bloom_levels: List[str] = Field(default_factory=lambda: ["Remember", "Understand", "Apply", "Analyse"])
    duration_minutes: int = Field(default=60, ge=5, le=240)
    include_answer_key: bool = True
    sections: List[TestSectionConfig]


# ---------- Answer Evaluation ----------
class EvaluateSingleRequest(BaseModel):
    question_id: int
    student_answer: str = ""
    paper_id: Optional[int] = None


class TestAnswerItem(BaseModel):
    question_id: int
    student_answer: str = ""


class SubmitTestRequest(BaseModel):
    paper_id: int
    answers: List[TestAnswerItem]
