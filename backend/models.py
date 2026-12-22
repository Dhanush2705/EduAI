from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    JSON,
    Index,
)
from sqlalchemy.orm import relationship
from database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(180), unique=True, index=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    institution = Column(String(180), default="")
    program = Column(String(120), default="")
    semester = Column(String(60), default="")
    is_demo = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)

    subjects = relationship("Subject", back_populates="user", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="user", cascade="all, delete-orphan")
    questions = relationship("GeneratedQuestion", back_populates="user", cascade="all, delete-orphan")
    papers = relationship("QuestionPaper", back_populates="user", cascade="all, delete-orphan")
    attempts = relationship("StudentAttempt", back_populates="user", cascade="all, delete-orphan")
    activities = relationship("ActivityLog", back_populates="user", cascade="all, delete-orphan")


class Subject(Base):
    __tablename__ = "subjects"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(160), nullable=False)
    code = Column(String(40), default="")
    description = Column(Text, default="")
    color = Column(String(24), default="#4f46e5")
    created_at = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="subjects")
    documents = relationship("Document", back_populates="subject", cascade="all, delete-orphan")
    questions = relationship("GeneratedQuestion", back_populates="subject")
    papers = relationship("QuestionPaper", back_populates="subject")


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(220), nullable=False)
    original_filename = Column(String(255), nullable=False)
    stored_path = Column(String(500), nullable=False)
    file_type = Column(String(20), nullable=False)  # pdf, docx, pptx, txt, md
    doc_category = Column(String(50), default="study_material")
    # syllabus, study_material, lecture_notes, textbook, reference, previous_paper, assignment
    unit = Column(String(80), default="General", index=True)
    file_size = Column(Integer, default=0)
    page_count = Column(Integer, default=0)
    word_count = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
    extracted_units = Column(JSON, default=list)
    summary = Column(Text, default="")
    embedding_provider = Column(String(60), default="local-hybrid")
    status = Column(String(30), default="ready")  # processing, ready, error
    error_message = Column(Text, default="")
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    user = relationship("User", back_populates="documents")
    subject = relationship("Subject", back_populates="documents")
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.id", ondelete="CASCADE"), nullable=False, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    unit = Column(String(80), default="General", index=True)
    section_heading = Column(String(200), default="")
    page_number = Column(Integer, default=1)
    doc_category = Column(String(50), default="study_material")
    source_filename = Column(String(255), default="")
    token_count = Column(Integer, default=0)
    embedding_provider = Column(String(60), default="local-hybrid")
    embedding_dim = Column(Integer, default=384)
    embedding_json = Column(JSON, nullable=False)
    keywords = Column(JSON, default=list)
    created_at = Column(DateTime, default=utcnow)

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("ix_chunk_user_subject_unit", "user_id", "subject_id", "unit"),
    )


class GeneratedQuestion(Base):
    __tablename__ = "generated_questions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.id", ondelete="SET NULL"), nullable=True, index=True)
    subject_name = Column(String(160), default="")
    unit = Column(String(80), default="All Units")
    scope = Column(String(40), default="subject")  # subject, unit, syllabus, topic
    topic_query = Column(String(255), default="")
    question_type = Column(String(50), nullable=False)
    # mcq, short_answer, long_answer, descriptive, conceptual, application, important
    difficulty = Column(String(20), default="Medium")  # Easy, Medium, Hard
    bloom_level = Column(String(30), default="Understand")
    # Remember, Understand, Apply, Analyse, Evaluate, Create
    question_text = Column(Text, nullable=False)
    options = Column(JSON, default=list)  # For MCQ
    correct_answer = Column(Text, default="")
    explanation = Column(Text, default="")
    marks = Column(Float, default=2.0)
    key_concepts = Column(JSON, default=list)
    sources = Column(JSON, default=list)  # [{document_id, filename, unit, page_number, section, score, snippet}]
    generation_mode = Column(String(40), default="local-rag")
    created_at = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="questions")
    subject = relationship("Subject", back_populates="questions")
    attempts = relationship("StudentAttempt", back_populates="question", cascade="all, delete-orphan")


class QuestionPaper(Base):
    __tablename__ = "question_papers"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.id", ondelete="SET NULL"), nullable=True, index=True)
    title = Column(String(220), nullable=False)
    subject_name = Column(String(160), default="")
    coverage = Column(String(120), default="Complete Syllabus")
    unit = Column(String(80), default="All Units")
    difficulty = Column(String(30), default="Mixed")
    bloom_levels = Column(JSON, default=list)
    duration_minutes = Column(Integer, default=60)
    total_marks = Column(Float, default=0.0)
    total_questions = Column(Integer, default=0)
    instructions = Column(JSON, default=list)
    sections = Column(JSON, default=list)
    include_answer_key = Column(Boolean, default=True)
    generation_mode = Column(String(40), default="local-rag")
    created_at = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="papers")
    subject = relationship("Subject", back_populates="papers")
    items = relationship("QuestionPaperItem", back_populates="paper", cascade="all, delete-orphan", order_by="QuestionPaperItem.order_index")
    attempts = relationship("StudentAttempt", back_populates="paper")


class QuestionPaperItem(Base):
    __tablename__ = "question_paper_items"

    id = Column(Integer, primary_key=True, index=True)
    paper_id = Column(Integer, ForeignKey("question_papers.id", ondelete="CASCADE"), nullable=False, index=True)
    question_id = Column(Integer, ForeignKey("generated_questions.id", ondelete="CASCADE"), nullable=False)
    order_index = Column(Integer, nullable=False)
    section_name = Column(String(100), default="Section A")
    marks = Column(Float, default=2.0)

    paper = relationship("QuestionPaper", back_populates="items")
    question = relationship("GeneratedQuestion")


class StudentAttempt(Base):
    __tablename__ = "student_attempts"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.id", ondelete="SET NULL"), nullable=True, index=True)
    paper_id = Column(Integer, ForeignKey("question_papers.id", ondelete="SET NULL"), nullable=True, index=True)
    question_id = Column(Integer, ForeignKey("generated_questions.id", ondelete="CASCADE"), nullable=False, index=True)
    student_answer = Column(Text, default="")
    is_correct = Column(Boolean, nullable=True)  # Primarily for MCQs
    marks_awarded = Column(Float, default=0.0)
    max_marks = Column(Float, default=2.0)
    score_percent = Column(Float, default=0.0)
    semantic_score = Column(Float, default=0.0)
    completeness_score = Column(Float, default=0.0)
    clarity_score = Column(Float, default=0.0)
    strengths = Column(JSON, default=list)
    missing_concepts = Column(JSON, default=list)
    improvements = Column(JSON, default=list)
    explanation = Column(Text, default="")
    reference_answer = Column(Text, default="")
    sources = Column(JSON, default=list)
    evaluation_mode = Column(String(40), default="local-rag")
    created_at = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="attempts")
    paper = relationship("QuestionPaper", back_populates="attempts")
    question = relationship("GeneratedQuestion", back_populates="attempts")


class ActivityLog(Base):
    __tablename__ = "activity_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    action_type = Column(String(50), nullable=False)  # upload, generate_questions, generate_test, evaluate, subject
    title = Column(String(220), nullable=False)
    detail = Column(Text, default="")
    subject_id = Column(Integer, ForeignKey("subjects.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="activities")
