from typing import Any, List, Optional
from sqlalchemy.orm import Session

from models import GeneratedQuestion, QuestionPaper, QuestionPaperItem
from schemas import TestSectionConfig
from services.question_generator import generate_questions_from_rag, QUESTION_TYPE_LABELS


def generate_question_paper(
    db: Session,
    user_id: int,
    subject_id: int,
    subject_name: str,
    title: str,
    coverage: str,
    unit: Optional[str],
    topic: Optional[str],
    difficulty: str,
    bloom_levels: List[str],
    duration_minutes: int,
    include_answer_key: bool,
    sections: List[TestSectionConfig],
) -> Optional[QuestionPaper]:
    """
    Generates a structured, exam-ready Question Paper with sections,
    individual marks, total marks, instructions, optional answer key,
    and RAG source citations.
    """
    all_generated_items: list[tuple[str, float, GeneratedQuestion]] = []
    section_summaries: list[dict[str, Any]] = []
    modes_used: set[str] = set()
    total_marks = 0.0

    for sec in sections:
        sec_blooms = [sec.bloom_level] if sec.bloom_level else bloom_levels
        q_dicts, mode = generate_questions_from_rag(
            db=db,
            user_id=user_id,
            subject_id=subject_id,
            subject_name=subject_name,
            scope=coverage,
            unit=unit,
            topic=topic,
            question_types=[sec.question_type],
            difficulty=difficulty,
            bloom_levels=sec_blooms,
            count=sec.count,
            marks_override=sec.marks_each,
        )
        if not q_dicts:
            continue

        modes_used.add(mode)
        sec_total = 0.0
        for qd in q_dicts:
            q_model = GeneratedQuestion(
                user_id=user_id,
                subject_id=subject_id,
                subject_name=subject_name,
                unit=qd.get("unit") or unit or "All Units",
                scope=coverage,
                topic_query=topic or "",
                question_type=qd["question_type"],
                difficulty=qd["difficulty"],
                bloom_level=qd["bloom_level"],
                question_text=qd["question_text"],
                options=qd.get("options") or [],
                correct_answer=qd.get("correct_answer") or "",
                explanation=qd.get("explanation") or "",
                marks=float(sec.marks_each),
                key_concepts=qd.get("key_concepts") or [],
                sources=qd.get("sources") or [],
                generation_mode=mode,
            )
            db.add(q_model)
            db.flush()
            all_generated_items.append((sec.name, float(sec.marks_each), q_model))
            sec_total += float(sec.marks_each)

        section_summaries.append({
            "name": sec.name,
            "question_type": sec.question_type,
            "label": QUESTION_TYPE_LABELS.get(sec.question_type, sec.question_type),
            "count": len(q_dicts),
            "marks_each": float(sec.marks_each),
            "section_total": sec_total,
        })
        total_marks += sec_total

    if not all_generated_items:
        return None

    coverage_label = (
        f"Unit: {unit}" if coverage == "unit" and unit
        else f"Topic: {topic}" if coverage == "topic" and topic
        else "Complete Syllabus" if coverage == "syllabus"
        else f"Subject: {subject_name}"
    )
    paper_title = (title or "").strip() or f"{subject_name} — {coverage_label} Examination"

    instructions = [
        f"Total Duration: {duration_minutes} minutes.",
        f"Maximum Marks: {total_marks:g} marks across {len(section_summaries)} section(s).",
        "All questions are derived from your uploaded academic study materials.",
        "Read each question carefully and answer precisely with key concepts and examples.",
    ]

    mode_str = next(iter(modes_used)) if len(modes_used) == 1 else "hybrid-rag"

    paper = QuestionPaper(
        user_id=user_id,
        subject_id=subject_id,
        title=paper_title,
        subject_name=subject_name,
        coverage=coverage_label,
        unit=unit or "All Units",
        difficulty=difficulty,
        bloom_levels=bloom_levels,
        duration_minutes=duration_minutes,
        total_marks=total_marks,
        total_questions=len(all_generated_items),
        instructions=instructions,
        sections=section_summaries,
        include_answer_key=include_answer_key,
        generation_mode=mode_str,
    )
    db.add(paper)
    db.flush()

    for idx, (sec_name, marks, q_model) in enumerate(all_generated_items, start=1):
        db.add(
            QuestionPaperItem(
                paper_id=paper.id,
                question_id=q_model.id,
                order_index=idx,
                section_name=sec_name,
                marks=marks,
            )
        )

    db.commit()
    db.refresh(paper)
    return paper
