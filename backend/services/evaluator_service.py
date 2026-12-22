import re
from typing import Any
import numpy as np
from sqlalchemy.orm import Session

from models import GeneratedQuestion
from services.ai_service import ai_service
from services.embedding_service import embedding_service, _simple_stem
from services.chunker import STOPWORDS
from services.vector_store import vector_store
from services.rag_service import format_sources


def evaluate_student_answer(
    db: Session,
    user_id: int,
    question: GeneratedQuestion,
    student_answer: str,
    max_marks: float | None = None,
) -> dict[str, Any]:
    """
    Context-grounded Answer Evaluation:
    - Exact grading + conceptual explanation for MCQs
    - Semantic RAG-grounded evaluation (cosine similarity + concept coverage + LLM rubric when available)
      for subjective/open-ended questions
    """
    max_m = float(max_marks if max_marks is not None else question.marks or 2.0)
    ans = (student_answer or "").strip()

    # Retrieve supporting academic context for this question
    retrieved_chunks = vector_store.search(
        db=db,
        user_id=user_id,
        query=question.question_text + " " + " ".join(question.key_concepts or []),
        subject_id=question.subject_id,
        top_k=4,
        min_score=0.04,
    )
    sources = question.sources if question.sources else format_sources(retrieved_chunks, max_sources=2)

    if not ans:
        return {
            "is_correct": False if question.question_type == "mcq" else None,
            "marks_awarded": 0.0,
            "max_marks": max_m,
            "score_percent": 0.0,
            "semantic_score": 0.0,
            "completeness_score": 0.0,
            "clarity_score": 0.0,
            "strengths": [],
            "missing_concepts": (question.key_concepts or [])[:5],
            "improvements": ["No answer was submitted. Review the referenced study material and attempt a structured answer."],
            "explanation": question.explanation or "Refer to your uploaded academic notes to construct the answer.",
            "reference_answer": question.correct_answer,
            "sources": sources,
            "evaluation_mode": "local-rag",
        }

    # ---------- MCQ Grading ----------
    if question.question_type == "mcq":
        correct = (question.correct_answer or "").strip()
        is_correct = ans.lower() == correct.lower() or ans.lower().startswith(correct.lower() + " ")
        # Also support option letter matching (e.g., "A")
        if not is_correct and question.options and len(ans) == 1 and ans.upper() in "ABCD":
            idx = ord(ans.upper()) - ord("A")
            if 0 <= idx < len(question.options):
                is_correct = question.options[idx].strip().lower() == correct.lower()

        awarded = max_m if is_correct else 0.0
        return {
            "is_correct": is_correct,
            "marks_awarded": round(awarded, 2),
            "max_marks": max_m,
            "score_percent": 100.0 if is_correct else 0.0,
            "semantic_score": 100.0 if is_correct else 0.0,
            "completeness_score": 100.0 if is_correct else 0.0,
            "clarity_score": 100.0 if is_correct else 50.0,
            "strengths": ["Correct option selected!"] if is_correct else [],
            "missing_concepts": [] if is_correct else [correct],
            "improvements": [] if is_correct else [f"Review the concept behind '{correct}' in your uploaded notes."],
            "explanation": question.explanation or f"The correct answer is: {correct}",
            "reference_answer": correct,
            "sources": sources,
            "evaluation_mode": "exact-mcq",
        }

    # ---------- Subjective LLM Evaluation (if configured) ----------
    if ai_service.get_mode() == "llm":
        llm_eval = _evaluate_with_llm(question, ans, max_m, retrieved_chunks, sources)
        if llm_eval:
            return llm_eval

    # ---------- Subjective Local Semantic Evaluation ----------
    return _evaluate_local_semantic(question, ans, max_m, retrieved_chunks, sources)


def _evaluate_with_llm(
    question: GeneratedQuestion,
    student_answer: str,
    max_marks: float,
    chunks: list[dict[str, Any]],
    sources: list[dict[str, Any]],
) -> dict[str, Any] | None:
    context_text = "\n\n".join(
        f"[{c['source_filename']} | {c['unit']} | Page {c['page_number']}]\n{c['content']}"
        for c in chunks[:4]
    ) or question.correct_answer

    system_prompt = (
        "You are EduAI, a fair, constructive university examiner. "
        "Evaluate the student's answer semantically against the retrieved academic context. "
        "Reward conceptual understanding even when phrasing differs from the textbook."
    )
    prompt = f"""
Question ({question.question_type}, {question.difficulty}, Bloom: {question.bloom_level}, Max Marks: {max_marks}):
{question.question_text}

Retrieved Academic Context:
{context_text}

Reference Answer:
{question.correct_answer}

Key Concepts: {', '.join(question.key_concepts or [])}

Student Answer:
{student_answer}

Return a JSON object with:
- "marks_awarded": number between 0 and {max_marks}
- "semantic_score": number 0-100
- "completeness_score": number 0-100
- "clarity_score": number 0-100
- "strengths": array of concise strings
- "missing_concepts": array of concise strings naming concepts omitted or inaccurate
- "improvements": array of actionable study suggestions
- "explanation": concise evaluation summary explaining the marks awarded
"""
    data = ai_service.generate_json(prompt, system_prompt=system_prompt, temperature=0.2)
    if not isinstance(data, dict) or "marks_awarded" not in data:
        return None

    awarded = max(0.0, min(float(data.get("marks_awarded", 0)), max_marks))
    pct = round((awarded / max_marks) * 100, 1) if max_marks > 0 else 0.0
    return {
        "is_correct": pct >= 60.0,
        "marks_awarded": round(awarded, 2),
        "max_marks": max_marks,
        "score_percent": pct,
        "semantic_score": round(float(data.get("semantic_score", pct)), 1),
        "completeness_score": round(float(data.get("completeness_score", pct)), 1),
        "clarity_score": round(float(data.get("clarity_score", 75)), 1),
        "strengths": [str(s) for s in data.get("strengths", [])][:4],
        "missing_concepts": [str(m) for m in data.get("missing_concepts", [])][:6],
        "improvements": [str(i) for i in data.get("improvements", [])][:4],
        "explanation": str(data.get("explanation", "")),
        "reference_answer": question.correct_answer,
        "sources": sources,
        "evaluation_mode": f"llm:{ai_service.provider}",
    }


def _evaluate_local_semantic(
    question: GeneratedQuestion,
    student_answer: str,
    max_marks: float,
    chunks: list[dict[str, Any]],
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Context-based semantic evaluation without requiring an external LLM:
    1. Embedding cosine similarity against retrieved RAG context + reference answer
    2. Stemmed key-concept coverage analysis
    3. Length/structure completeness calibrated by question type & marks
    """
    ref_parts = [question.correct_answer or ""] + [c["content"] for c in chunks[:2]]
    reference_blob = "\n".join(p for p in ref_parts if p).strip() or question.question_text

    # 1. Semantic embedding similarity
    vecs, _, _ = embedding_service.embed_texts([student_answer, reference_blob])
    v_ans = np.array(vecs[0], dtype=np.float32)
    v_ref = np.array(vecs[1], dtype=np.float32)
    denom = float(np.linalg.norm(v_ans) * np.linalg.norm(v_ref))
    cos_sim = float(np.dot(v_ans, v_ref) / denom) if denom > 1e-8 else 0.0
    cos_sim = max(0.0, min(1.0, cos_sim))
    # Map cosine similarity to realistic academic scale (0.15..0.72 -> 25..98)
    semantic_score = min(100.0, max(10.0, (cos_sim / 0.62) * 95.0))

    # 2. Concept coverage (stemmed matching, not brittle exact substring only)
    ans_tokens = set(_simple_stem(t) for t in re.findall(r"[a-z0-9_+-]{2,}", student_answer.lower()) if t not in STOPWORDS)
    key_concepts = [k for k in (question.key_concepts or []) if k and len(k) >= 3]
    if not key_concepts:
        ref_words = [_simple_stem(t) for t in re.findall(r"[a-z0-9_+-]{4,}", reference_blob.lower()) if t not in STOPWORDS]
        key_concepts = list(dict.fromkeys(ref_words))[:6]

    matched_concepts = []
    missing_concepts = []
    for kc in key_concepts:
        kc_stems = [_simple_stem(t) for t in re.findall(r"[a-z0-9_+-]{2,}", kc.lower()) if t not in STOPWORDS]
        if kc_stems and any(st in ans_tokens for st in kc_stems):
            matched_concepts.append(kc)
        else:
            missing_concepts.append(kc)

    concept_ratio = len(matched_concepts) / max(len(key_concepts), 1)

    # 3. Completeness calibrated to expected depth
    word_count = len(student_answer.split())
    expected_words = {
        "short_answer": 25,
        "conceptual": 45,
        "important": 55,
        "application": 65,
        "descriptive": 85,
        "long_answer": 110,
    }.get(question.question_type, 40)
    length_ratio = min(1.0, word_count / expected_words)
    completeness_score = round((0.6 * length_ratio + 0.4 * concept_ratio) * 100, 1)

    # 4. Clarity heuristic (sentence structure + formatting)
    sentences = [s for s in re.split(r"[.!?]+", student_answer) if len(s.strip()) > 6]
    clarity_score = 65.0
    if len(sentences) >= 2:
        clarity_score += 18.0
    if word_count >= 15:
        clarity_score += 10.0
    if any(ch in student_answer for ch in ("\n", "-", "1.", "2.", "•", ":")):
        clarity_score += 7.0
    clarity_score = min(98.0, clarity_score)

    # Weighted overall score
    overall_pct = round(0.45 * semantic_score + 0.35 * (concept_ratio * 100) + 0.20 * completeness_score, 1)
    # Prevent high score for ultra-short irrelevant answers
    if word_count < 5:
        overall_pct = min(overall_pct, 25.0)
    overall_pct = max(0.0, min(100.0, overall_pct))

    # Round marks to nearest 0.5
    raw_marks = (overall_pct / 100.0) * max_marks
    awarded = round(raw_marks * 2) / 2
    awarded = max(0.0, min(max_marks, awarded))

    strengths = []
    improvements = []
    if semantic_score >= 68:
        strengths.append("Strong semantic alignment with the retrieved academic study material.")
    elif semantic_score >= 45:
        strengths.append("Addresses the core direction of the question using relevant terminology.")
    if matched_concepts:
        strengths.append(f"Correctly incorporated key concepts: {', '.join(matched_concepts[:4])}.")
    if completeness_score >= 75:
        strengths.append("Well-developed response length suitable for the marks allocated.")

    if missing_concepts:
        improvements.append(f"Incorporate these missing concepts from your notes: {', '.join(missing_concepts[:4])}.")
    if word_count < expected_words * 0.7:
        improvements.append(f"Expand your explanation to roughly {expected_words}+ words with examples for full marks.")
    if semantic_score < 55:
        improvements.append("Re-read the cited document excerpt and explain the definition and working mechanism more accurately.")

    if not strengths:
        strengths.append("Attempted the question with a submitted response.")
    if not improvements:
        improvements.append("Strong answer! Adding a brief real-world example or diagram outline can earn top marks.")

    explanation = (
        f"Evaluated semantically against your uploaded academic context "
        f"(Semantic match: {round(semantic_score)}%, Concept coverage: {len(matched_concepts)}/{len(key_concepts)}). "
        f"Awarded {awarded:g}/{max_marks:g} marks."
    )

    return {
        "is_correct": overall_pct >= 60.0,
        "marks_awarded": awarded,
        "max_marks": max_marks,
        "score_percent": overall_pct,
        "semantic_score": round(semantic_score, 1),
        "completeness_score": round(completeness_score, 1),
        "clarity_score": round(clarity_score, 1),
        "strengths": strengths,
        "missing_concepts": missing_concepts[:6],
        "improvements": improvements,
        "explanation": explanation,
        "reference_answer": question.correct_answer,
        "sources": sources,
        "evaluation_mode": "local-rag-semantic",
    }
