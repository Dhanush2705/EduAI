import random
import re
from typing import Any, List, Optional
from sqlalchemy.orm import Session

from services.ai_service import ai_service
from services.rag_service import retrieve_context, format_sources
from services.chunker import STOPWORDS

QUESTION_TYPE_LABELS = {
    "mcq": "Multiple Choice Question",
    "short_answer": "Short Answer Question",
    "long_answer": "Long Answer Question",
    "descriptive": "Descriptive Question",
    "conceptual": "Conceptual Question",
    "application": "Application-Based Question",
    "important": "Important Exam Question",
}

DEFAULT_MARKS = {
    "mcq": 1.0,
    "short_answer": 3.0,
    "conceptual": 4.0,
    "important": 5.0,
    "application": 6.0,
    "descriptive": 8.0,
    "long_answer": 10.0,
}

BLOOM_LEVELS = ["Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"]
DIFFICULTIES = ["Easy", "Medium", "Hard"]

BLOOM_VERBS = {
    "Remember": ("Define", "State", "List", "Identify"),
    "Understand": ("Explain", "Summarize", "Describe", "Differentiate"),
    "Apply": ("Apply", "Demonstrate", "Use", "Illustrate"),
    "Analyse": ("Analyse", "Compare and contrast", "Examine", "Break down"),
    "Evaluate": ("Evaluate", "Justify", "Critically assess", "Assess the trade-offs of"),
    "Create": ("Design", "Propose", "Formulate", "Develop a structured plan for"),
}


def generate_questions_from_rag(
    db: Session,
    user_id: int,
    subject_id: int,
    subject_name: str,
    scope: str = "subject",
    unit: Optional[str] = None,
    topic: Optional[str] = "",
    question_types: Optional[List[str]] = None,
    difficulty: str = "Mixed",
    bloom_levels: Optional[List[str]] = None,
    count: int = 5,
    document_ids: Optional[List[int]] = None,
    marks_override: Optional[float] = None,
) -> tuple[list[dict[str, Any]], str]:
    """
    Generates exam-oriented educational questions strictly grounded in the student's
    retrieved academic chunks. Uses LLM when API key is configured, otherwise runs
    a high-quality context-grounded local RAG generator.
    """
    q_types = [t for t in (question_types or ["mcq", "short_answer"]) if t in QUESTION_TYPE_LABELS]
    if not q_types:
        q_types = ["short_answer"]
    blooms = [b for b in (bloom_levels or ["Remember", "Understand", "Apply"]) if b in BLOOM_LEVELS]
    if not blooms:
        blooms = ["Understand"]

    chunks = retrieve_context(
        db=db,
        user_id=user_id,
        subject_id=subject_id,
        scope=scope,
        unit=unit,
        topic=topic,
        document_ids=document_ids,
        top_k=max(8, min(count * 2, 16)),
        min_score=0.04,
    )

    if not chunks:
        return [], "no-context"

    # Build assigned slots so types, difficulty, and Bloom levels match request precisely
    slots = []
    for i in range(count):
        assigned_type = q_types[i % len(q_types)]
        assigned_bloom = blooms[i % len(blooms)]
        assigned_diff = DIFFICULTIES[i % 3] if difficulty == "Mixed" else difficulty
        slots.append({
            "slot": i + 1,
            "question_type": assigned_type,
            "bloom_level": assigned_bloom,
            "difficulty": assigned_diff,
            "marks": float(marks_override) if marks_override is not None else DEFAULT_MARKS.get(assigned_type, 2.0),
        })

    # Try LLM generation first if configured
    if ai_service.get_mode() == "llm":
        llm_questions = _generate_with_llm(subject_name, scope, unit, topic, chunks, slots)
        if llm_questions:
            return llm_questions, f"llm:{ai_service.provider}"

    # Fallback: Context-grounded local RAG generator (reads actual sentences & facts from uploaded docs)
    local_questions = _generate_local_rag(subject_name, topic, chunks, slots)
    return local_questions, "local-rag"


def _generate_with_llm(
    subject_name: str,
    scope: str,
    unit: Optional[str],
    topic: Optional[str],
    chunks: list[dict[str, Any]],
    slots: list[dict[str, Any]],
) -> Optional[list[dict[str, Any]]]:
    context_blocks = []
    for idx, ch in enumerate(chunks[:12], start=1):
        context_blocks.append(
            f"[SOURCE {idx} | File: {ch['source_filename']} | Unit: {ch['unit']} | Page/Slide: {ch['page_number']} | Heading: {ch['section_heading']}]\n"
            f"{ch['content']}"
        )
    context_str = "\n\n".join(context_blocks)

    slot_desc = "\n".join(
        f"- Q{s['slot']}: type={s['question_type']} ({QUESTION_TYPE_LABELS[s['question_type']]}), "
        f"difficulty={s['difficulty']}, bloom_level={s['bloom_level']}, marks={s['marks']}"
        for s in slots
    )

    system_prompt = (
        "You are EduAI, an expert university examination paper setter. "
        "Generate strictly grounded academic questions derived ONLY from the provided retrieved source excerpts. "
        "Do NOT invent facts not supported by the excerpts. Cite source indices accurately."
    )
    prompt = f"""
Subject: {subject_name}
Scope: {scope} | Unit: {unit or 'All Units'} | Focus Topic: {topic or 'General coverage'}

Retrieved Academic Context:
{context_str}

Generate EXACTLY {len(slots)} exam-oriented questions matching these specifications:
{slot_desc}

Return a JSON array of objects, each with these exact keys:
- "slot": integer
- "question_type": string (one of mcq, short_answer, long_answer, descriptive, conceptual, application, important)
- "difficulty": string (Easy, Medium, Hard)
- "bloom_level": string (Remember, Understand, Apply, Analyse, Evaluate, Create)
- "marks": number
- "question_text": string
- "options": array of 4 strings (only for mcq; empty array [] for non-mcq)
- "correct_answer": string (for mcq: exact matching option text; for others: thorough model answer grounded in context)
- "explanation": string (concise explanation citing concepts from the context)
- "key_concepts": array of 3-6 key terms from the context
- "unit": string (unit from the cited source)
- "source_indices": array of integers (1-based SOURCE numbers used)
"""
    data = ai_service.generate_json(prompt, system_prompt=system_prompt, temperature=0.35)
    if not isinstance(data, list) or not data:
        return None

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(data[: len(slots)]):
        if not isinstance(item, dict) or not item.get("question_text"):
            continue
        slot = slots[idx]
        src_indices = item.get("source_indices") or [((idx) % len(chunks)) + 1]
        picked_chunks = [chunks[i - 1] for i in src_indices if isinstance(i, int) and 1 <= i <= len(chunks)]
        if not picked_chunks:
            picked_chunks = [chunks[idx % len(chunks)]]

        options = item.get("options") if slot["question_type"] == "mcq" else []
        if slot["question_type"] == "mcq" and (not isinstance(options, list) or len(options) < 2):
            continue

        results.append({
            "question_type": slot["question_type"],
            "difficulty": item.get("difficulty") or slot["difficulty"],
            "bloom_level": item.get("bloom_level") or slot["bloom_level"],
            "marks": float(item.get("marks") or slot["marks"]),
            "question_text": str(item["question_text"]).strip(),
            "options": [str(o).strip() for o in options],
            "correct_answer": str(item.get("correct_answer") or "").strip(),
            "explanation": str(item.get("explanation") or "").strip(),
            "key_concepts": [str(k).strip() for k in (item.get("key_concepts") or [])][:6],
            "unit": str(item.get("unit") or picked_chunks[0].get("unit") or "General"),
            "sources": format_sources(picked_chunks, max_sources=2),
        })
    return results if results else None


def _generate_local_rag(
    subject_name: str,
    topic: Optional[str],
    chunks: list[dict[str, Any]],
    slots: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Deterministic, context-grounded question generator that extracts genuine
    definitions, sentences, headings, and key concepts directly from the uploaded
    study material chunks.
    """
    # Harvest clean informational facts across all retrieved chunks for MCQ distractors
    concept_pool = _harvest_concepts(chunks)
    all_sentences = _harvest_sentences(chunks)

    questions: list[dict[str, Any]] = []
    used_sentences: set[str] = set()

    for idx, slot in enumerate(slots):
        ch = chunks[idx % len(chunks)]
        q_type = slot["question_type"]
        bloom = slot["bloom_level"]
        diff = slot["difficulty"]
        marks = slot["marks"]

        # Extract candidate sentences & concepts from this chunk
        ch_sentences = _extract_clean_sentences(ch["content"])
        fresh_sents = [s for s in ch_sentences if s not in used_sentences]
        focus_sent = fresh_sents[0] if fresh_sents else (ch_sentences[0] if ch_sentences else ch["content"][:220])
        used_sentences.add(focus_sent)

        # Pick supporting sentences for model answer
        supporting = fresh_sents[:3] if len(fresh_sents) >= 2 else ch_sentences[:3]
        model_answer = " ".join(supporting).strip() or ch["content"][:420].strip()

        # Identify best concept label for this chunk
        heading_clean = _clean_heading(ch.get("section_heading", ""))
        ch_keywords = [k for k in (ch.get("keywords") or []) if len(k) >= 3]
        main_concept = _extract_subject_term(focus_sent, ch_keywords, heading_clean, topic or subject_name)
        key_concepts = list(dict.fromkeys([main_concept.lower()] + ch_keywords))[:6]

        if q_type == "mcq":
            mcq = _build_mcq(focus_sent, main_concept, ch, concept_pool, all_sentences, idx)
            q_text = mcq["question_text"]
            options = mcq["options"]
            correct_answer = mcq["correct_answer"]
            explanation = (
                f"According to {ch['source_filename']} ({ch['unit']}, Page/Slide {ch['page_number']}): "
                f"{focus_sent}"
            )
        else:
            q_text = _build_open_question(
                q_type=q_type,
                bloom=bloom,
                difficulty=diff,
                concept=main_concept,
                heading=heading_clean,
                unit=ch.get("unit", "General"),
                focus_sent=focus_sent,
                keywords=ch_keywords,
            )
            options = []
            correct_answer = _build_structured_model_answer(q_type, main_concept, model_answer, ch_keywords, ch)
            explanation = (
                f"Grounded in {ch['source_filename']} ({ch['unit']}, Page/Slide {ch['page_number']}). "
                f"A strong answer should clearly address: {', '.join(key_concepts[:4])}."
            )

        questions.append({
            "question_type": q_type,
            "difficulty": diff,
            "bloom_level": bloom,
            "marks": marks,
            "question_text": q_text,
            "options": options,
            "correct_answer": correct_answer,
            "explanation": explanation,
            "key_concepts": key_concepts,
            "unit": ch.get("unit", "General"),
            "sources": format_sources([ch], max_sources=2),
        })

    return questions


def _build_mcq(
    focus_sent: str,
    main_concept: str,
    chunk: dict[str, Any],
    concept_pool: list[str],
    all_sentences: list[str],
    seed_idx: int,
) -> dict[str, Any]:
    rng = random.Random(f"{chunk.get('chunk_id', 0)}-{seed_idx}-{main_concept}")

    # Pattern 1: "X is/refers to/means Y" definition MCQ
    def_match = re.match(
        r"^([A-Z][A-Za-z0-9\s/()\-]{2,48}?)\s+(?:is|are|refers to|means|represents|defines)\s+(.{20,180})[.!?]?$",
        focus_sent.strip(),
    )
    if def_match:
        term = def_match.group(1).strip()
        definition = def_match.group(2).strip().rstrip(".")
        distractors = [
            d for d in concept_pool
            if d.lower() != term.lower() and d.lower() not in term.lower() and term.lower() not in d.lower()
        ]
        rng.shuffle(distractors)
        chosen = distractors[:3]
        while len(chosen) < 3:
            chosen.append(f"Secondary principle {len(chosen) + 1}")
        options = [term] + chosen
        rng.shuffle(options)
        return {
            "question_text": f"Based on the uploaded notes ({chunk.get('unit', 'General')}), which concept is described as: \"{definition}\"?",
            "options": options,
            "correct_answer": term,
        }

    # Pattern 2: Cloze / fill-in-the-blank MCQ from an authentic sentence
    term_candidates = [w for w in (chunk.get("keywords") or []) if re.search(rf"\b{re.escape(w)}\b", focus_sent, re.IGNORECASE)]
    if term_candidates:
        target = term_candidates[seed_idx % len(term_candidates)]
        blanked = re.sub(rf"\b{re.escape(target)}\b", "________", focus_sent, count=1, flags=re.IGNORECASE)
        if blanked != focus_sent and len(blanked) <= 280:
            correct = target.title() if target.islower() and len(target) > 4 else target.upper() if len(target) <= 4 else target
            distractors = [
                c for c in concept_pool
                if c.lower() != target.lower() and c.lower() not in focus_sent.lower()
            ]
            rng.shuffle(distractors)
            chosen = distractors[:3]
            while len(chosen) < 3:
                chosen.append(f"Unrelated term {len(chosen) + 1}")
            options = [correct] + chosen
            rng.shuffle(options)
            return {
                "question_text": f"Complete the following statement from your study material: {blanked}",
                "options": options,
                "correct_answer": correct,
            }

    # Pattern 3: Statement identification MCQ
    correct_stmt = focus_sent[:160].rstrip(".") + "."
    other_stmts = [
        f"It operates independently without relying on {main_concept} or related principles.",
        f"It eliminates all structural requirements discussed in {chunk.get('unit', 'this unit')}.",
        f"It is exclusively applicable outside the scope of {main_concept}.",
    ]
    options = [correct_stmt] + other_stmts
    rng.shuffle(options)
    return {
        "question_text": f"Which of the following statements accurately reflects your study material on {main_concept}?",
        "options": options,
        "correct_answer": correct_stmt,
    }


def _build_open_question(
    q_type: str,
    bloom: str,
    difficulty: str,
    concept: str,
    heading: str,
    unit: str,
    focus_sent: str,
    keywords: list[str],
) -> str:
    verb = BLOOM_VERBS.get(bloom, ("Explain",))[0]
    secondary = keywords[1].title() if len(keywords) > 1 and keywords[1].lower() != concept.lower() else ""
    ctx_ref = f" ({heading})" if heading and heading.lower() != concept.lower() and len(heading) < 60 else ""

    if q_type == "short_answer":
        return f"{verb} {concept}{ctx_ref} briefly as covered in {unit}."

    if q_type == "conceptual":
        if secondary:
            return f"{verb} the core relationship between {concept} and {secondary}. Why is this relationship fundamental in {unit}?"
        return f"{verb} the underlying principle behind {concept}{ctx_ref} and explain why it matters in practice."

    if q_type == "application":
        return (
            f"Consider a real-world scenario where {concept} is required. "
            f"{verb} how you would apply the concepts of {concept}{f' and {secondary}' if secondary else ''} "
            f"from {unit} to solve the problem effectively."
        )

    if q_type == "descriptive":
        pts = ", ".join(k.title() for k in keywords[:3]) if keywords else concept
        return f"Write a detailed descriptive note on {concept}{ctx_ref}, covering its key aspects such as {pts}."

    if q_type == "long_answer":
        pts = ", ".join(k.title() for k in keywords[:4]) if keywords else concept
        return (
            f"{verb} {concept}{ctx_ref} in comprehensive detail. Discuss its core principles, "
            f"working mechanism, advantages, limitations, and relevance to {pts} (as covered in {unit})."
        )

    if q_type == "important":
        if difficulty == "Hard":
            return f"[Important Exam Question] {verb} {concept}{ctx_ref} and justify its significance with suitable arguments or examples from {unit}."
        return f"[Important Exam Question] {verb} the key concepts and exam-critical points of {concept} covered in {unit}."

    return f"{verb} {concept} with reference to your uploaded academic material from {unit}."


def _build_structured_model_answer(
    q_type: str,
    concept: str,
    model_answer: str,
    keywords: list[str],
    chunk: dict[str, Any],
) -> str:
    if q_type == "short_answer":
        return model_answer[:360].strip()
    bullet_terms = ", ".join(keywords[:5]) if keywords else concept
    return (
        f"Key Concept: {concept}\n"
        f"Core Explanation (from {chunk.get('source_filename', 'notes')}, {chunk.get('unit', 'General')}): {model_answer}\n"
        f"Essential Points to Include: {bullet_terms}."
    )


def _extract_clean_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    out = []
    for p in parts:
        p = p.strip(" -•*\t")
        if 35 <= len(p) <= 320 and re.search(r"[a-zA-Z]{3,}", p):
            out.append(p)
    return out


def _harvest_sentences(chunks: list[dict[str, Any]]) -> list[str]:
    sents = []
    for ch in chunks:
        sents.extend(_extract_clean_sentences(ch["content"]))
    return sents


def _harvest_concepts(chunks: list[dict[str, Any]]) -> list[str]:
    seen = set()
    pool = []
    for ch in chunks:
        for kw in ch.get("keywords") or []:
            k = kw.strip()
            if len(k) >= 3 and k.lower() not in seen and k.lower() not in STOPWORDS:
                seen.add(k.lower())
                pool.append(k.upper() if len(k) <= 4 else k.title())
    return pool


def _clean_heading(heading: str) -> str:
    h = re.sub(r"^(?:unit|module|chapter|section)\s*[-–:]?\s*(?:[ivxlcdm]+|\d+)\s*[-–:.]?\s*", "", heading or "", flags=re.IGNORECASE)
    return h.strip(" #:-")[:80]


def _extract_subject_term(focus_sent: str, keywords: list[str], heading: str, fallback: str) -> str:
    def_match = re.match(r"^([A-Z][A-Za-z0-9\s/()\-]{2,36}?)\s+(?:is|are|refers to|means|represents)\b", focus_sent.strip())
    if def_match:
        candidate = def_match.group(1).strip()
        if len(candidate.split()) <= 5:
            return candidate
    if heading and 3 <= len(heading) <= 42 and heading.lower() != "general":
        return heading
    if keywords:
        k = keywords[0]
        return k.upper() if len(k) <= 4 else k.title()
    return fallback
