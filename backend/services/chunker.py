import re
from collections import Counter
from typing import Any
from config import settings

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "are", "from", "was", "were", "have",
    "has", "had", "not", "but", "what", "all", "can", "when", "will", "more", "which",
    "their", "into", "than", "then", "also", "been", "such", "only", "used", "using",
    "use", "uses", "between", "each", "other", "about", "there", "they", "them", "its",
    "may", "should", "would", "could", "being", "where", "how", "why", "who", "does",
    "did", "one", "two", "three", "first", "second", "both", "any", "some", "most",
    "very", "over", "under", "after", "before", "while", "during", "through", "these",
    "those", "our", "your", "you", "it", "is", "in", "on", "at", "to", "of", "by", "as",
    "an", "or", "if", "be", "we", "no", "so", "do", "up", "out", "per", "via", "etc",
}


def extract_keywords(text: str, top_n: int = 8) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9_+-]{2,}", text.lower())
    filtered = [w for w in words if w not in STOPWORDS and not w.isdigit()]
    if not filtered:
        return []
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(top_n)]


def chunk_segments(
    segments: list[dict[str, Any]],
    default_unit: str = "General",
    doc_category: str = "study_material",
    source_filename: str = "",
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict[str, Any]]:
    """
    Context-aware chunking:
    - Respects page/slide/section boundaries where reasonable
    - Preserves detected unit headers (or falls back to student-assigned unit)
    - Uses paragraph-first splitting with overlapping sliding window
    """
    max_len = chunk_size or settings.CHUNK_SIZE
    ovlp = overlap or settings.CHUNK_OVERLAP
    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for seg in segments:
        raw_text = (seg.get("text") or "").strip()
        if not raw_text:
            continue

        unit = default_unit if (default_unit and default_unit.lower() != "auto") else (seg.get("detected_unit") or "General")
        if default_unit and default_unit.lower() == "general" and seg.get("detected_unit"):
            unit = seg["detected_unit"]

        heading = (seg.get("heading") or "").strip()[:180]
        page_num = int(seg.get("page_number") or 1)

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw_text) if p.strip()]
        buffer = ""

        def flush(text_val: str):
            nonlocal chunk_index
            cleaned = text_val.strip()
            if len(cleaned) < 20:
                return
            chunks.append({
                "chunk_index": chunk_index,
                "content": cleaned,
                "unit": unit,
                "section_heading": heading,
                "page_number": page_num,
                "doc_category": doc_category,
                "source_filename": source_filename,
                "token_count": max(1, len(cleaned.split())),
                "keywords": extract_keywords(cleaned, top_n=8),
            })
            chunk_index += 1

        for para in paragraphs:
            if len(para) > max_len:
                # Flush existing buffer first
                if buffer:
                    flush(buffer)
                    buffer = ""
                # Sentence-aware split for long paragraphs
                sentences = re.split(r"(?<=[.!?])\s+", para)
                sub = ""
                for sent in sentences:
                    if len(sub) + len(sent) + 1 <= max_len:
                        sub = (sub + " " + sent).strip()
                    else:
                        if sub:
                            flush(sub)
                            tail = sub[-ovlp:] if len(sub) > ovlp else sub
                            tail_start = tail.find(" ")
                            if tail_start != -1 and tail_start < len(tail) - 20:
                                tail = tail[tail_start + 1:]
                            sub = (tail + " " + sent).strip()
                        else:
                            # Single massive sentence: hard slice with overlap
                            step = max(200, max_len - ovlp)
                            for i in range(0, len(sent), step):
                                flush(sent[i : i + max_len])
                            sub = ""
                if sub:
                    buffer = sub
            elif len(buffer) + len(para) + 2 <= max_len:
                buffer = (buffer + "\n\n" + para).strip()
            else:
                flush(buffer)
                tail = buffer[-ovlp:] if len(buffer) > ovlp else ""
                if tail:
                    space_idx = tail.find(" ")
                    if space_idx != -1 and space_idx < len(tail) - 20:
                        tail = tail[space_idx + 1:]
                    buffer = (tail + "\n\n" + para).strip() if len(tail) + len(para) + 2 <= max_len * 1.2 else para
                else:
                    buffer = para

        if buffer:
            flush(buffer)

    return chunks
