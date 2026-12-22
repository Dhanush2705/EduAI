import re
from pathlib import Path
from typing import Any


UNIT_PATTERN = re.compile(
    r"^(?:unit|module|chapter|section)\s*[-–:]?\s*([ivxlcdm]+|\d+)(?:\s*[-–:.]\s*(.+))?$",
    re.IGNORECASE,
)

ROMAN_MAP = {
    "I": "1", "II": "2", "III": "3", "IV": "4", "V": "5",
    "VI": "6", "VII": "7", "VIII": "8", "IX": "9", "X": "10",
}


def normalize_unit_label(raw_num: str) -> str:
    upper = raw_num.upper().strip()
    num = ROMAN_MAP.get(upper, upper)
    return f"Unit {num}"


def clean_text(text: str) -> str:
    if not text:
        return ""
    # Normalize line endings and remove null/control characters
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive spaces while preserving paragraph breaks
    lines = []
    for line in text.split("\n"):
        cleaned = re.sub(r"[ \t]+", " ", line).strip()
        lines.append(cleaned)
    text = "\n".join(lines)
    # Remove more than 2 consecutive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_document_segments(file_path: str | Path, file_type: str) -> dict[str, Any]:
    """
    Extracts structured segments from academic documents:
    PDF, DOCX, PPTX, TXT, MD.
    Each segment preserves page_number (or slide number), section_heading, and detected unit.
    """
    path = Path(file_path)
    ext = file_type.lower().lstrip(".")
    segments: list[dict[str, Any]] = []
    page_count = 0

    if ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        page_count = len(reader.pages)
        for idx, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception:
                raw = ""
            cleaned = clean_text(raw)
            if cleaned:
                segments.append({
                    "page_number": idx,
                    "heading": _first_heading(cleaned),
                    "text": cleaned,
                })

    elif ext == "docx":
        from docx import Document as DocxDocument
        doc = DocxDocument(str(path))
        current_lines: list[str] = []
        current_heading = ""
        section_num = 1

        for para in doc.paragraphs:
            txt = clean_text(para.text)
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            is_heading = "heading" in style_name or "title" in style_name or bool(UNIT_PATTERN.match(txt))
            if is_heading and current_lines:
                segments.append({
                    "page_number": section_num,
                    "heading": current_heading,
                    "text": "\n".join(current_lines),
                })
                section_num += 1
                current_lines = [txt]
                current_heading = txt[:160]
            else:
                if is_heading and not current_heading:
                    current_heading = txt[:160]
                current_lines.append(txt)

        # Also extract tables (important for syllabus copies!)
        for table in doc.tables:
            rows_text = []
            for row in table.rows:
                cells = [clean_text(c.text).replace("\n", " ") for c in row.cells]
                line = " | ".join(c for c in cells if c)
                if line:
                    rows_text.append(line)
            if rows_text:
                current_lines.append("\n".join(rows_text))

        if current_lines:
            segments.append({
                "page_number": section_num,
                "heading": current_heading,
                "text": "\n".join(current_lines),
            })
        page_count = max(1, len(segments))

    elif ext == "pptx":
        from pptx import Presentation
        prs = Presentation(str(path))
        page_count = len(prs.slides)
        for idx, slide in enumerate(prs.slides, start=1):
            parts = []
            slide_title = ""
            if slide.shapes.title and slide.shapes.title.text:
                slide_title = clean_text(slide.shapes.title.text)
                parts.append(slide_title)
            for shape in slide.shapes:
                if shape.has_text_frame:
                    t = clean_text(shape.text_frame.text)
                    if t and t != slide_title:
                        parts.append(t)
                elif shape.has_table:
                    for row in shape.table.rows:
                        cells = [clean_text(c.text).replace("\n", " ") for c in row.cells]
                        line = " | ".join(c for c in cells if c)
                        if line:
                            parts.append(line)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                note = clean_text(slide.notes_slide.notes_text_frame.text)
                if note:
                    parts.append(f"Speaker Notes: {note}")
            joined = clean_text("\n".join(parts))
            if joined:
                segments.append({
                    "page_number": idx,
                    "heading": slide_title[:160] or f"Slide {idx}",
                    "text": joined,
                })

    else:  # txt, md
        raw_bytes = path.read_bytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1", errors="ignore")
        cleaned = clean_text(text)
        # Split on markdown or unit headings if present
        blocks = re.split(r"(?m)(?=^(?:#{1,3}\s+|(?:unit|module|chapter)\s*[-–:]?\s*(?:[ivxlcdm]+|\d+)))", cleaned)
        blocks = [b.strip() for b in blocks if b.strip()]
        if not blocks and cleaned:
            blocks = [cleaned]
        for idx, blk in enumerate(blocks, start=1):
            segments.append({
                "page_number": idx,
                "heading": _first_heading(blk),
                "text": blk,
            })
        page_count = max(1, len(segments))

    # Post-process: detect unit labels across segments
    detected_units: list[str] = []
    running_unit = ""
    for seg in segments:
        found = _detect_unit_in_text(seg["heading"] + "\n" + seg["text"][:400])
        if found:
            running_unit = found
            if found not in detected_units:
                detected_units.append(found)
        seg["detected_unit"] = running_unit

    full_text = "\n\n".join(s["text"] for s in segments)
    word_count = len(full_text.split()) if full_text else 0
    summary = _build_summary(full_text)

    return {
        "segments": segments,
        "full_text": full_text,
        "page_count": page_count,
        "word_count": word_count,
        "detected_units": detected_units,
        "summary": summary,
    }


def _first_heading(text: str) -> str:
    for line in text.split("\n"):
        stripped = line.strip().lstrip("#").strip()
        if 3 <= len(stripped) <= 140:
            return stripped
    return ""


def _detect_unit_in_text(text: str) -> str:
    for line in text.split("\n"):
        clean = line.strip().lstrip("#* ").rstrip(":-* ")
        match = UNIT_PATTERN.match(clean)
        if match:
            return normalize_unit_label(match.group(1))
        inline = re.search(r"\b(?:unit|module)\s*[-–:]?\s*([ivxlcdm]{1,4}|\d{1,2})\b", clean, re.IGNORECASE)
        if inline and len(clean) < 120:
            return normalize_unit_label(inline.group(1))
    return ""


def _build_summary(full_text: str, max_chars: int = 320) -> str:
    if not full_text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", full_text.replace("\n", " "))
    picked = []
    total = 0
    for s in sentences:
        s = s.strip()
        if len(s) < 25:
            continue
        if total + len(s) > max_chars and picked:
            break
        picked.append(s)
        total += len(s) + 1
    result = " ".join(picked).strip()
    if not result:
        result = full_text[:max_chars].strip()
    if len(result) > max_chars:
        result = result[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return result
