from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import chardet
import pypdf
import docx


def extract_text_from_upload(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(content)
    if suffix in {".docx"}:
        return _extract_docx(content)
    if suffix in {".txt", ".md"}:
        return _extract_text(content)
    return f"Unsupported file type: {suffix}"


# ------------------------------------------------------------------
# Extractors
# ------------------------------------------------------------------

def _extract_pdf(content: bytes) -> str:
    try:
        reader = pypdf.PdfReader(BytesIO(content))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text)
        if not pages:
            return "PDF contained no extractable text (may be scanned/image-only)."
        return _clean("\n\n".join(pages))
    except Exception as exc:
        return f"PDF extraction failed: {exc}"


def _extract_docx(content: bytes) -> str:
    try:
        doc = docx.Document(BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # also pull text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paragraphs.append(cell.text)
        if not paragraphs:
            return "DOCX contained no extractable text."
        return _clean("\n".join(paragraphs))
    except Exception as exc:
        return f"DOCX extraction failed: {exc}"


def _extract_text(content: bytes) -> str:
    # detect encoding so non-UTF-8 Indian legal docs decode correctly
    detected = chardet.detect(content)
    encoding = detected.get("encoding") or "utf-8"
    try:
        return _clean(content.decode(encoding, errors="replace"))
    except Exception:
        return _clean(content.decode("utf-8", errors="replace"))


# ------------------------------------------------------------------
# Text cleaning
# ------------------------------------------------------------------

def _clean(text: str) -> str:
    # normalize unicode hyphens / dashes
    text = text.replace("–", "-").replace("—", "-")
    # collapse multiple blank lines to one
    text = re.sub(r"\n{3,}", "\n\n", text)
    # remove lines that are pure whitespace or garbage (< 3 printable chars)
    lines = [ln for ln in text.splitlines() if len(ln.strip()) >= 3 or ln.strip() == ""]
    # collapse runs of spaces within lines
    lines = [re.sub(r" {2,}", " ", ln) for ln in lines]
    return "\n".join(lines).strip()
