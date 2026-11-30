"""
extract.py — Text extraction and chunking for PDF, PPTX and PPT files.

* PDF  → PyMuPDF, one unit per page (OCR fallback for scanned pages when
          Tesseract is installed).
* PPTX → python-pptx, one unit per slide: titles, text boxes, grouped
          shapes, tables and speaker notes.
* PPT  → converted to PPTX with LibreOffice (``soffice``), then as above.

Chunks are sentence-aware, never cross a page/slide boundary, and keep the
page/slide number so every answer can cite where it came from.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # older PyMuPDF
    import fitz
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


@dataclass
class Chunk:
    text: str
    label: str      # "Page" or "Slide"
    number: int     # 1-based page / slide number
    chunk_id: int

    @property
    def citation(self) -> str:
        return f"{self.label} {self.number}"


# --------------------------------------------------------------------- PDF
def _pdf_units(path: str, progress=None) -> list[tuple[str, int, str]]:
    units = []
    with fitz.open(path) as doc:
        total = doc.page_count
        for i, page in enumerate(doc, 1):
            text = page.get_text("text")
            if len(text.strip()) < 20:  # probably a scanned page → try OCR
                try:
                    text = page.get_textpage_ocr(full=True).extractText()
                except Exception:
                    pass  # Tesseract not installed; keep whatever we have
            units.append(("Page", i, text))
            if progress:
                progress(i, total)
    return units


# -------------------------------------------------------------------- PPTX
def _shape_texts(shape) -> list[str]:
    out = []
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for s in shape.shapes:
            out.extend(_shape_texts(s))
        return out
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        for p in shape.text_frame.paragraphs:
            t = "".join(r.text for r in p.runs).strip() or p.text.strip()
            if t:
                out.append(t)
    if getattr(shape, "has_table", False) and shape.has_table:
        rows = [[c.text.strip() for c in row.cells] for row in shape.table.rows]
        rows = [r for r in rows if any(r)]
        if len(rows) >= 2 and all(rows[0]):
            headers = rows[0]
            for r in rows[1:]:
                pairs = [f"{h}: {v}" for h, v in zip(headers, r) if v]
                if pairs:
                    out.append(", ".join(pairs))
        else:
            for r in rows:
                cells = [c for c in r if c]
                if cells:
                    out.append(" | ".join(cells))
    return out


def _end_sentence(t: str) -> str:
    """Slide bullets rarely end with punctuation; add it so sentences split."""
    return t if t[-1:] in ".!?:;" else t + "."


def _pptx_units(path: str, titles: list | None = None, progress=None) -> list[tuple[str, int, str]]:
    """One unit per slide. If `titles` is a list, (slide number, title) pairs are appended to it.
    `progress(i, total)` is called after each slide."""
    prs = Presentation(path)
    units = []
    total = len(prs.slides)
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            texts.extend(_shape_texts(shape))
        if titles is not None:
            t = slide.shapes.title.text.strip() if slide.shapes.title is not None else ""
            t = t or (texts[0] if texts else "")
            if t:
                titles.append((i, re.sub(r"\s+", " ", t)[:120]))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                texts.append(notes)
        units.append(("Slide", i, " ".join(_end_sentence(t) for t in texts)))
        if progress:
            progress(i, total)
    return units


def _ppt_to_pptx(path: str) -> str:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    mac_soffice = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    if not soffice and os.path.exists(mac_soffice):
        soffice = mac_soffice
    if not soffice:
        raise ValueError(
            "Old .ppt files need LibreOffice to convert them. Install it "
            "(brew install --cask libreoffice) or save the file as .pptx."
        )
    out_dir = tempfile.mkdtemp()
    subprocess.run([soffice, "--headless", "--convert-to", "pptx", "--outdir", out_dir, path],
                   check=True, capture_output=True, timeout=180)
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".pptx")
    if not os.path.exists(out):
        raise ValueError("LibreOffice could not convert this .ppt file.")
    return out


# ---------------------------------------------------------------- chunking
def clean_text(text: str) -> str:
    text = text.replace("­", "")                      # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)           # de-hyphenate line breaks
    text = re.sub(r"\s+", " ", text)
    return text.strip()


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9•\-])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(clean_text(text)) if s.strip()]


def chunk_units(units, max_words: int = 250, overlap_sentences: int = 2) -> list[Chunk]:
    """Pack sentences into chunks of ≤ max_words, per page/slide.

    Wider windows (250 words, 2-sentence overlap) give the QA reader more
    surrounding context, which measurably improves answer extraction.
    """
    chunks: list[Chunk] = []
    for label, number, text in units:
        sents = split_sentences(text)
        # very long "sentences" (tables, run-on PDF text) get hard-split
        pieces = []
        for s in sents:
            w = s.split()
            pieces.extend(" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words))
        cur: list[str] = []
        for s in pieces:
            if cur and len(" ".join(cur + [s]).split()) > max_words:
                chunks.append(Chunk(" ".join(cur), label, number, len(chunks)))
                cur = cur[-overlap_sentences:] if overlap_sentences else []
                if cur and len(" ".join(cur + [s]).split()) > max_words:
                    cur = []
            cur.append(s)
        if cur:
            chunks.append(Chunk(" ".join(cur), label, number, len(chunks)))
    return chunks


# ---------------------------------------------------------------- public API
def extract_units(path: str, titles: list | None = None, progress=None) -> list[tuple[str, int, str]]:
    """progress(i, total) is called after each page/slide is read."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _pdf_units(path, progress)
    if ext == ".pptx":
        return _pptx_units(path, titles, progress)
    if ext == ".ppt":
        return _pptx_units(_ppt_to_pptx(path), titles, progress)
    raise ValueError(f"Unsupported file type '{ext}'. Upload a PDF, PPT or PPTX.")


def extract_document(path: str, max_words: int = 250, progress=None):
    """Returns (full cleaned text, chunks with page/slide numbers, [(slide number, title)]).
    progress(i, total) is called after each page/slide is read."""
    titles: list = []
    units = extract_units(path, titles, progress)
    full_text = "\n\n".join(clean_text(t) for _, _, t in units if t.strip())
    return full_text, chunk_units(units, max_words=max_words), titles


def extract_and_chunk(path: str, max_words: int = 250) -> tuple[str, list[Chunk]]:
    """Returns (full cleaned text, list of Chunk with page/slide numbers)."""
    full_text, chunks, _ = extract_document(path, max_words)
    return full_text, chunks


if __name__ == "__main__":
    import sys

    full, chunks = extract_and_chunk(sys.argv[1])
    print(f"{len(full)} chars → {len(chunks)} chunks")
    for c in chunks[:5]:
        print(f"[{c.citation}] {c.text[:200]}")
