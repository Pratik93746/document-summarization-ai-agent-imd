# Technical Workflow & Architecture Guide

This document explains the complete internal workflow of **Doc Assistant** so any team member can understand, debug, or extend the codebase.

---

## 1. End-to-End Request Lifecycle

### Stage A — Document Upload (`app.py` → `agent.py` → `extract.py`)

1. User drops a `.pdf`, `.ppt`, or `.pptx` file in Gradio (`app.py:on_upload`).
2. `DocAgent.load(path, progress=...)` runs in a background thread so the UI progress bar updates smoothly:
   - **Extraction (`extract.py:extract_document`)**:
     - `.pdf`: `PyMuPDF` (`fitz`) reads each page (`_pdf_units`). If a page has `< 20` characters, it attempts OCR via `page.get_textpage_ocr(full=True)`.
     - `.pptx`: `python-pptx` extracts slide titles, text frames, grouped shapes, tables (`cell1 | cell2`), and speaker notes (`_pptx_units`).
     - `.ppt`: Converted to `.pptx` via headless LibreOffice (`soffice --headless --convert-to pptx`), then parsed as `.pptx`.
   - **Cleaning & Chunking (`extract.py:chunk_units`)**:
     - `clean_text()` removes soft hyphens, de-hyphenates line-break words, and normalizes whitespace.
     - `split_sentences()` splits text into sentences.
     - Sentences are packed into `Chunk(text, label, number, chunk_id)` objects of up to **250 words** with **2-sentence overlap**, never crossing page/slide boundaries. Every chunk retains its `citation` (e.g., `"Slide 4"` or `"Page 2"`).
3. **Indexing (`retriever.py:HybridRetriever.build_index`)**:
   - Builds an in-memory **Okapi BM25** index (`BM25Index`) over all chunk texts.
   - Encodes chunks in batches of 32 using `BAAI/bge-base-en-v1.5` (L2-normalized embeddings for cosine similarity via dot product).
4. **Return `doc` state dictionary**:
   ```python
   {
       "path": str,
       "hash": str,           # SHA-1 of file bytes (used for summary caching)
       "full_text": str,
       "chunks": list[Chunk],
       "retriever": HybridRetriever,
       "titles": list[tuple[int, str]],
       "label": "Page" | "Slide",
       "units": int,          # total pages or slides
       "words": int,
       "summary": dict | None
   }
   ```
5. Immediately calls `agent.start_summary(doc)` to begin summarizing in the background while the user inspects the UI.

---

### Stage B — Document Summarization (`agent.py` → `summarize.py` → `ui.py`)

Summaries are streamed section-by-section via `DocAgent.summarize_iter(doc)` and cached on disk at `~/.cache/doc-assistant/summaries/v4-<file_hash>-<model>.json`.

1. **Key Points (`summarize.py:key_points`)**:
   - Extracts candidate sentences (6–60 words) across all chunks, filtering out raw pipe-separated table rows and equation-only fragments (`_is_table_or_noise`).
   - Scores sentences with **TextRank** (`textrank_scores` over a TF-IDF cosine similarity graph) and selects top `N` diverse sentences (cosine similarity `< 0.6` between chosen points), keeping document order and citations.
2. **Section Grouping (`summarize.py:group_sections`)**:
   - Groups consecutive pages (max 3) or slides (max 4) up to `target_words` so each section has enough context without overflowing the model window.
3. **Structured Topic Generation (`summarize.py:Summarizer._structured_sections`)**:
   - **LLM Engine (`LocalLLM` using `Qwen2.5-0.5B-Instruct` or `1.5B-Instruct`)**:
     - Prompts the model in batches of 4 sections (`SECTION_PROMPT`) to output:
       - `Topic:` 3–7 word title
       - `Summary:` 2–4 plain-English bullet points
       - `Examples:` 1–2 concrete examples, numbers, or formulas (if present)
     - `parse_structured_section()` strips stray markdown/LaTeX (`_clean_markdown_math`), filters hallucinations via `clean_bullets()` (requiring bigram & content-word support in the source text), and falls back to clean TextRank sentences if needed.
   - **Fallback Engine (`facebook/bart-large-cnn`)**:
     - Used automatically if the LLM cannot be loaded; uses beam search (`num_beams=4`, `length_penalty=1.5`).
4. **Overview (`summarize.py:Summarizer._overview`)**:
   - Synthesizes all section topics and summaries into a 3–5 sentence plain-prose overview (`trim_to_sentence`).
5. **Rendering (`ui.py:summary_html`)**:
   - Displays **Overview** → **Topics & breakdown** (each with Slide/Page range, Topic title, Summary bullets, and an **Examples & key details** callout) → **Key points** (with highlighted citations) → collapsible **Slide/Page outline**.

---

### Stage C — Question Answering (`app.py` → `agent.py` → `retriever.py` + `qa.py`)

When the user submits one or more questions (one per line) in the **Ask questions** tab:

1. **Summary Intent Shortcut (`agent.py:SUMMARY_INTENT`)**:
   - Queries like *"summarize"*, *"what is this document about?"*, or *"main points"* return the structured document summary directly.
2. **Hybrid Retrieval (`retriever.py:HybridRetriever.retrieve`)**:
   - **BM25** returns top-30 keyword matches (case-insensitive).
   - **Dense Search** embeds the query with the BGE query prefix (`"Represent this sentence for searching relevant passages: "`) and computes cosine similarity against all chunk embeddings, returning top-30.
   - **Reciprocal Rank Fusion (`reciprocal_rank_fusion`)** merges both rankings (`1 / (60 + rank + 1)`).
   - **Cross-Encoder Reranking**: `cross-encoder/ms-marco-MiniLM-L-12-v2` scores `(query, passage)` pairs for the top-30 fused candidates and returns the **top 4** passages (`k=4`).
3. **Extractive QA (`qa.py:QASystem.answer`)**:
   - **Case Alignment (`align_query_case`)**: Matches lowercase query words against the retrieved passage's casing (e.g., `"glove"` → `"GloVe"`) so cased transformers (`deberta-v3-base-squad2`) tokenize acronyms and proper nouns identically.
   - **Short Keyword Wrapping (`format_qa_query`)**: Bare 1–4 word queries without question words (e.g., `"glove"`) are wrapped as `"What is GloVe?"` so SQuAD v2 models treat them as valid questions.
   - **Score Fusion & Multi-Span Voting (`best_candidate` + `pick_best`)**: Extracts top-5 spans per passage, weights each span's score by softmax over the reranker scores, and sums scores for identical normalized answers appearing across multiple chunks.
   - **Keyword Fallback (`keyword_fallback`)**: If extractive QA abstains on a term that genuinely appears in the retrieved chunks, returns the best matching sentence containing the query terms.
4. **Out-of-Context Guard & RAG Answer (`agent.py:DocAgent.ask`)**:
   - **Pre-check (`_has_grounding`)**: If extractive QA found nothing AND the query's content words do not appear in the retrieved passages, immediately returns `found=False` (*"Not in this document."*).
   - **RAG Generation (`_ask_rag`)**: Calls `LocalLLM` (`Qwen2.5`) with the top-4 retrieved `[Slide N]` / `[Page N]` excerpts to produce an organized ChatGPT/Gemini-style answer (direct answer + bullets + examples + citations).
   - **Post-check (`support(reply, src_words) >= 0.4`)**: Verifies that at least 40% of the LLM reply's content words exist in the retrieved passages. If the LLM answered from outside pretraining knowledge, the reply is discarded and the system falls back to `qa_res` (or `"Not in this document."`).

---

## 2. Evaluation & Model Selection (`evaluate.py`)

`evaluate.py` benchmarks each component and runs a 6-step ablation study on held-out SQuAD v2 articles:

1. **QA Models**: `distilbert-base-cased-distilled-squad`, `deepset/roberta-base-squad2`, `deepset/deberta-v3-base-squad2`, `deepset/deberta-v3-large-squad2`, and any locally fine-tuned `./models/qa`.
2. **Retrievers**: `minilm (v1 original)`, `bm25`, `bge-base dense`, `hybrid`, and `hybrid+rerank` (Recall@1 & Recall@3).
3. **End-to-End Improvement Study**: Measures whole-agent EM/F1 across 6 incremental steps, tuning the abstention threshold on a separate validation split.
4. **Summarization**: Compares `lead-3`, `textrank`, `facebook/bart-large-cnn`, and `./models/summarizer` on CNN/DailyMail test (ROUGE-1/2/L).

Outputs:
- `results.json` — full metrics rendered in the UI's **Accuracy** tab.
- `models/best.json` — automatically read by `qa.py` and `summarize.py` at startup.

---

## 3. Caching & State

- **Model weights**: Cached by Hugging Face in `~/.cache/huggingface/`.
- **Summaries**: Cached in `~/.cache/doc-assistant/summaries/` using `SUMMARY_VERSION` + SHA-1 file hash + model name. Increment `SUMMARY_VERSION` in `summarize.py` whenever the summary schema or prompt changes.
- **Session state**: Gradio `gr.State` holds the active `doc` dict per browser session; models are loaded once into `DocAgent` and shared across sessions.
