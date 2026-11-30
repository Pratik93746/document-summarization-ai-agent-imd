# Project Report: Document Summarization with AI Agent (IMD)

## 1. Abstract

Modern knowledge workers, students, and researchers routinely navigate dense multi-page reports and lengthy slide presentations. While cloud-hosted conversational assistants can summarize and answer questions over uploaded files, they introduce recurring financial costs, require persistent internet access, and expose sensitive or proprietary documents to third-party servers. This project presents **Document Summarization with AI Agent (Doc Assistant)**, a self-contained, locally executed document intelligence system capable of ingesting PDF, PPT, and PPTX files, synthesizing structured topic-wise summaries, and answering user queries strictly from document evidence with verifiable page or slide citations. Built on open-weight transformer models, hybrid sparse-dense retrieval, and multi-stage grounding safeguards, the system operates entirely offline without external API keys.

---

## 2. Introduction and Problem Statement

### 2.1 Background
Organizations and academic teams frequently distribute technical findings across slide decks and PDF documents. Extracting key takeaways or locating specific quantitative facts within a 30-slide presentation or a 50-page report is time-consuming when performed manually. Existing cloud AI tools address this gap but present three practical barriers:
1. **Data Privacy and Compliance**: Uploading internal reports or unpublished research to external APIs violates confidentiality policies in many institutions.
2. **Cost and Connectivity Constraints**: API-based inference incurs per-token billing and fails in air-gapped or low-connectivity environments.
3. **Unstructured or Hallucinated Outputs**: Naive summarization pipelines often dump raw table fragments or mathematical notation verbatim, while small language models tend to answer out-of-scope questions using parametric pretraining memory rather than admitting that a topic is absent from the file.

### 2.2 Objectives
The primary objectives of this system are:
- To build an **end-to-end local pipeline** supporting `.pdf`, `.ppt`, and `.pptx` documents on consumer hardware (CPU, Apple Silicon MPS, or CUDA GPU).
- To generate **organized, human-readable summaries** grouped into clear **Topic → Summary → Examples** blocks alongside cited key takeaways and document outlines.
- To deliver **high-precision question answering** that handles exact keyword lookups, case-sensitive acronyms (e.g., matching `"glove"` to `"GloVe"`), multi-turn follow-up questions, and reliable abstention on out-of-context queries.
- To provide **auxiliary study and productivity tools**, including exact phrase search, interactive flashcard quiz generation, and one-click Markdown export.

---

## 3. System Architecture

The application follows a modular five-layer architecture orchestrated by `DocAgent` (`agent.py`):

1. **Ingestion and Normalization Layer (`extract.py`)**: Parses raw document structures into sentence-bounded chunks tagged with source citations (`Page N` or `Slide N`).
2. **Hybrid Indexing and Retrieval Layer (`retriever.py`)**: Combines lexical keyword matching (Okapi BM25) with dense semantic embeddings and cross-encoder reranking.
3. **Structured Summarization Layer (`summarize.py`)**: Produces section-level topic breakdowns, prose overviews, and TextRank-selected key points with disk caching.
4. **Grounded Question-Answering Layer (`qa.py` + `agent.py`)**: Fuses extractive span prediction with local Retrieval-Augmented Generation (RAG) and dual-stage faithfulness checks.
5. **Presentation Layer (`app.py`, `ui.py`, `progress_ui.py`)**: A responsive Gradio web interface featuring real-time progress tracking, tabbed views, and export utilities.

```
[PDF / PPT / PPTX]
       │
       ▼
extract.py ──► Page/Slide Units ──► 250-word Sentence-Aware Chunks
       │
       ├──► retriever.py (BM25 + BGE-base + RRF + 12-layer Cross-Encoder)
       │         │
       │         ▼
       │    qa.py + agent.py (DeBERTa-v3 Extractive QA + Qwen2.5 Grounded RAG)
       │
       └──► summarize.py (Topic/Summary/Examples + TextRank Key Points + Cache)
```

---

## 4. Methodology and Implementation Details

### 4.1 Document Extraction and Header-Aware Chunking
Different document formats store text in distinct internal hierarchies:
- **PDF Files**: Parsed page-by-page using PyMuPDF (`fitz`). If a page yields fewer than 20 characters (indicating a scanned image), the extractor invokes Tesseract OCR via `get_textpage_ocr` when available.
- **PPTX Files**: Parsed slide-by-slide using `python-pptx`, recursively traversing text frames, grouped shapes, speaker notes, and data tables. For multi-row tables with headers, each row is formatted into natural key-value sentences (e.g., `Model: GloVe, Score: 91%`) rather than raw pipe-delimited strings, enabling downstream language models to interpret tabular metrics accurately.
- **Legacy PPT Files**: Converted on the fly to `.pptx` using headless LibreOffice (`soffice --headless --convert-to pptx`) prior to parsing.

Extracted text is cleaned (removing soft hyphens and line-break hyphenation) and segmented into sentences. Chunks are packed up to **250 words** with a **2-sentence overlap** and strictly respect page/slide boundaries so every chunk maps to a single authoritative citation.

### 4.2 Hybrid Retrieval Pipeline
Relying solely on dense vector search can miss exact acronyms or rare identifiers, whereas pure keyword search fails on paraphrased queries. To overcome both limitations, `HybridRetriever` executes a four-step pipeline:
1. **Lexical Search**: An in-memory Okapi BM25 index (`k1=1.5, b=0.75`) retrieves the top 30 keyword candidates.
2. **Dense Semantic Search**: Passages are encoded in batches using `BAAI/bge-base-en-v1.5` (110M parameters, L2-normalized), and queries are embedded with the BGE retrieval prefix to fetch the top 30 semantic candidates.
3. **Reciprocal Rank Fusion (RRF)**: Lexical and dense rankings are combined via `1 / (60 + rank + 1)` to produce a unified candidate pool.
4. **Cross-Encoder Reranking**: `cross-encoder/ms-marco-MiniLM-L-12-v2` jointly scores each `(query, passage)` pair across the top 30 fused candidates and selects the highest-scoring passages (`k=4` for RAG, `k=3` for extractive evaluation).

### 4.3 Structured Summarization
To prevent unorganized text walls and raw slide noise, summarization operates in stages:
- **Section Grouping**: Consecutive pages (at most 3) or slides (at most 4) are grouped into balanced sections.
- **Prompted Structuring**: A local instruction-tuned model (`Qwen/Qwen2.5-0.5B-Instruct` on machines with ≤12 GB RAM, or `Qwen/Qwen2.5-1.5B-Instruct` on higher-memory systems) processes sections in batches to emit a **Topic** title, plain-English **Summary** bullets, and **Examples** (formulas, metrics, or case illustrations). If the local LLM cannot be loaded, the system falls back to `facebook/bart-large-cnn` using beam search (`num_beams=4`, `length_penalty=1.5`).
- **Noise Filtering & Faithfulness Verification**: Table-row artifacts and stray LaTeX delimiters are stripped. Generated bullets are validated against the source section using stem-level word overlap and bigram support checks; unsupported statements are discarded and replaced with TextRank-extracted sentences from the source text.
- **Persistent Caching**: Completed summaries are cached on disk using a versioned SHA-1 file hash so re-uploading an unchanged document loads instantaneously.

### 4.4 Grounded Question Answering and Out-of-Context Rejection
The Q&A subsystem combines extractive precision with generative readability while preventing hallucinations:
1. **Case-Aligned Query Rewriting**: Cased transformer tokenizers treat lowercase `"glove"` and mixed-case `"GloVe"` as unrelated subwords. Before inference, `align_query_case()` maps query tokens case-insensitively to their exact casing in the retrieved context. Short bare keyword queries (1–4 words without interrogative structure) are wrapped as `"What is <term>?"` so extractive readers process them reliably.
2. **Extractive Reader with Span Voting**: `deepset/deberta-v3-base-squad2` extracts the top 5 candidate spans per passage. Span scores are weighted by a softmax distribution over the retriever scores, and identical normalized answers appearing across multiple chunks have their scores aggregated. If extractive confidence falls below the abstention threshold on a term genuinely present in the text, a sentence-level keyword fallback retrieves the matching evidence.
3. **Multi-Turn Conversation Memory**: Short follow-up queries containing anaphoric references (e.g., *"it"*, *"that"*, *"give an example"*) are automatically expanded using the previous user turn for retrieval, and recent dialogue history is supplied to the RAG generator.
4. **Dual-Stage Grounding Guard**: To ensure the local LLM does not answer out-of-context questions from pretraining memory, a **pre-check** verifies that either extractive QA succeeded or query content words appear in the retrieved passages, and a **post-check** verifies that at least 40% of the generated response's content words are grounded in the retrieved excerpts. Queries failing these checks return *"Not in this document."*

### 4.5 Interactive Tools and User Interface
The Gradio interface (`app.py`, `ui.py`) provides four workspaces:
- **Summary**: Displays the overview banner, numbered topic cards with slide/page badges and example callouts, cited key points, and a collapsible outline, plus an **Export summary (.md)** button.
- **Ask Questions**: A multi-turn chat interface with auto-generated suggested questions derived from slide titles, highlighted citations, confidence scores, and an **Export chat (.md)** button.
- **Search Document**: Case-insensitive exact keyword/phrase search across the entire document with highlighted snippets and match counts.
- **Study Quiz**: Generates 5 interactive flashcards (`Q01`–`Q05`) with expandable **Reveal answer** panels.

---

## 5. Model Training and Evaluation Framework

In addition to pretrained inference, the repository includes reproducible fine-tuning and benchmarking scripts:
- **QA Fine-Tuning (`train_qa.py`)**: Supports fine-tuning `distilroberta-base` (quick preset: 20,000 SQuAD v2 examples, 2 epochs) and `roberta-base` (full preset: 60,000 examples, 3 epochs, cosine learning rate schedule, gradient accumulation 4) with full impossible-answer (`[CLS]`) handling.
- **Summarizer Fine-Tuning (`train_summarizer.py`)**: Fine-tunes `t5-base` on 10,000 CNN/DailyMail (3.0.0) examples for 3 epochs with label smoothing (`0.1`), cosine scheduling, and validation ROUGE-L checkpoint selection.
- **Automated Evaluation (`evaluate.py`)**: Computes Exact Match and F1 on SQuAD v2, Retrieval Recall@1 and Recall@3 across BM25, BGE-base, and Hybrid+Rerank configurations, end-to-end ablation gains, and ROUGE-1/2/L on CNN/DailyMail, saving outputs to `results.json` and `models/best.json`.

---

## 6. Software Verification

Automated unit tests (`tests/test_core.py`) verify all non-model and stubbed pipeline components, including PDF/PPTX/table extraction, sentence-aware chunking, BM25 and Reciprocal Rank Fusion, SQuAD v2 normalization and scoring, multi-span voting and threshold abstention, case-aligned query rewriting, out-of-context rejection, structured section parsing, disk caching, search, quiz generation, and HTML rendering. Executing `pytest -q tests` confirms **41 out of 41 tests pass**.

---

## 7. Limitations and Future Scope

- **Scanned Documents**: Image-only PDFs require Tesseract OCR installed on the host system; handwritten or low-DPI scans may still yield noisy text.
- **Legacy Format Conversion**: `.ppt` binaries depend on a local LibreOffice installation for conversion to `.pptx`.
- **Small Local LLM Capacity**: On machines with ≤12 GB RAM, the 0.5B-parameter model prioritizes speed and memory efficiency over deep multi-hop reasoning.
- **Future Enhancements**: Integrating multimodal vision-language models for chart and diagram interpretation, supporting cross-document collections, and adding `.docx` and `.epub` extractors are natural next steps.

---

## 8. Conclusion

**Document Summarization with AI Agent (IMD)** demonstrates that a carefully engineered local pipeline—combining hybrid retrieval, cross-encoder reranking, extractive span voting, structured LLM prompting, and strict grounding verification—can deliver organized summaries and trustworthy, cited question answering entirely offline. By eliminating external API dependencies while maintaining high accuracy and a clean user experience, the system provides a practical, privacy-first solution for academic and enterprise document analysis.
