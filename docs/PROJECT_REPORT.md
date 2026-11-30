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

## 5. Models, Datasets, and Training Specifications

### 5.1 Pretrained and Fine-Tuned Models Used
Every stage of the pipeline relies on open-weight models loaded locally through the Hugging Face `transformers` and `sentence-transformers` ecosystems:

| Component | Model Identifier (Hugging Face) | Architecture | Parameters | Context / Input Limit | Role in System |
|---|---|---|---|---|---|
| **Dense Passage Encoder** | `BAAI/bge-base-en-v1.5` | BERT-base bi-encoder | 110M | 512 tokens | Generates 768-dim L2-normalized embeddings for semantic search |
| **Cross-Encoder Reranker** | `cross-encoder/ms-marco-MiniLM-L-12-v2` | MiniLM 12-layer cross-encoder | 33M | 512 tokens | Jointly scores `(query, passage)` pairs to rerank top-30 candidates |
| **Extractive QA Reader (Default)** | `deepset/deberta-v3-base-squad2` | DeBERTa-v3-base | 184M | 384 tokens (stride 128) | Extracts answer spans and detects unanswerable questions |
| **Extractive QA Reader (Optional)** | `deepset/deberta-v3-large-squad2` | DeBERTa-v3-large | 435M | 384 tokens (stride 128) | High-capacity reader option benchmarked in `evaluate.py` |
| **QA Baseline / Candidate** | `deepset/roberta-base-squad2` | RoBERTa-base | 125M | 384 tokens | SQuAD v2 reader candidate; also used as fine-tuning base |
| **v1 Baseline QA** | `distilbert-base-cased-distilled-squad` | DistilBERT-base | 65M | 384 tokens | Initial SQuAD 1.1 baseline for ablation comparison |
| **Local RAG & Summary LLM** | `Qwen/Qwen2.5-0.5B-Instruct` (≤12 GB RAM) / `Qwen/Qwen2.5-1.5B-Instruct` (>12 GB RAM) | Qwen2.5 causal LM | 0.5B / 1.5B | 32K tokens (prompt capped at ~5,000–6,000 chars) | Generates structured Topic/Summary/Examples and grounded RAG answers |
| **Fallback Summarizer** | `facebook/bart-large-cnn` | BART-large encoder-decoder | 406M | 1,024 tokens | Beam-search abstractive summarizer when local LLM is unavailable |
| **Fine-Tuned QA Base** | `distilroberta-base` / `roberta-base` | DistilRoBERTa / RoBERTa | 82M / 125M | 384 tokens | Fine-tuned on SQuAD v2 in `train_qa.py` (`./models/qa`) |
| **Fine-Tuned Summarizer Base** | `t5-base` | T5 encoder-decoder | 220M | 512 input / 150 target tokens | Fine-tuned on CNN/DailyMail in `train_summarizer.py` (`./models/summarizer`) |

### 5.2 Datasets Used for Training and Evaluation
All training and quantitative benchmarking use standard public NLP datasets:

| Dataset | Hugging Face / Source ID | Split | Subset Size | Purpose |
|---|---|---|---|---|
| **SQuAD v2** | `rajpurkar/squad_v2` (and official SQuAD GitHub JSON) | Train | 20,000 (`quick`) / 60,000 (`full`) | Fine-tuning QA readers with ~33% unanswerable questions |
| **SQuAD v2** | `rajpurkar/squad_v2` | Validation | 1,000 (reader eval) / 15+15 articles (end-to-end) | Measuring EM, F1, HasAns/NoAns accuracy, and Retrieval Recall@1/@3 |
| **CNN/DailyMail (3.0.0)** | `abisee/cnn_dailymail` | Train | 10,000 | Fine-tuning `t5-base` summarizer |
| **CNN/DailyMail (3.0.0)** | `abisee/cnn_dailymail` | Validation | 1,000 | Validation ROUGE-L checkpoint selection during training |
| **CNN/DailyMail (3.0.0)** | `abisee/cnn_dailymail` | Test | 150 (default) / 50 (fast) | Evaluating ROUGE-1, ROUGE-2, and ROUGE-L |

### 5.3 Fine-Tuning Hyperparameters

| Hyperparameter | QA (`train_qa.py` — `quick`) | QA (`train_qa.py` — `full`) | Summarizer (`train_summarizer.py`) |
|---|---|---|---|
| **Base Model** | `distilroberta-base` | `roberta-base` | `t5-base` |
| **Training Examples** | 20,000 | 60,000 | 10,000 |
| **Epochs** | 2 | 3 | 3 |
| **Per-Device Batch Size** | 16 | 16 | 8 |
| **Gradient Accumulation** | 4 (effective batch 64) | 4 (effective batch 64) | 2 (effective batch 16) |
| **Peak Learning Rate** | 5 × 10⁻⁵ | 3 × 10⁻⁵ | 2 × 10⁻⁴ |
| **LR Scheduler** | Cosine | Cosine | Cosine |
| **Warmup Ratio** | 0.06 | 0.06 | 0.06 |
| **Weight Decay** | 0.01 | 0.01 | 0.01 |
| **Label Smoothing** | — | — | 0.1 |
| **Max Sequence Length** | 384 (doc stride 128) | 384 (doc stride 128) | 512 input / 150 target |
| **Precision** | FP16 on CUDA, FP32 on CPU/MPS | FP16 on CUDA, FP32 on CPU/MPS | FP16 on CUDA, FP32 on CPU/MPS |
| **Best Checkpoint Metric** | Validation Loss | Validation Loss | Validation ROUGE-L |

### 5.4 Evaluation Methodology and Metrics (`evaluate.py`)
`evaluate.py` benchmarks each component and runs a 6-step ablation study on held-out SQuAD v2 articles, persisting results to `results.json` and `models/best.json`:
- **Question Answering**: Official SQuAD v2 **Exact Match (EM)** and **token F1**, broken down into answerable (`has_ans`) and unanswerable (`no_ans`) subsets (`metrics.py`).
- **Retrieval**: **Recall@1** and **Recall@3** across `minilm (v1 original)`, `bm25`, `bge-base dense`, `hybrid`, and `hybrid+rerank`. (On the measured 20-document / 3,244-question BM25 baseline, BM25 alone achieved **80.5% Recall@1** and **91.6% Recall@3** before adding BGE-base dense vectors and 12-layer cross-encoder reranking.)
- **End-to-End Ablation**: Measures whole-agent EM and F1 across 6 incremental upgrades, tuning the abstention threshold on a disjoint set of validation documents.
- **Summarization**: **ROUGE-1**, **ROUGE-2**, and **ROUGE-L** comparing extractive baselines (`lead-3`, `textrank`) against `facebook/bart-large-cnn` and `./models/summarizer`.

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
