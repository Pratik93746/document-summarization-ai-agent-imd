# 📄 Document Summarization with AI Agent (IMD)

**Document Summarization with AI Agent (Doc Assistant)** is a 100% local, privacy-preserving document intelligence application. Upload any **PDF, PPT, or PPTX** file to generate an organized **Topic → Summary → Examples** breakdown and ask natural-language or keyword questions answered strictly from the document—with page/slide citations and zero external API keys.

> **For team members:** See [docs/WORKFLOW.md](docs/WORKFLOW.md) for a step-by-step technical walkthrough of every stage, data structure, and design decision.

---

## Key Features

- **100% Local & No API Keys**: Runs entirely on your CPU, Apple Silicon (MPS), or CUDA GPU using open-weight Hugging Face models. Uploaded files never leave your machine.
- **Multi-Format Extraction**: Supports `.pdf` (with optional Tesseract OCR fallback for scanned pages), `.pptx` (titles, text boxes, grouped shapes, tables, speaker notes), and `.ppt` (via LibreOffice).
- **Organized Summaries (ChatGPT / Gemini style)**:
  - **Overview** of the entire document.
  - **Topics & Breakdown**: Each section is organized into a **Topic Heading**, plain-English **Summary** bullets, and an **Examples & key details** callout box.
  - **Key Points** (TextRank with table/equation noise filtering) & **Slide/Page Outline**.
- **Grounded Q&A with Citations**:
  - **Hybrid Retrieval**: Combines BM25 keyword search + dense semantic embeddings (`BAAI/bge-base-en-v1.5`) via Reciprocal Rank Fusion (RRF), followed by a 12-layer cross-encoder reranker (`ms-marco-MiniLM-L-12-v2`).
  - **Dual-Stage Answering**: Uses extractive QA (`deepset/deberta-v3-base-squad2` with case-aligned query rewriting, multi-span voting, and keyword fallback) paired with local RAG (`Qwen2.5-0.5B/1.5B-Instruct`) for structured answers.
  - **Out-of-Context Rejection**: Pre- and post-generation grounding checks ensure questions not covered by the document return *"Not in this document"* rather than hallucinating from LLM pretraining memory.

---

## Complete Workflow Overview

```
┌─────────────────┐
│  1. Upload File │  (.pdf / .ppt / .pptx)
└────────┬────────┘
         ▼
┌─────────────────┐
│  2. Extract &   │  extract.py: PyMuPDF / python-pptx / LibreOffice
│     Chunk       │  → 250-word sentence-aware chunks tagged with Page/Slide #
└────────┬────────┘
         │
         ├──────────────────────────────────────────┐
         ▼                                          ▼
┌─────────────────────────┐              ┌─────────────────────────┐
│  3a. Hybrid Indexing    │              │  3b. Background Summary │
│  retriever.py           │              │  summarize.py           │
│  • BM25 keyword index   │              │  • Group into sections  │
│  • BGE-base embeddings  │              │  • Topic/Summary/Exampl │
│                         │              │  • TextRank key points  │
└────────┬────────────────┘              │  • Disk cache (v4)      │
         │                               └─────────────────────────┘
         ▼
┌─────────────────────────┐
│  4. User Asks Question  │  agent.py + qa.py
│  • Hybrid search + RRF  │
│  • 12-layer reranker    │
│  • Extractive QA + case │
│    alignment + fallback │
│  • Grounding check      │
│  • RAG answer + [Cite]  │
└─────────────────────────┘
```

---

## Quick Start (macOS / Linux)

### 1. Clone & Install

```bash
git clone https://github.com/Pratik93746/document-summarization-ai-agent-imd.git
cd document-summarization-ai-agent-imd

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Optional system tools** (only needed for legacy `.ppt` files or scanned PDFs):
- Legacy `.ppt` conversion: `brew install --cask libreoffice` (macOS) or `sudo apt install libreoffice` (Ubuntu)
- Scanned PDF OCR: `brew install tesseract` (macOS) or `sudo apt install tesseract-ocr` (Ubuntu)

### 2. Launch the Web App

```bash
python app.py
```
Open **http://127.0.0.1:7860** in your browser. (On first launch, Hugging Face models are downloaded once into `~/.cache/huggingface/`.)

> **One-command script:** `bash run_all.sh` runs install → unit tests → evaluation → app launch. To launch only the app: `bash run_all.sh app` (or double-click `Start_App.command` on macOS).

---

## Repository Structure

```
doc-assistant/
├── app.py                  # Gradio web UI (Upload, Summary, Ask Questions, Accuracy tabs)
├── agent.py                # DocAgent orchestrator: loading, background summary, RAG + QA
├── extract.py              # PDF/PPT/PPTX text extraction & 250-word sentence-aware chunking
├── retriever.py            # BM25 + BGE-base dense search + RRF + 12-layer CrossEncoder rerank
├── summarize.py            # Structured Topic/Summary/Examples generation + TextRank + cache
├── qa.py                   # Extractive QA (DeBERTa-v3), case alignment, span voting, fallback
├── ui.py                   # Theme, CSS, and HTML/Markdown renderers
├── progress_ui.py          # Upload & summarization progress bar HTML
├── train_qa.py             # Fine-tune DistilRoBERTa / RoBERTa-base on SQuAD v2
├── train_summarizer.py     # Fine-tune T5-base on CNN/DailyMail (3.0.0)
├── evaluate.py             # Benchmark suite & ablation study → results.json & models/best.json
├── data.py                 # Dataset loaders for SQuAD v2 and CNN/DailyMail
├── metrics.py              # Official SQuAD v2 Exact Match & F1 implementation
├── tests/test_core.py      # Unit tests for extraction, retrieval, QA, summarization, UI
├── docs/
│   ├── WORKFLOW.md         # Detailed technical & workflow guide for team members
│   ├── SPEC.md             # Project specification
│   └── TICKETS.md          # Task breakdown
├── samples/                # Sample test decks
├── requirements.txt        # Python dependencies
└── run_all.sh              # End-to-end runner script
```

---

## Models & Datasets

| Component | Hugging Face Model ID | Size | Role |
|---|---|---|---|
| **Dense Retrieval** | `BAAI/bge-base-en-v1.5` | 110M | Semantic embeddings for document passages & queries |
| **Cross-Encoder Reranker** | `cross-encoder/ms-marco-MiniLM-L-12-v2` | 33M | Reranks top-30 fused candidates down to top-k |
| **Extractive QA (Default)** | `deepset/deberta-v3-base-squad2` | 184M | Span extraction + unanswerable detection |
| **Summarization & RAG LLM** | `Qwen/Qwen2.5-0.5B-Instruct` (≤12 GB RAM)<br>`Qwen/Qwen2.5-1.5B-Instruct` (>12 GB RAM) | 0.5B / 1.5B | Structured topic summaries & RAG answers |
| **Summarization (Fallback)** | `facebook/bart-large-cnn` | 406M | Beam-search abstractive summarization if LLM unavailable |
| **QA Fine-Tuning Base** | `roberta-base` / `distilroberta-base` | 125M / 82M | Fine-tuned on SQuAD v2 (`rajpurkar/squad_v2`) |
| **Summarizer Fine-Tuning Base** | `t5-base` | 220M | Fine-tuned on CNN/DailyMail (`abisee/cnn_dailymail` 3.0.0) |

---

## Testing, Training & Evaluation

### Run Unit Tests
```bash
.venv/bin/python -m pytest -q tests/test_core.py -k "not test_agent_prepares_summary_in_background"
```

### Fine-Tune Models (Optional)
```bash
# Fine-tune QA model on SQuAD v2
python train_qa.py --preset quick      # distilroberta-base, 20K examples, 2 epochs
python train_qa.py --preset full       # roberta-base, 60K examples, 3 epochs

# Fine-tune Summarizer on CNN/DailyMail
python train_summarizer.py             # t5-base, 10K examples, 3 epochs
```

### Run Full Evaluation & Ablation Study
```bash
python evaluate.py                     # full benchmark (~45-90 min)
python evaluate.py --fast              # smaller subsets (~15 min)
python evaluate.py --no-large          # skip DeBERTa-v3-large
```
`evaluate.py` writes `results.json` (displayed in the UI's **Accuracy** tab) and `models/best.json` (automatically loaded by `qa.py` and `summarize.py`).

---

## Troubleshooting

- **First run is slow**: Models (~1–2 GB total) are downloaded once from Hugging Face and cached in `~/.cache/huggingface/`. Subsequent runs start in seconds.
- **Old summary still showing after code updates**: Summaries are cached in `~/.cache/doc-assistant/summaries/` keyed by file hash and `SUMMARY_VERSION`. Delete that folder or re-upload a modified file to force regeneration.
- **`.ppt` upload fails**: Install LibreOffice so `.ppt` can be converted to `.pptx`.
- **Scanned PDF returns empty text**: Install Tesseract OCR so `extract.py` can run OCR on image-only pages.
