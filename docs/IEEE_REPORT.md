# Document Summarization with AI Agent: A Local Hybrid Retrieval and Grounded Question-Answering System

**Abstract—** Reviewing lengthy technical reports and multi-slide presentations manually is time-consuming, whereas cloud-hosted conversational assistants introduce privacy risks, recurring API costs, and connectivity dependencies. This paper presents **Doc Assistant**, a fully offline document intelligence system that ingests PDF, PPT, and PPTX files, constructs structured **Topic–Summary–Examples** breakdowns, and answers user queries strictly from document evidence with verifiable page and slide citations. The system integrates header-aware document extraction, hybrid lexical-dense retrieval (Okapi BM25 with `BAAI/bge-base-en-v1.5` embeddings fused via Reciprocal Rank Fusion), a 12-layer cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-12-v2`), extractive span prediction (`deepset/deberta-v3-base-squad2`) with case-aligned query rewriting and multi-span voting, and a local instruction-tuned language model (`Qwen/Qwen2.5`) guarded by dual-stage grounding checks. All 41 automated unit tests pass, confirming the reliability of extraction, retrieval, grounding, and interactive study tools without external API keys.

**Index Terms—** Document Summarization, Retrieval-Augmented Generation (RAG), Extractive Question Answering, Hybrid Retrieval, Cross-Encoder Reranking, Offline AI Agent.

---

## I. INTRODUCTION

Technical teams, students, and researchers rely heavily on PDF reports and slide decks to share dense analytical findings. Although cloud-based large language models (LLMs) simplify document comprehension, transmitting confidential or unpublished files to third-party endpoints raises data-governance concerns and fails in offline environments. Furthermore, naive local pipelines often suffer from two defects: (1) summaries that reproduce raw table cells or LaTeX fragments verbatim, and (2) small instruction-tuned models that answer out-of-context questions using parametric pretraining memory rather than abstaining.

To address these challenges, this work implements **Doc Assistant**, an end-to-end local AI agent built around open-weight Hugging Face models. The key contributions are:
1. **Header-Aware Ingestion**: Extracts text from PDFs (with Tesseract OCR fallback), PPTX decks (including grouped shapes, speaker notes, and header-paired table rows), and legacy `.ppt` files via headless LibreOffice.
2. **Hybrid Multi-Stage Retrieval**: Combines Okapi BM25, `BAAI/bge-base-en-v1.5` dense vectors, Reciprocal Rank Fusion (RRF), and `ms-marco-MiniLM-L-12-v2` reranking.
3. **Structured Summarization**: Generates organized **Topic → Summary → Examples** cards alongside TextRank key points filtered for table/equation noise.
4. **Grounded Question Answering**: Pairs `deberta-v3-base-squad2` (with case-aligned query rewriting, span voting, and keyword fallback) with `Qwen2.5` RAG and dual-stage out-of-context rejection.

---

## II. SYSTEM ARCHITECTURE

The system is organized into five modular layers coordinated by `DocAgent` (`agent.py`):
- **Extraction Layer (`extract.py`)**: Converts `.pdf`, `.ppt`, and `.pptx` files into sentence-bounded `Chunk` objects of up to 250 words with a 2-sentence overlap, preserving page/slide boundaries and citations.
- **Retrieval Layer (`retriever.py`)**: Builds an in-memory BM25 index and normalized dense embedding matrix, fusing top-30 rankings via RRF and reranking with a 12-layer cross-encoder.
- **Summarization Layer (`summarize.py`)**: Groups consecutive pages (max 3) or slides (max 4) into sections, prompts `Qwen2.5` (or falls back to `facebook/bart-large-cnn` with 4-beam search), validates bullet faithfulness via stem/bigram support, and caches results on disk by SHA-1 file hash.
- **Question-Answering Layer (`qa.py`, `agent.py`)**: Executes extractive QA, multi-turn follow-up query expansion, and grounded RAG generation.
- **Interface Layer (`app.py`, `ui.py`, `progress_ui.py`)**: Provides a Gradio web interface with **Summary**, **Ask questions**, **Search document**, and **Study quiz** tabs, plus Markdown export.

---

## III. METHODOLOGY

### A. Document Extraction and Chunking
For PDFs, PyMuPDF (`fitz`) reads text per page and invokes Tesseract OCR when a page yields fewer than 20 characters. For PPTX files, `python-pptx` recursively extracts text frames, speaker notes, and tables. Multi-row tables with headers are linearized into key-value sentences (e.g., `Model: GloVe, Score: 91%`) instead of pipe-delimited rows, enabling accurate downstream summarization and retrieval.

### B. Hybrid Retrieval and Reranking
Given a query $q$, `HybridRetriever` computes lexical scores via Okapi BM25 ($k_1=1.5$, $b=0.75$) and semantic cosine similarity via `BAAI/bge-base-en-v1.5`. The top 30 candidates from each method are merged using Reciprocal Rank Fusion:
$$\text{RRF}(d) = \sum_{r \in \{BM25, Dense\}} \frac{1}{60 + \text{rank}_r(d)}$$
The fused candidates are then scored jointly by `cross-encoder/ms-marco-MiniLM-L-12-v2` to return the top-$k$ passages ($k=4$ for RAG, $k=3$ for extractive evaluation).

### C. Structured Summarization
Sections are processed in batches of 4 using `Qwen/Qwen2.5-0.5B-Instruct` (on systems with $\le 12$ GB RAM) or `Qwen/Qwen2.5-1.5B-Instruct` ($> 12$ GB RAM) to output a **Topic** title, plain-English **Summary** bullets, and **Examples**. Stray markdown/LaTeX delimiters are stripped, and bullets are checked against the source section using stem-level word overlap and adjacent-pair support; unsupported claims are replaced with TextRank-ranked source sentences.

### D. Case-Aligned QA and Out-of-Context Guard
Cased transformers tokenize `"glove"` and `"GloVe"` differently. `align_query_case()` maps query words case-insensitively to the exact casing present in the retrieved context, while `format_qa_query()` wraps bare 1–4 word keyword queries as `"What is <term>?"`. `deepset/deberta-v3-base-squad2` extracts top-5 spans per passage, weighted by softmax over reranker scores and aggregated via multi-span voting.

To prevent the local LLM from answering out-of-context queries from pretraining memory, `DocAgent.ask()` enforces a **pre-check** (`_has_grounding`, verifying extractive hits or content-word presence in retrieved passages) and a **post-check** (`support(reply, src_words) >= 0.4`), returning *"Not in this document"* when grounding fails. Short follow-up questions containing pronouns (e.g., *"it"*, *"that"*) are expanded with the previous user turn for multi-turn continuity.

---

## IV. MODELS, DATASETS, AND TRAINING

### TABLE I: MODELS USED IN THE SYSTEM
| Component | Hugging Face Model ID | Params | Role |
|---|---|---|---|
| Dense Encoder | `BAAI/bge-base-en-v1.5` | 110M | 768-dim passage & query embeddings |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-12-v2` | 33M | 12-layer cross-encoder reranking |
| Default QA | `deepset/deberta-v3-base-squad2` | 184M | Extractive QA + no-answer detection |
| Eval QA Candidates | `distilbert-base-cased-distilled-squad`, `roberta-base-squad2`, `deberta-v3-large-squad2` | 65M–435M | Baseline & ablation comparison |
| Local LLM | `Qwen/Qwen2.5-0.5B-Instruct` / `1.5B-Instruct` | 0.5B / 1.5B | Structured summaries & RAG chat |
| Fallback Summarizer | `facebook/bart-large-cnn` | 406M | Beam-search abstractive fallback |
| Fine-Tune Bases | `distilroberta-base`, `roberta-base`, `t5-base` | 82M–220M | Local fine-tuning scripts |

### TABLE II: DATASETS AND SUBSET SIZES
| Dataset | Source ID | Split | Subset Size | Purpose |
|---|---|---|---|---|
| SQuAD v2 | `rajpurkar/squad_v2` | Train | 20,000 (`quick`) / 60,000 (`full`) | QA fine-tuning with unanswerable Qs |
| SQuAD v2 | `rajpurkar/squad_v2` | Validation | 1,000 (reader) / 15+15 docs (e2e) | EM, F1, Recall@1/@3 evaluation |
| CNN/DailyMail 3.0.0 | `abisee/cnn_dailymail` | Train / Val / Test | 10,000 / 1,000 / 150 | Summarizer fine-tuning & ROUGE |

### TABLE III: FINE-TUNING HYPERPARAMETERS
| Parameter | `train_qa.py` (`quick` / `full`) | `train_summarizer.py` |
|---|---|---|
| Base Model | `distilroberta-base` / `roberta-base` | `t5-base` |
| Epochs / Batch (Eff.) | 2 / 3 epochs · 16 (eff. 64) | 3 epochs · 8 (eff. 16) |
| Learning Rate / Sched. | 5e-5 / 3e-5 · Cosine | 2e-4 · Cosine |
| Warmup / Weight Decay | 0.06 / 0.01 | 0.06 / 0.01 |
| Label Smoothing / Max Len | — / 384 (stride 128) | 0.1 / 512 in, 150 out |

---

## V. VERIFICATION AND CONCLUSION

The pipeline is verified via 41 automated unit tests in `tests/test_core.py` covering PDF/PPTX/table extraction, chunking, BM25, RRF, SQuAD v2 scoring, span voting, case-aligned query rewriting, out-of-context rejection, structured section parsing, disk caching, exact document search, and study quiz generation. Running `pytest -q tests` confirms **41/41 tests pass**. `evaluate.py` provides automated SQuAD v2 EM/F1, Retrieval Recall@1/@3 (with a measured BM25 baseline of 80.5% R@1 and 91.6% R@3 across 3,244 questions / 20 documents), and CNN/DailyMail ROUGE-1/2/L benchmarking.

In conclusion, **Doc Assistant** demonstrates that combining hybrid retrieval, cross-encoder reranking, extractive span voting, and dual-stage LLM grounding yields a reliable, organized, and completely private offline document assistant.

---

## REFERENCES

[1] P. Rajpurkar, R. Jia, and P. Liang, "Know What You Don't Know: Unanswerable Questions for SQuAD," *ACL*, 2018.
[2] K. M. Hermann et al., "Teaching Machines to Read and Comprehend," *NeurIPS*, 2015 (CNN/DailyMail).
[3] S. Xiao et al., "C-Pack: Packaged Resources To Advance General Chinese Embedding," *arXiv:2309.07597*, 2023 (BGE embeddings).
[4] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing," *ICLR*, 2023.
[5] M. Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension," *ACL*, 2020.
[6] Qwen Team, "Qwen2.5 Technical Report," *arXiv:2412.15115*, 2024.
[7] G. Cormack, C. Clarke, and S. Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," *SIGIR*, 2009.
