# 📄 Doc Assistant: offline PDF/PPT summarizer and Q&A agent (IMD project)

Upload a **PDF, PPT or PPTX**. The agent **summarizes** it and **answers your questions** using only that document, and it cites the page or slide for each answer. Everything runs on your machine with no external AI APIs. It uses pretrained models, and the project measures how much each of its improvements raises accuracy over the original version; the best configuration is used automatically.

## Quick start (macOS / Linux)

```bash
cd "IMD project/doc-assistant"
bash run_all.sh          # install → tests → accuracy-improvement study → open the app
```
Or double-click `Evaluate_and_Improve.command` in Finder (if double-click only selects it, press **Cmd + O**). Then open **http://127.0.0.1:7860**. To start only the app: `bash run_all.sh app`, or `Start_App.command`.

| Step | Command | Time on an M-series Mac |
|---|---|---|
| Measure accuracy and improvements | `python evaluate.py` (`--fast`, `--no-large`) | ~45–90 min (~15 min with `--fast`) |
| Run the app | `python app.py` | — |
| Unit tests | `python -m pytest -q tests` | seconds |
| (Optional) fine-tune our own QA model | `python train_qa.py --preset full` | ~40–60 min |
| (Optional) fine-tune summarizer | `python train_summarizer.py` | ~30–45 min |

Old `.ppt` files need LibreOffice (`brew install --cask libreoffice`). Scanned PDFs need Tesseract for OCR (`brew install tesseract`).

## Accuracy improvements (v2)

The project uses pretrained models. The work is improving the system around them and measuring the gain. `evaluate.py` starts from the **original v1 setup** and adds one change per step, all on the same held-out documents:

| Step | Change | Why it helps |
|---|---|---|
| 1 | Original v1: DistilBERT (SQuAD 1.1) + MiniLM semantic search | Baseline |
| 2 | Hybrid search: BM25 + **bge-base** embeddings + **12-layer** cross-encoder reranker | The right passage reaches the reader more often (+5–8% Recall@3) |
| 3 | SQuAD v2 reader (RoBERTa-base) | Can answer "not in the document" instead of guessing |
| 4 | Score fusion + **span voting** + tuned "not found" threshold | Same answer from multiple chunks gets boosted; threshold tuned on separate documents |
| 5 | **DeBERTa-v3-base** reader | Strongest base-size reader (~87 F1 on SQuAD v2) |
| 6 | DeBERTa-v3-large reader | Strongest reader (slower, optional) |

The best step is saved to `models/best.json` and used by the app. Results appear in `results.json` and in the app's **Model accuracy** tab.

### Key accuracy changes in this version

| Component | v1 | v2 | Expected gain |
|---|---|---|---|
| Dense embeddings | `bge-small-en-v1.5` (33M) | **`bge-base-en-v1.5`** (110M) | +3–5% Recall@3 |
| Cross-encoder reranker | `ms-marco-MiniLM-L-6-v2` (6 layers) | **`ms-marco-MiniLM-L-12-v2`** (12 layers) | +2–3% Recall@3 |
| Default QA reader | `roberta-base-squad2` | **`deberta-v3-base-squad2`** | +3–5 F1 |
| QA answer selection | Best single span | **Span voting** (same answer in multiple chunks → scores summed) | +1–2 F1 |
| QA training | 40K examples, 2 epochs | **60K examples, 3 epochs**, cosine LR, grad accum 4 | +2–4 F1 |
| Summarizer training | `t5-small`, 5K, 2 epochs | **`t5-base`**, 10K, 3 epochs, label smoothing, ROUGE eval | +3–5 ROUGE-L |
| BART generation | greedy | **beam search** (4 beams, length penalty 1.5) | +1–2 ROUGE |
| Chunk size | 180 words, 1-sent overlap | **250 words, 2-sent overlap** | +1–2% Recall |
| Reranker candidates | top 20 | **top 30** | More diversity for reranking |

## How it works

```
PDF/PPT ─► extract.py   text per page/slide (tables, notes, grouped shapes), sentence-aware 250-word chunks
        ─► retriever.py BM25 + semantic embeddings (bge-base) → fusion → 12-layer cross-encoder rerank → top 3
        ─► qa.py        DeBERTa-v3 extractive QA (SQuAD v2, span voting), cites page/slide
        ─► agent.py     "summarize / main points" → summarize.py (section-by-section), everything else → QA
        ─► app.py       Gradio UI: upload · summary · chat with citations · accuracy tab
```

| File | What it does |
|---|---|
| `extract.py` | PDF (PyMuPDF + OCR fallback), PPTX (python-pptx), PPT (LibreOffice → PPTX); 250-word sentence-aware chunks tagged `Page N` / `Slide N` |
| `retriever.py` | Hybrid retrieval (BM25 + bge-base + 12-layer reranker); BM25 implemented from scratch |
| `qa.py` | Multi-span voting across top passages, evidence sentence + citation, abstains below a tuned threshold |
| `summarize.py` | Summary that grows with the document: bullet points for every 3–4 pages/slides, an overview, cited key points (TextRank) and a slide outline. Engine: Qwen2.5-1.5B-Instruct run locally (BART-large-CNN with beam search as fallback) |
| `train_qa.py` | Fine-tunes RoBERTa-base on 60K SQuAD v2 examples, 3 epochs, cosine LR, grad accum 4 |
| `train_summarizer.py` | Fine-tunes T5-base on 10K CNN/DailyMail examples, 3 epochs, label smoothing, ROUGE eval |
| `evaluate.py` | Baseline → improvement study, component accuracy; writes `results.json` + `models/best.json` |
| `ui.py` | The look of the app: theme, colours, fonts and the HTML for the document panel, summary page and answers |
| `progress_ui.py` | The upload and summary progress bars |
| `metrics.py` | Official SQuAD v2 Exact Match / F1 |
| `docs/SPEC.md`, `docs/TICKETS.md` | Spec and ticket breakdown |

## Models & datasets

| Component | Model (HF ID) | Parameters | Purpose |
|---|---|---|---|
| Dense retrieval | `BAAI/bge-base-en-v1.5` | 110M | Embed chunks & queries for FAISS search |
| Cross-encoder reranker | `cross-encoder/ms-marco-MiniLM-L-12-v2` | 33M | Rerank top candidates for precision |
| QA reader (default) | `deepset/deberta-v3-base-squad2` | 184M | Extractive QA with unanswerable detection |
| QA reader (optional) | `deepset/deberta-v3-large-squad2` | 435M | Highest accuracy reader |
| Summarisation (LLM) | `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | Section-by-section bullet summaries |
| Summarisation (fallback) | `facebook/bart-large-cnn` | 406M | BART with beam search |
| QA fine-tune base | `roberta-base` | 125M | Fine-tuned on SQuAD v2 |
| Summarizer fine-tune base | `t5-base` | 220M | Fine-tuned on CNN/DailyMail |

### Training hyperparameters

| Parameter | QA (RoBERTa) | Summariser (T5-base) |
|---|---|---|
| Training examples | 60,000 | 10,000 |
| Epochs | 3 | 3 |
| Batch size (per device) | 16 | 8 |
| Gradient accumulation | 4 (eff. 64) | 2 (eff. 16) |
| Learning rate | 3 × 10⁻⁵ | 2 × 10⁻⁴ |
| LR schedule | cosine | cosine |
| Warmup | 6% of steps | 6% of steps |
| Weight decay | 0.01 | 0.01 |
| Label smoothing | — | 0.1 |
| FP16 | auto (CUDA) | auto (CUDA) |

## How accuracy is measured

| What | Dataset | Metric |
|---|---|---|
| **Whole agent (headline)** | Full SQuAD v2 dev articles uploaded as documents; 15 test documents + 15 separate tuning documents, 40 questions each, including questions whose answer is not in the document | Exact Match, F1 (official SQuAD v2 scoring) |
| Reader model alone | SQuAD v2 dev, 1,000 random questions | Exact Match, F1 |
| Retrieval | SQuAD v2 dev articles | Recall@1, Recall@3 |
| Summarizer | CNN/DailyMail test | ROUGE-1/2/L |

## Results

Run `python evaluate.py` to generate `results.json` with the full improvement table. Results also appear in the app's **Accuracy** tab.

*(The full improvement table is filled in by `evaluate.py`.)*
