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
| (Optional) fine-tune our own QA model | `python train_qa.py --preset quick` | ~15–25 min |

Old `.ppt` files need LibreOffice (`brew install --cask libreoffice`). Scanned PDFs need Tesseract for OCR (`brew install tesseract`).

## Improving accuracy

The project uses pretrained models. The work is improving the system around them and measuring the gain. `evaluate.py` starts from the **original v1 setup** and adds one change per step, all on the same held-out documents:

| Step | Change | Why it helps |
|---|---|---|
| 1 | Original v1: DistilBERT (SQuAD 1.1) + MiniLM semantic search | Baseline |
| 2 | Hybrid search: BM25 + bge embeddings + cross-encoder reranker | The right passage reaches the reader more often |
| 3 | SQuAD v2 reader (RoBERTa-base) | Can answer "not in the document" instead of guessing |
| 4 | Score fusion + tuned "not found" threshold | A confident span from an irrelevant passage no longer wins; threshold tuned on separate documents |
| 5 | DeBERTa-v3-base reader | Stronger reader model |
| 6 | DeBERTa-v3-large reader | Strongest reader (slower) |

The best step is saved to `models/best.json` and used by the app. Results appear in `results.json` and in the app's **Model accuracy** tab.

## How it works

```
PDF/PPT ─► extract.py   text per page/slide (tables, notes, grouped shapes), sentence-aware chunks
        ─► retriever.py BM25 + semantic embeddings (bge-small) → fusion → cross-encoder rerank → top 3
        ─► qa.py        extractive QA model (SQuAD v2, so it can say "not in the document")
        ─► agent.py     "summarize / main points" → summarize.py (section-by-section), everything else → QA
        ─► app.py       Gradio UI: upload · summary · chat with citations · accuracy tab
```

| File | What it does |
|---|---|
| `extract.py` | PDF (PyMuPDF + OCR fallback), PPTX (python-pptx), PPT (LibreOffice → PPTX); chunks tagged `Page N` / `Slide N` |
| `retriever.py` | Hybrid retrieval; BM25 implemented from scratch |
| `qa.py` | Answers across top passages, returns answer + evidence sentence + citation, abstains below a threshold |
| `summarize.py` | Summary that grows with the document: bullet points for every 3–4 pages/slides, an overview, cited key points (TextRank, own code) and a slide outline. Engine: Qwen2.5-1.5B-Instruct run locally (BART-large-CNN as fallback) |
| `train_qa.py` | (Optional) fine-tunes DistilRoBERTa / RoBERTa on SQuAD v2 |
| `train_summarizer.py` | Fine-tunes T5-small on CNN/DailyMail |
| `evaluate.py` | Baseline → improvement study, component accuracy; writes `results.json` + `models/best.json` |
| `ui.py` | The look of the app: theme, colours, fonts and the HTML for the document panel, summary page and answers |
| `progress_ui.py` | The upload and summary progress bars |
| `metrics.py` | Official SQuAD v2 Exact Match / F1 |
| `docs/SPEC.md`, `docs/TICKETS.md` | Spec and ticket breakdown |

## How accuracy is measured

| What | Dataset | Metric |
|---|---|---|
| **Whole agent (headline)** | Full SQuAD v2 dev articles uploaded as documents; 15 test documents + 15 separate tuning documents, 40 questions each, including questions whose answer is not in the document | Exact Match, F1 (official SQuAD v2 scoring) |
| Reader model alone | SQuAD v2 dev, 1,000 random questions | Exact Match, F1 |
| Retrieval | SQuAD v2 dev articles | Recall@1, Recall@3 |
| Summarizer | CNN/DailyMail test | ROUGE-1/2/L |

## Results

Measured so far (no model weights needed):

| Retrieval method | Right passage in top 1 | Right passage in top 3 |
|---|---|---|
| BM25 (keyword) | 80.5% | **91.6%** |

*(3,244 questions, 20 documents. The full improvement table is filled in by `evaluate.py`.)*
