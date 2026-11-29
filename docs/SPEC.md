# Spec: Doc Assistant, an offline PDF/PPT summarizer and Q&A agent

## Goal
A user uploads a PDF, PPT or PPTX. The agent summarizes it and answers any number of questions about it. Each answer is taken from the document and cites its page or slide. Everything runs locally: no external AI APIs (IMD project requirement).

## Users and flows
1. **Upload** a PDF, PPT or PPTX. The app shows the page or slide count, word count and number of indexed passages.
2. **Summarize.** The app shows an abstractive overview plus 5–7 key points, each cited (e.g. "Slide 4").
3. **Ask.** The user types one question, or pastes several (one per line). Each gets a short answer, the supporting sentence, the citation and a confidence. If the answer isn't in the document, the agent says so rather than guessing.
4. **Model accuracy tab.** Shows the latest evaluation results and which models are in use.

## Architecture
```
file ─► extract.py ─► Chunks (≤180 words, sentence-aware, tagged Page/Slide N)
                         │
             retriever.py: BM25 ⊕ dense (bge-small) ─RRF─► cross-encoder rerank ─► top-3
                         │
                 qa.py: extractive QA (best model from evaluate.py, SQuAD v2 → can abstain)
                         │
agent.py routes: "summarize / what is this about" → summarize.py (BART map-reduce + TextRank key points)
                         │
                       app.py (Gradio UI)
```

## Models
| Part | Model | Trained by us? |
|---|---|---|
| QA | Fine-tuned DistilRoBERTa / RoBERTa on SQuAD v2 (`train_qa.py`), compared against pretrained SQuAD v2 models; the best F1 wins | Yes |
| Summarizer | T5-small fine-tuned on CNN/DailyMail (`train_summarizer.py`) vs BART-large-CNN; the best ROUGE-L wins | Yes (optional) |
| Key points | TextRank (implemented from scratch) | n/a |
| Retrieval | BM25 (from scratch) + bge-small embeddings + MiniLM cross-encoder | BM25: n/a |

## Accuracy definition
- **QA model:** SQuAD v2 Exact Match and F1, scored with the official normalization (`metrics.py`). Measured on 1,000 random dev questions that were never used in training.
- **Retrieval:** Recall@1 and Recall@3 for finding the correct paragraph within its own article.
- **End-to-end (headline number):** whole SQuAD dev articles are treated as documents, and each question runs through the full agent. Reports EM and F1, including unanswerable questions.
- **Summarization:** ROUGE-1/2/L on the CNN/DailyMail test set, with Lead-3 and TextRank as baselines.

## Non-goals
Generative free-form answers, multi-document chat, image and chart understanding, and scanned PDFs without Tesseract installed.
