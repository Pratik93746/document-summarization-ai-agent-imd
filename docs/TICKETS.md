# Tickets (tracer-bullet order)

| # | Ticket | Blocked by | Status |
|---|---|---|---|
| T1 | Extraction: per page/slide units, tables, grouped shapes, notes, `.ppt` via LibreOffice, OCR fallback | — | ✅ done, tested |
| T2 | Sentence-aware chunking that keeps page/slide numbers | T1 | ✅ done, tested |
| T3 | BM25 + dense + RRF + cross-encoder hybrid retriever | T2 | ✅ done (BM25 tested and measured) |
| T4 | Official SQuAD v2 EM/F1 metrics | — | ✅ done, tested |
| T5 | QA module: multi-passage answers, evidence sentence, abstain threshold, best model from `models/best.json` | T3, T4 | ✅ done, tested (logic) |
| T6 | `train_qa.py`: fine-tune on SQuAD v2 (MPS/CUDA/CPU), self-evaluation | T4 | ✅ written; **run on Mac** |
| T7 | `evaluate.py`: QA candidates, retrieval ablation, end-to-end, ROUGE; writes `best.json` | T5, T6 | ✅ written; retrieval measured; **rest runs on Mac** |
| T8 | Summarizer: BART map-reduce overview + TextRank cited key points | T2 | ✅ done (TextRank tested) |
| T9 | Agent routing (summary intent vs QA), multi-question input | T5, T8 | ✅ done, smoke-tested |
| T10 | Gradio UI: upload, summary, chat with citations, accuracy tab | T9 | ✅ done, serves HTTP 200 |
| T11 | `run_all.sh`: one-command install → test → train → evaluate → app | T6, T7, T10 | ✅ written |
| T12 | Fill the README results table with real numbers from `results.json` | T11 run | ⏳ after Mac run |
