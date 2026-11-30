"""
app.py — Doc Assistant web UI (Gradio).

Upload a PDF / PPT / PPTX → read a summary with key points → ask any number
of questions (one per line). Every answer cites the page or slide it came
from. Runs fully offline once the models are downloaded; no external APIs.

    python app.py      →  open http://127.0.0.1:7860
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

import gradio as gr

from agent import DocAgent
from progress_ui import PROGRESS_CSS, progress_html
from summarize import DEFAULT_LLM
from ui import (CSS, THEME, answer_markdown, doc_info_html, header_html, quiz_html,
                search_results_html, suggested_questions, summary_html)

HERE = os.path.dirname(os.path.abspath(__file__))
agent = DocAgent()  # loads models once, shared by all sessions


# ----------------------------------------------------------------- helpers
def format_summary(summary: dict) -> str:
    md = []
    if summary.get("overview"):
        md += ["### Overview", summary["overview"], ""]
    elif not summary.get("done", True):
        md += ["_Writing the summary, a few sections at a time…_", ""]
    if summary.get("topics"):
        md += ["### Topics & breakdown"]
        for t in summary["topics"]:
            md += [f"#### {t['topic']} ({t['label']})"]
            md += [f"- {b}" for b in t.get("summary", [])]
            if t.get("examples"):
                md += ["", "**Examples & key details:**"] + [f"- {e}" for e in t["examples"]]
            md += [""]
    elif summary.get("sections"):
        md += ["### Section by section"]
        for label, bullets in summary["sections"]:
            md += [f"**{label}**"] + [f"- {b}" for b in bullets] + [""]
    if summary.get("key_points"):
        md += ["### Key points"] + [f"- {s} *({c})*" for s, c in summary["key_points"]] + [""]
    if summary.get("outline"):
        md += ["### Slide outline"] + [f"{n}. {t}" for n, t in summary["outline"]]
    return "\n".join(md) or "_No text found in this document._"


def export_summary_md(doc) -> str | None:
    """Write the current document's summary to a temporary Markdown file for download."""
    if not doc or not doc.get("summary"):
        return None
    import tempfile
    base = os.path.splitext(os.path.basename(doc["path"]))[0]
    path = os.path.join(tempfile.gettempdir(), f"{base}_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {base} — Summary\n\n" + format_summary(doc["summary"]) + "\n")
    return path


def export_chat_md(history: list[dict] | None, doc) -> str | None:
    """Write the current Q&A conversation to a temporary Markdown file for download."""
    if not history:
        return None
    import tempfile
    base = os.path.splitext(os.path.basename(doc["path"]))[0] if doc else "document"
    path = os.path.join(tempfile.gettempdir(), f"{base}_chat.md")
    lines = [f"# {base} — Q&A Transcript", ""]
    for msg in history:
        role = "You" if msg.get("role") == "user" else "Doc Assistant"
        lines += [f"### {role}", str(msg.get("content", "")), ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def on_search(query: str, doc) -> str:
    if not doc:
        return search_results_html("", [])
    return search_results_html(query, agent.search(doc, query))


def on_quiz(doc) -> str:
    if not doc:
        return quiz_html([])
    return quiz_html(agent.generate_quiz(doc, n=5))


# --------------------------------------------------------------- callbacks
def _in_background(fn):
    """Run fn in a thread so the UI can keep updating the progress bar meanwhile."""
    box = {"result": None, "error": None}

    def run():
        try:
            box["result"] = fn()
        except Exception as e:  # shown to the user below
            box["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def _eta(started: float, fraction: float) -> float | None:
    if fraction < 0.05:
        return None
    elapsed = time.time() - started
    return elapsed / fraction * (1 - fraction)


def _size(path: str) -> str:
    n = os.path.getsize(path)
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, round(n / 1e3))} KB"


def _suggestion_updates(questions: list[str]) -> list:
    return [gr.update(value=questions[i], visible=True) if i < len(questions) else gr.update(visible=False)
            for i in range(3)]


def on_upload(file, state):
    off, on = gr.update(interactive=False), gr.update(interactive=True)
    hidden = _suggestion_updates([])
    if file is None:
        yield (None, doc_info_html(), summary_html(None), [], "", "", on, *hidden)
        return
    path = file if isinstance(file, str) else file.name
    name, size = os.path.basename(path), _size(path)
    # The browser-to-app transfer is done when this runs (Gradio shows its own bar for it):
    # the first 10% is that transfer, then reading pages/slides and indexing fill the rest.
    prog = {"f": 0.0, "msg": "Upload received, opening the file…"}

    def report(f, msg):
        prog["f"], prog["msg"] = f, msg
    t, box = _in_background(lambda: agent.load(path, progress=report))
    started = time.time()
    while t.is_alive():
        f = 0.1 + 0.9 * prog["f"]
        yield (None, doc_info_html(name, size, reading=True), summary_html(None), [],
               progress_html(f, "Reading the file", prog["msg"], _eta(started, prog["f"])), "", off, *hidden)
        time.sleep(0.2)
    if box["error"] is not None:
        yield (None, doc_info_html(name, size, error=f"Could not read this file: {box['error']}"),
               summary_html(None), [], "", "", on, *hidden)
        return
    doc = box["result"]
    unit = doc["label"].lower()
    agent.start_summary(doc)  # summarise in the background straight away
    yield (doc, doc_info_html(name, size, doc), summary_html(None), [],
           progress_html(1.0, "Ready", f"All {doc['units']} {unit}s read. The summary is being written."),
           "", on, *_suggestion_updates(suggested_questions(doc["titles"])))


def on_summarize(doc):
    idle, busy = gr.update(interactive=True), gr.update(interactive=False)
    to_summary = gr.Tabs(selected="summary")
    if not doc:
        yield summary_html(None), "", idle, to_summary
        return
    unit_name = doc["label"].lower()
    if doc["summary"] is not None:
        yield (summary_html(doc["summary"]),
               progress_html(1.0, "Summary complete", f"All {doc['units']} {unit_name}s summarised"), idle, to_summary)
        return
    started = None
    for partial in agent.summarize_iter(doc):
        if partial is None:  # the summary model is still loading
            yield (summary_html(None), progress_html(None, "Preparing the summary model",
                                                     "First time only: downloads it once, then it loads in seconds"),
                   busy, to_summary)
            continue
        pr = partial.get("progress") or {"done": 1, "total": 1, "covered": doc["units"],
                                          "units": doc["units"], "unit": doc["label"], "next": None}
        frac = pr["done"] / pr["total"]
        u = pr["unit"].lower()
        if partial.get("done"):
            bar = progress_html(1.0, "Summary complete", f"All {pr['units']} {u}s summarised")
        else:
            if started is None:
                started = time.time()
            if pr["next"] == "overview":
                detail = f"All {pr['units']} {u}s summarised, writing the overview"
            else:
                detail = f"{pr['covered']} of {pr['units']} {u}s done, now {pr['next']}"
            bar = progress_html(frac, "Summarizing", detail, _eta(started, frac) if pr["done"] else None)
        yield summary_html(partial), bar, (idle if partial.get("done") else busy), to_summary
    yield gr.update(), gr.update(), idle, to_summary


def on_ask(message, history, doc):
    history = history or []
    message = (message or "").strip()
    if not message:
        return "", history
    prior_history = list(history)
    history.append({"role": "user", "content": message})
    if not doc:
        history.append({"role": "assistant", "content": "Upload a PDF or PowerPoint on the left first, then ask again."})
        return "", history
    questions = [q.strip() for q in re.split(r"\n+", message) if q.strip()]
    parts = []
    for q in questions:
        res = agent.ask(doc, q, history=prior_history)
        body = format_summary(res["summary"]) if res.get("summary") else answer_markdown(res)
        parts.append(f"**Q: {q}**\n\n{body}" if len(questions) > 1 else body)
    history.append({"role": "assistant", "content": "\n\n---\n\n".join(parts)})
    return "", history


# ---------------------------------------------------------------------- UI
FOOTER = ('<p class="da-help" style="padding:14px 4px">Summaries by a Qwen2.5 model, answers by DeBERTa-v3 trained on '
          'SQuAD 2.0 with span voting, search by bge-base + BM25 hybrid with a 12-layer MiniLM reranker. Everything '
          'runs on this computer; documents are never uploaded anywhere.</p>')

with gr.Blocks(title="Doc Assistant", theme=THEME, css=CSS + PROGRESS_CSS) as demo:
    doc_state = gr.State(None)
    gr.HTML(header_html(DEFAULT_LLM))
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=300, elem_classes="da-rail"):
            gr.HTML('<div class="da-rail-title">Document</div>')
            file_in = gr.File(label="Drop a PDF or PowerPoint here", file_types=[".pdf", ".ppt", ".pptx"], height=140)
            upload_bar = gr.HTML()
            doc_info = gr.HTML(doc_info_html())
            sum_btn = gr.Button("Summarize document", variant="primary")
            export_btn = gr.DownloadButton("Export summary (.md)", variant="secondary", size="sm", visible=False)
            summary_bar = gr.HTML()
        with gr.Column(scale=8, elem_classes="da-pane"):
            with gr.Tabs() as tabs:
                with gr.Tab("Summary", id="summary"):
                    summary_view = gr.HTML(summary_html(None))
                with gr.Tab("Ask questions", id="ask"):
                    chat = gr.Chatbot(type="messages", height=450, show_label=False, allow_tags=False,
                                      elem_classes="da-chat",
                                      placeholder="Answers come only from your document and name the slide or "
                                                  "page they came from.")
                    with gr.Row(elem_classes="da-ask-row", equal_height=True):
                        q_in = gr.Textbox(placeholder="Ask about the document or follow up. Multiple questions? One per line.",
                                          lines=1, max_lines=6, show_label=False, container=False, scale=8)
                        ask_btn = gr.Button("Ask", variant="primary", scale=1, min_width=90)
                    with gr.Row(elem_classes="da-suggest"):
                        suggestions = [gr.Button(visible=False, size="sm", variant="secondary") for _ in range(3)]
                    with gr.Row():
                        export_chat_btn = gr.DownloadButton("Export chat (.md)", size="sm", variant="secondary")
                        clear_btn = gr.Button("Clear conversation", size="sm", variant="secondary", elem_classes="da-clear")
                with gr.Tab("Search document", id="search"):
                    with gr.Row(elem_classes="da-ask-row", equal_height=True):
                        search_in = gr.Textbox(placeholder="Search exact word or phrase (e.g. GloVe, loss function)…",
                                               lines=1, show_label=False, container=False, scale=8)
                        search_btn = gr.Button("Search", variant="primary", scale=1, min_width=90)
                    search_view = gr.HTML(search_results_html("", []))
                with gr.Tab("Study quiz", id="quiz"):
                    quiz_btn = gr.Button("Generate 5 flashcards", variant="primary", size="sm")
                    quiz_view = gr.HTML(quiz_html([]))
    gr.HTML(FOOTER)

    upload_outputs = [doc_state, doc_info, summary_view, chat, upload_bar, summary_bar, sum_btn, *suggestions]
    # .upload fires once per file (.change fired twice, re-reading the file and emptying the state meanwhile)
    file_in.upload(on_upload, [file_in, doc_state], upload_outputs, show_progress="hidden")
    file_in.clear(lambda: (None, doc_info_html(), summary_html(None), [], "", "", gr.update(interactive=True),
                           *_suggestion_updates([])), outputs=upload_outputs)
    sum_btn.click(on_summarize, doc_state, [summary_view, summary_bar, sum_btn, tabs], show_progress="hidden").then(
        lambda d: gr.update(value=export_summary_md(d), visible=bool(d and d.get("summary"))),
        doc_state, export_btn,
    )
    q_in.submit(on_ask, [q_in, chat, doc_state], [q_in, chat]).then(
        lambda h, d: export_chat_md(h, d), [chat, doc_state], export_chat_btn
    )
    ask_btn.click(on_ask, [q_in, chat, doc_state], [q_in, chat]).then(
        lambda h, d: export_chat_md(h, d), [chat, doc_state], export_chat_btn
    )
    for b in suggestions:
        b.click(lambda q, h, d: on_ask(q, h, d)[1], [b, chat, doc_state], chat).then(
            lambda h, d: export_chat_md(h, d), [chat, doc_state], export_chat_btn
        )
    clear_btn.click(lambda: [], outputs=chat)
    search_in.submit(on_search, [search_in, doc_state], search_view)
    search_btn.click(on_search, [search_in, doc_state], search_view)
    quiz_btn.click(on_quiz, doc_state, quiz_view)

if __name__ == "__main__":
    agent.warm_up()  # load the models in the background while the page opens
    # samples/ holds test documents; served only to this computer (127.0.0.1)
    demo.queue().launch(allowed_paths=[os.path.join(HERE, "samples")])
