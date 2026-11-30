"""
ui.py — The look of Doc Assistant: theme, CSS and the HTML for each panel.

Design: a reading desk. Controls stay quiet in a sans-serif; what the user
reads (summary, answers) is set in a serif like a document page; every
citation ("Slide 7") is drawn as a highlighter mark, so where a fact came
from is the visual signature. Fonts are ones macOS already has, so the page
works offline.
"""
from __future__ import annotations

import html
import re

import gradio as gr

# --------------------------------------------------------------------- tokens
CSS = """
:root, .gradio-container {
  --da-paper:#F4F6FA; --da-surface:#FFFFFF; --da-ink:#141C27; --da-slate:#5B6676;
  --da-line:#E3E8F0; --da-blue:#2563EB; --da-blue-hover:#1D4ED8; --da-blue-soft:rgba(37,99,235,0.08);
  --da-mark:#FEF08A; --da-mark-ink:#713F12; --da-done:#16A34A;
  --da-shadow:0 1px 3px rgba(15,23,42,0.05), 0 4px 16px rgba(15,23,42,0.03);
  --da-serif: Charter, "Bitstream Charter", "Iowan Old Style", "Source Serif Pro", Georgia, serif;
  --da-sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif;
}
.dark, .dark .gradio-container {
  --da-paper:#0B0F17; --da-surface:#131A26; --da-ink:#F1F5F9; --da-slate:#94A3B8;
  --da-line:#1E293B; --da-blue:#60A5FA; --da-blue-hover:#93C5FD; --da-blue-soft:rgba(96,165,250,0.10);
  --da-mark:#854D0E; --da-mark-ink:#FEF08A; --da-done:#4ADE80;
  --da-shadow:0 2px 8px rgba(0,0,0,0.35);
}
body, .gradio-container { background:var(--da-paper) !important; }
.gradio-container { max-width:1320px !important; margin:0 auto !important; padding:16px 24px !important;
                    font-family:var(--da-sans) !important; color:var(--da-ink); }
footer { display:none !important; }

/* header */
.da-header { display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;
             padding:12px 4px 16px; border-bottom:1px solid var(--da-line); margin-bottom:14px; }
.da-brand { display:flex; align-items:center; gap:14px; }
.da-brand svg { flex:none; }
.da-name { font-size:1.45rem; font-weight:750; letter-spacing:-0.02em; color:var(--da-ink); line-height:1.15; }
.da-tag { color:var(--da-slate); font-size:0.88rem; margin-top:2px; }
.da-offline { display:inline-flex; align-items:center; gap:8px; color:var(--da-ink); font-size:0.8rem; font-weight:500;
              background:var(--da-surface); border:1px solid var(--da-line); padding:6px 12px; border-radius:999px;
              box-shadow:var(--da-shadow); }
.da-dot { width:8px; height:8px; border-radius:50%; background:var(--da-done); box-shadow:0 0 0 3px rgba(22,163,74,0.18); }

/* left rail: the document */
.da-rail { background:var(--da-surface) !important; border:1px solid var(--da-line) !important; border-radius:14px !important;
           padding:18px !important; gap:12px !important; box-shadow:var(--da-shadow) !important; }
.da-rail-title { font-size:0.85rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em;
                 color:var(--da-slate); margin:0 0 2px; }
.da-help { color:var(--da-slate); font-size:0.84rem; line-height:1.48; margin:0; }
.da-file { border-top:1px solid var(--da-line); padding-top:12px; }
.da-file-name { font-weight:600; color:var(--da-ink); word-break:break-word; }
.da-file-size { color:var(--da-slate); font-size:0.82rem; }
.da-stats { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; margin:10px 0 0; }
.da-stats div { background:var(--da-paper); border:1px solid var(--da-line); border-radius:8px; padding:8px 10px; }
.da-stats dt { color:var(--da-slate); font-size:0.72rem; text-transform:uppercase; letter-spacing:0.04em; }
.da-stats dd { margin:2px 0 0; font-weight:700; font-size:1.02rem; font-variant-numeric:tabular-nums; color:var(--da-ink); }
.da-error { color:#DC2626; font-size:0.88rem; }
.dark .da-error { color:#F87171; }
.da-rail button.primary { background:var(--da-blue) !important; border-color:var(--da-blue) !important; color:#fff !important;
                          font-weight:600 !important; border-radius:10px !important; padding:10px 14px !important; }
.da-rail button.primary:hover { background:var(--da-blue-hover) !important; }
.dark .da-rail button.primary { color:#0B0F17 !important; }

/* reading pane */
.da-pane { background:var(--da-surface) !important; border:1px solid var(--da-line) !important; border-radius:16px !important;
           padding:12px 24px 24px !important; box-shadow:var(--da-shadow) !important; }
.da-pane .tab-nav { border-bottom:1px solid var(--da-line) !important; margin-bottom:14px !important; gap:6px !important; }
.da-pane .tab-nav button { font-size:0.92rem !important; font-weight:600 !important; padding:9px 16px !important;
                           border-radius:8px 8px 0 0 !important; transition:color .15s ease, background .15s ease; }
.da-pane .tab-nav button.selected { color:var(--da-blue) !important; border-bottom:2px solid var(--da-blue) !important; }
.da-page { font-family:var(--da-sans); color:var(--da-ink); font-size:0.96rem; line-height:1.65; max-width:86ch; }
.da-page h2 { font-family:var(--da-sans); font-size:0.78rem; font-weight:750; text-transform:uppercase;
              letter-spacing:0.08em; color:var(--da-slate); margin:24px 0 12px; padding-bottom:6px;
              border-bottom:1px solid var(--da-line); }
.da-page h2:first-child { margin-top:6px; }
.da-overview { background:linear-gradient(135deg, var(--da-blue-soft), transparent 70%), var(--da-paper);
               border:1px solid var(--da-line); border-left:4px solid var(--da-blue); border-radius:12px;
               padding:16px 18px; font-family:var(--da-serif); font-size:1.03rem; line-height:1.68; }
.da-page p { margin:0 0 6px; }
.da-muted { color:var(--da-slate); font-style:italic; }
.da-topics-grid { display:flex; flex-direction:column; gap:12px; }
.da-topic-card { background:var(--da-paper); border:1px solid var(--da-line); border-radius:12px;
                 padding:14px 16px; transition:border-color .15s ease, box-shadow .15s ease; }
.da-topic-card:hover { border-color:var(--da-blue); box-shadow:0 2px 10px rgba(37,99,235,0.06); }
.da-topic-head { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:8px; }
.da-topic-left { display:flex; align-items:center; gap:10px; min-width:0; }
.da-topic-num { font-size:0.74rem; font-weight:750; color:var(--da-blue); background:var(--da-blue-soft);
                border-radius:6px; padding:2px 7px; font-variant-numeric:tabular-nums; flex:none; }
.da-topic-title { font-family:var(--da-sans); font-size:1.02rem; font-weight:700; color:var(--da-ink); margin:0; }
.da-sec-label { font-family:var(--da-sans); font-size:0.75rem; font-weight:650; color:var(--da-slate);
                background:var(--da-surface); border:1px solid var(--da-line); border-radius:999px;
                padding:3px 10px; white-space:nowrap; flex:none; }
.da-sec { display:grid; grid-template-columns:7.5rem 1fr; gap:6px 18px; padding:14px 0;
          border-bottom:1px solid var(--da-line); }
.da-sec:last-of-type { border-bottom:none; }
.da-examples { margin-top:10px; padding:10px 14px; border-left:3px solid var(--da-blue); background:var(--da-surface);
               border-radius:0 8px 8px 0; font-size:0.91rem; border-top:1px solid var(--da-line);
               border-right:1px solid var(--da-line); border-bottom:1px solid var(--da-line); }
.da-examples-label { font-family:var(--da-sans); font-size:0.7rem; font-weight:750; text-transform:uppercase;
                     letter-spacing:0.06em; color:var(--da-blue); margin-bottom:4px; }
.da-page ul.da-points, .da-topic-card ul, .da-sec ul { margin:0; padding-left:1.15rem; list-style:disc outside; }
.da-page ul.da-points li, .da-topic-card ul li, .da-sec ul li { list-style-type:disc; margin:3px 0 5px; padding-left:2px; }
.da-page li::marker { color:var(--da-blue); }
mark.da-cite, .da-chat mark { background:var(--da-mark); color:var(--da-mark-ink); font-family:var(--da-sans);
  font-size:0.75em; font-weight:650; padding:2px 8px; border-radius:999px; white-space:nowrap; margin-left:6px; }
.da-page details { margin-top:18px; font-family:var(--da-sans); background:var(--da-paper);
                   border:1px solid var(--da-line); border-radius:12px; padding:12px 16px; }
.da-page summary { cursor:pointer; font-weight:650; font-size:0.92rem; padding:2px 0; }
.da-page details ol { columns:2 18rem; column-gap:2rem; margin:10px 0 4px; padding-left:1.4rem; font-size:0.89rem; }
.da-empty { padding:44px 20px; color:var(--da-slate); font-family:var(--da-sans); max-width:56ch; margin:12px auto;
            text-align:center; background:var(--da-paper); border:1px dashed var(--da-line); border-radius:14px; }
.da-empty strong { display:block; color:var(--da-ink); font-size:1.12rem; margin:10px 0 6px; }
.da-steps { display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; margin-top:18px; text-align:left; }
.da-step { background:var(--da-surface); border:1px solid var(--da-line); border-radius:10px; padding:10px 12px;
           font-size:0.8rem; line-height:1.4; }
.da-step b { display:block; color:var(--da-blue); font-size:0.74rem; text-transform:uppercase;
             letter-spacing:0.05em; margin-bottom:2px; }

/* chat */
.da-chat { border:1px solid var(--da-line) !important; border-radius:12px !important; background:var(--da-paper) !important; }
.da-chat .message { font-family:var(--da-sans); font-size:0.95rem; line-height:1.6; }
.da-chat .message blockquote { border-left:3px solid var(--da-blue); background:var(--da-blue-soft);
                               border-radius:0 6px 6px 0; margin:8px 0; padding:6px 12px; color:var(--da-ink);
                               font-size:0.9rem; }
.da-suggest { gap:8px !important; margin-top:4px !important; }
.da-suggest button { background:var(--da-paper) !important; border:1px solid var(--da-line) !important;
  color:var(--da-ink) !important; font-weight:500 !important; font-size:0.83rem !important;
  text-align:left !important; justify-content:flex-start !important; border-radius:999px !important;
  padding:6px 12px !important; box-shadow:none !important; transition:all .15s ease; }
.da-suggest button:hover { border-color:var(--da-blue) !important; color:var(--da-blue) !important;
  background:var(--da-blue-soft) !important; }
button.da-clear { background:transparent !important; border:none !important; box-shadow:none !important;
  color:var(--da-slate) !important; font-weight:500 !important; width:auto !important; flex:none !important;
  align-self:flex-end; padding:4px 0 !important; }
button.da-clear:hover { color:var(--da-ink) !important; text-decoration:underline; }
.da-ask-row { background:var(--da-paper); border:1px solid var(--da-line); border-radius:12px; padding:6px 8px;
              margin-top:8px; transition:border-color .15s ease, box-shadow .15s ease; }
.da-ask-row:focus-within { border-color:var(--da-blue); box-shadow:0 0 0 3px var(--da-blue-soft); }
.da-ask-row textarea { background:transparent !important; border:none !important; box-shadow:none !important; }
.da-ask-row button.primary { background:var(--da-blue) !important; border-color:var(--da-blue) !important;
  color:#fff !important; border-radius:8px !important; font-weight:600 !important; }
.dark .da-ask-row button.primary { color:#0B0F17 !important; }

/* small screens */
@media (max-width: 720px) {
  .da-sec { grid-template-columns:1fr; }
  .da-stats { grid-template-columns:repeat(3, minmax(0,1fr)); }
}
@media (prefers-reduced-motion: reduce) { * { transition:none !important; animation:none !important; } }
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate,
    font=["-apple-system", "BlinkMacSystemFont", "Segoe UI", "system-ui", "sans-serif"],
    font_mono=["SF Mono", "Menlo", "monospace"], radius_size=gr.themes.sizes.radius_md,
).set(
    button_primary_background_fill="#2552B8", button_primary_background_fill_hover="#1D4499",
    button_primary_text_color="#FFFFFF", button_primary_background_fill_dark="#7EA2F5",
    button_primary_background_fill_hover_dark="#9DB8F8", button_primary_text_color_dark="#10151C",
    block_border_width="0px", block_shadow="none", block_background_fill="transparent",
    block_background_fill_dark="transparent",
)

LOGO = ('<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">'
        '<rect x="5" y="3" width="22" height="28" rx="3" fill="none" stroke="var(--da-ink)" stroke-width="2"/>'
        '<path d="M10 11h12M10 16h12M10 21h7" stroke="var(--da-slate)" stroke-width="2" stroke-linecap="round"/>'
        '<rect x="9" y="19" width="10" height="5" rx="1" fill="var(--da-mark)" opacity=".9"/></svg>')


def esc(text) -> str:
    return html.escape(str(text), quote=True)


# --------------------------------------------------------------------- header
def header_html(summary_model: str) -> str:
    return (f'<header class="da-header"><div class="da-brand">{LOGO}<div>'
            f'<div class="da-name">Doc Assistant</div>'
            f'<div class="da-tag">Summaries and cited answers for your PDFs and slide decks</div></div></div>'
            f'<div class="da-offline" title="Summary model: {esc(summary_model)}"><span class="da-dot"></span>'
            f'Runs on this computer, no cloud AI</div></header>')


# ------------------------------------------------------------- document rail
def doc_info_html(name: str | None = None, size: str = "", doc: dict | None = None, error: str | None = None,
                  reading: bool = False) -> str:
    if error:
        return (f'<div class="da-file"><div class="da-file-name">{esc(name or "File")}</div>'
                f'<p class="da-error">{esc(error)}</p></div>')
    if not name:
        return ('<p class="da-help">PDF, PowerPoint (.pptx) or older .ppt files. Tables and speaker notes '
                'are read too. Your file stays on this computer.</p>')
    if not doc:   # the file row above already shows the name and size
        return '<p class="da-help">Reading the file…</p>' if reading else ""
    unit = doc["label"].lower() + ("s" if doc["units"] != 1 else "")
    return ('<div class="da-file"><dl class="da-stats">'
            f'<div><dt>{esc(unit.capitalize())}</dt><dd>{doc["units"]:,}</dd></div>'
            f'<div><dt>Words</dt><dd>{doc["words"]:,}</dd></div>'
            f'<div><dt>Passages</dt><dd>{len(doc["chunks"]):,}</dd></div></dl></div>')


# ------------------------------------------------------------------ summary
def _cite(c: str) -> str:
    return f'<mark class="da-cite">{esc(c)}</mark>'


def summary_html(summary: dict | None) -> str:
    if not summary:
        return (
            '<div class="da-empty">'
            '<svg width="42" height="42" viewBox="0 0 34 34" aria-hidden="true">'
            '<rect x="5" y="3" width="22" height="28" rx="3" fill="none" stroke="var(--da-blue)" stroke-width="1.8"/>'
            '<path d="M10 11h12M10 16h12M10 21h7" stroke="var(--da-slate)" stroke-width="1.8" stroke-linecap="round"/></svg>'
            '<strong>Upload a document to begin</strong>'
            'Drop a PDF, PPT, or PPTX on the left. Doc Assistant extracts every slide or page, '
            'organizes topics with examples, and answers your questions with citations.'
            '<div class="da-steps">'
            '<div class="da-step"><b>1. Upload</b>PDF, PPTX or PPT parsed locally</div>'
            '<div class="da-step"><b>2. Summarize</b>Topics, summaries &amp; examples</div>'
            '<div class="da-step"><b>3. Ask</b>Grounded answers with citations</div>'
            '</div></div>'
        )
    out = ['<article class="da-page">', "<h2>Overview</h2>"]
    if summary.get("overview"):
        out.append(f'<div class="da-overview">{esc(summary["overview"])}</div>')
    elif summary.get("sections") or summary.get("topics"):
        out.append('<p class="da-muted">The overview is written once every section is summarised.</p>')
    else:
        out.append('<p class="da-muted">Reading the first slides…</p>')
    if summary.get("topics"):
        out.append('<h2>Topics &amp; breakdown</h2><div class="da-topics-grid">')
        for idx, t in enumerate(summary["topics"], 1):
            items = "".join(f"<li>{esc(b)}</li>" for b in t.get("summary", []))
            ex_html = ""
            if t.get("examples"):
                ex_items = "".join(f"<li>{esc(e)}</li>" for e in t["examples"])
                ex_html = f'<div class="da-examples"><div class="da-examples-label">Examples &amp; key details</div><ul>{ex_items}</ul></div>'
            out.append(
                f'<div class="da-topic-card">'
                f'<div class="da-topic-head">'
                f'<div class="da-topic-left"><span class="da-topic-num">{idx:02d}</span>'
                f'<div class="da-topic-title">{esc(t["topic"])}</div></div>'
                f'<div class="da-sec-label">{esc(t["label"])}</div></div>'
                f'<ul>{items}</ul>{ex_html}</div>'
            )
        out.append("</div>")
    elif summary.get("sections"):
        out.append("<h2>Section by section</h2>")
        for label, bullets in summary["sections"]:
            items = "".join(f"<li>{esc(b)}</li>" for b in bullets)
            out.append(f'<div class="da-sec"><div class="da-sec-label">{esc(label)}</div><ul>{items}</ul></div>')
    if summary.get("key_points"):
        out.append("<h2>Key points</h2><ul class=\"da-points\">")
        out += [f"<li>{esc(s)} {_cite(c)}</li>" for s, c in summary["key_points"]]
        out.append("</ul>")
    if summary.get("outline"):
        out.append(f"<details><summary>Slide outline ({len(summary['outline'])} slides)</summary><ol>")
        out += [f'<li value="{int(n)}">{esc(t)}</li>' for n, t in summary["outline"]]
        out.append("</ol></details>")
    if not any(summary.get(k) for k in ("overview", "sections", "key_points", "outline")):
        out.append('<p class="da-muted">No readable text was found in this document.</p>')
    out.append("</article>")
    return "".join(out)


# ---------------------------------------------------------------------- chat
def answer_markdown(res: dict) -> str:
    if not res.get("found"):
        return ("_Not in this document._ Try different words, or ask about something a slide names "
                "(a term, a date, a number).")
    if res.get("is_rag"):
        return (f"{res['answer']}\n\n> {res['evidence']}\n\n"
                f"<mark>{esc(res['citation'])}</mark> &nbsp;{res['score']:.0%} confidence")
    return (f"**{res['answer']}**\n\n> {res['evidence']}\n\n"
            f"<mark>{esc(res['citation'])}</mark> &nbsp;{res['score']:.0%} confidence")


_SKIP_TITLES = re.compile(r"^(thank|thanks|questions?|q ?& ?a|references?|bibliography|agenda|contents|outline|"
                          r"summary|conclusion|practice)\b", re.I)


def suggested_questions(titles: list, n: int = 3) -> list[str]:
    """Questions built from real slide titles, spread across the deck."""
    good = [t for _, t in titles[1:] if 2 <= len(t.split()) <= 7 and not _SKIP_TITLES.match(t)]
    if not good:
        return []
    picks = [good[round(i * (len(good) - 1) / max(1, n - 1))] for i in range(min(n, len(good)))]
    seen, out = set(), []
    for t in picks:
        if t not in seen:
            seen.add(t)
            out.append(f"What does the document say about {t.rstrip('.:')}?")
    return out


def search_results_html(query: str, hits: list[dict]) -> str:
    """Render exact keyword matches with highlighted terms and slide/page badges."""
    if not query or not query.strip():
        return '<div class="da-empty"><strong>Search inside document</strong>Type any word or phrase above to find every occurrence across all pages or slides.</div>'
    if not hits:
        return f'<div class="da-empty"><strong>No matches found</strong>“{esc(query)}” does not appear in this document.</div>'
    pat = re.compile(re.escape(query.strip()), re.I)
    cards = []
    for h in hits:
        escaped = esc(h["snippet"])
        highlighted = pat.sub(lambda m: f'<mark class="da-cite" style="margin-left:0">{m.group(0)}</mark>', escaped)
        badge = f'{h["citation"]} · {h["count"]}×' if h.get("count", 1) > 1 else h["citation"]
        cards.append(
            f'<div class="da-topic-card">'
            f'<div class="da-topic-head"><span class="da-sec-label">{esc(badge)}</span></div>'
            f'<p style="margin:0">{highlighted}</p></div>'
        )
    return f'<div class="da-page"><p class="da-muted">{len(hits)} matching passage(s) found</p><div class="da-topics-grid">{"".join(cards)}</div></div>'


def quiz_html(cards: list[dict]) -> str:
    """Render interactive study flashcards using <details> to reveal answers."""
    if not cards:
        return '<div class="da-empty"><strong>Study quiz</strong>Upload a document and click <b>Generate quiz</b> to create flashcards from the key concepts.</div>'
    items = []
    for idx, c in enumerate(cards, 1):
        cite = f' <mark class="da-cite">{esc(c["citation"])}</mark>' if c.get("citation") else ""
        items.append(
            f'<div class="da-topic-card">'
            f'<div class="da-topic-head"><div class="da-topic-left">'
            f'<span class="da-topic-num">Q{idx:02d}</span>'
            f'<div class="da-topic-title">{esc(c["question"])}</div></div></div>'
            f'<details style="margin-top:8px"><summary>Reveal answer</summary>'
            f'<p style="margin:8px 0 0">{esc(c["answer"])}{cite}</p></details></div>'
        )
    return f'<div class="da-page"><div class="da-topics-grid">{"".join(items)}</div></div>'
