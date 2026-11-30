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
  --da-paper:#F6F7F9; --da-surface:#FFFFFF; --da-ink:#1C2735; --da-slate:#5B6676;
  --da-line:#E2E5EA; --da-blue:#2552B8; --da-blue-hover:#1D4499; --da-mark:#F6D860; --da-mark-ink:#1C2735;
  --da-done:#2F7D4F;
  --da-serif: Charter, "Bitstream Charter", "Iowan Old Style", "Source Serif Pro", Georgia, serif;
  --da-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
}
.dark, .dark .gradio-container {
  --da-paper:#10151C; --da-surface:#18202A; --da-ink:#E6EAF0; --da-slate:#9AA4B2;
  --da-line:#2A3442; --da-blue:#7EA2F5; --da-blue-hover:#9DB8F8; --da-mark:#C9A93A; --da-mark-ink:#10151C;
  --da-done:#5FBF87;
}
body, .gradio-container { background:var(--da-paper) !important; }
.gradio-container { max-width:1280px !important; margin:0 auto !important; font-family:var(--da-sans) !important;
                    color:var(--da-ink); }
footer { display:none !important; }

/* header */
.da-header { display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;
             padding:14px 4px 18px; border-bottom:1px solid var(--da-line); margin-bottom:6px; }
.da-brand { display:flex; align-items:center; gap:12px; }
.da-brand svg { flex:none; }
.da-name { font-family:var(--da-serif); font-size:1.55rem; font-weight:700; letter-spacing:-0.01em; color:var(--da-ink);
           line-height:1.1; }
.da-tag { color:var(--da-slate); font-size:0.9rem; margin-top:2px; }
.da-offline { display:flex; align-items:center; gap:8px; color:var(--da-slate); font-size:0.85rem; }
.da-dot { width:8px; height:8px; border-radius:50%; background:var(--da-done); }

/* left rail: the document */
.da-rail { background:var(--da-surface) !important; border:1px solid var(--da-line) !important; border-radius:10px !important;
           padding:16px !important; gap:12px !important; }
.da-rail-title { font-size:0.95rem; font-weight:650; color:var(--da-ink); margin:0 0 2px; }
.da-help { color:var(--da-slate); font-size:0.85rem; line-height:1.45; margin:0; }
.da-file { border-top:1px solid var(--da-line); padding-top:12px; }
.da-file-name { font-weight:600; color:var(--da-ink); word-break:break-word; }
.da-file-size { color:var(--da-slate); font-size:0.82rem; }
.da-stats { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; margin:10px 0 0; }
.da-stats div { border:1px solid var(--da-line); border-radius:6px; padding:6px 8px; }
.da-stats dt { color:var(--da-slate); font-size:0.75rem; }
.da-stats dd { margin:0; font-weight:650; font-variant-numeric:tabular-nums; color:var(--da-ink); }
.da-error { color:#B42318; font-size:0.88rem; }
.dark .da-error { color:#F97066; }
.da-rail button.primary { background:var(--da-blue) !important; border-color:var(--da-blue) !important; color:#fff !important; }
.da-rail button.primary:hover { background:var(--da-blue-hover) !important; }
.dark .da-rail button.primary { color:#10151C !important; }

/* reading pane */
.da-pane { background:var(--da-surface) !important; border:1px solid var(--da-line) !important; border-radius:10px !important;
           padding:6px 18px 18px !important; }
.da-pane .tab-nav button { font-size:0.95rem; }
.da-page { font-family:var(--da-serif); color:var(--da-ink); font-size:1.03rem; line-height:1.62; max-width:78ch; }
.da-page h2 { font-family:var(--da-sans); font-size:0.98rem; font-weight:650; color:var(--da-ink);
              margin:22px 0 8px; padding-bottom:6px; border-bottom:1px solid var(--da-line); }
.da-page h2:first-child { margin-top:8px; }
.da-page p { margin:0 0 6px; }
.da-muted { color:var(--da-slate); font-style:italic; }
.da-sec { display:grid; grid-template-columns:7.5rem 1fr; gap:4px 16px; padding:12px 0;
          border-bottom:1px dashed var(--da-line); }
.da-sec:last-of-type { border-bottom:none; }
.da-sec-label { font-family:var(--da-sans); font-size:0.8rem; font-weight:600; color:var(--da-slate); padding-top:4px; }
.da-topic-title { font-family:var(--da-sans); font-size:0.98rem; font-weight:700; color:var(--da-ink); margin:0 0 6px; }
.da-examples { margin-top:8px; padding:8px 12px; border-left:3px solid var(--da-blue); background:rgba(37,82,184,0.05);
               border-radius:0 6px 6px 0; font-size:0.93rem; }
.da-examples-label { font-family:var(--da-sans); font-size:0.75rem; font-weight:700; text-transform:uppercase;
                     letter-spacing:0.04em; color:var(--da-blue); margin-bottom:4px; }
.da-page ul.da-points, .da-sec ul { margin:0; padding-left:1.1rem; list-style:disc outside; }
.da-page ul.da-points li, .da-sec ul li { list-style-type:disc; margin:2px 0 4px; padding-left:2px; }
.da-page li::marker { color:var(--da-slate); }
mark.da-cite, .da-chat mark { background:var(--da-mark); color:var(--da-mark-ink); font-family:var(--da-sans);
  font-size:0.78em; font-weight:600; padding:1px 6px; border-radius:3px; white-space:nowrap; margin-left:4px; }
.da-page details { margin-top:18px; font-family:var(--da-sans); }
.da-page summary { cursor:pointer; font-weight:650; font-size:0.98rem; padding:6px 0; }
.da-page details ol { font-family:var(--da-serif); columns:2 18rem; column-gap:2rem; margin:6px 0 0; }
.da-empty { padding:48px 8px; color:var(--da-slate); font-family:var(--da-sans); max-width:52ch; }
.da-empty strong { display:block; color:var(--da-ink); font-size:1.05rem; margin-bottom:4px; }

/* chat */
.da-chat .message { font-family:var(--da-serif); font-size:1rem; line-height:1.55; }
.da-chat .message blockquote { border-left:3px solid var(--da-line); margin:6px 0; padding-left:10px; color:var(--da-slate); }
.da-suggest { gap:8px !important; }
.da-suggest button { background:transparent !important; border:1px solid var(--da-line) !important; color:var(--da-ink) !important;
  font-weight:500 !important; font-size:0.84rem !important; text-align:left !important; justify-content:flex-start !important;
  box-shadow:none !important; }
.da-suggest button:hover { border-color:var(--da-blue) !important; color:var(--da-blue) !important; }
button.da-clear { background:transparent !important; border:none !important; box-shadow:none !important;
  color:var(--da-slate) !important; font-weight:500 !important; width:auto !important; flex:none !important;
  align-self:flex-end; padding:4px 0 !important; }
button.da-clear:hover { color:var(--da-ink) !important; text-decoration:underline; }
.da-ask-row button.primary { background:var(--da-blue) !important; border-color:var(--da-blue) !important; color:#fff !important; }
.dark .da-ask-row button.primary { color:#10151C !important; }

/* accuracy */
.da-acc { font-size:0.95rem; }
.da-acc table { font-variant-numeric:tabular-nums; }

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
        return ('<div class="da-empty"><strong>No summary yet</strong>Upload a document to start. '
                'Its summary is written straight away and appears here, a few slides at a time.</div>')
    out = ['<article class="da-page">', "<h2>Overview</h2>"]
    if summary.get("overview"):
        out.append(f"<p>{esc(summary['overview'])}</p>")
    elif summary.get("sections"):
        out.append('<p class="da-muted">The overview is written once every section is summarised.</p>')
    else:
        out.append('<p class="da-muted">Reading the first slides…</p>')
    if summary.get("topics"):
        out.append("<h2>Topics &amp; breakdown</h2>")
        for t in summary["topics"]:
            items = "".join(f"<li>{esc(b)}</li>" for b in t.get("summary", []))
            ex_html = ""
            if t.get("examples"):
                ex_items = "".join(f"<li>{esc(e)}</li>" for e in t["examples"])
                ex_html = f'<div class="da-examples"><div class="da-examples-label">Examples &amp; key details</div><ul>{ex_items}</ul></div>'
            out.append(
                f'<div class="da-sec"><div class="da-sec-label">{esc(t["label"])}</div>'
                f'<div><div class="da-topic-title">{esc(t["topic"])}</div><ul>{items}</ul>{ex_html}</div></div>'
            )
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
