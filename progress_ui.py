"""
progress_ui.py — The progress bars shown in the app (plain HTML, styled by PROGRESS_CSS).

    progress_html(0.43, "Summarizing", "Slides 1–12 of 26 done", eta_s=40)
"""
from __future__ import annotations

import html

PROGRESS_CSS = """
.dp-card {border:1px solid var(--da-line, #E2E5EA); border-radius:8px; padding:10px 12px;
          background:var(--da-surface, #fff); font-family:var(--da-sans, system-ui);}
.dp-head {display:flex; justify-content:space-between; align-items:baseline; gap:8px;}
.dp-title {font-weight:600; font-size:0.9rem; color:var(--da-ink, #1C2735);}
.dp-pct {font-weight:700; font-variant-numeric:tabular-nums; color:var(--da-blue, #2552B8);}
.dp-card.dp-done .dp-pct {color:var(--da-done, #2F7D4F);}
.dp-track {height:6px; border-radius:999px; background:var(--da-line, #E2E5EA); overflow:hidden; margin:8px 0 6px;}
.dp-fill {height:100%; border-radius:999px; background:var(--da-blue, #2552B8); transition:width .25s ease;}
.dp-card.dp-done .dp-fill {background:var(--da-done, #2F7D4F);}
.dp-busy .dp-fill {width:35% !important; animation:dp-slide 1.2s ease-in-out infinite;}
@keyframes dp-slide {0% {transform:translateX(-100%);} 100% {transform:translateX(290%);}}
.dp-detail {font-size:0.8rem; color:var(--da-slate, #5B6676); display:flex; justify-content:space-between; gap:8px;}
"""


def fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 1:
        return ""
    if seconds < 60:
        return f"about {int(round(seconds))} s left"
    return f"about {int(round(seconds / 60))} min left"


def progress_html(fraction: float | None, title: str, detail: str = "", eta_s: float | None = None) -> str:
    """fraction 0..1, or None for 'working, size unknown' (animated bar, no percentage)."""
    busy = fraction is None
    pct = 0 if busy else max(0, min(100, int(round(fraction * 100))))
    cls = "dp-card" + (" dp-busy" if busy else "") + (" dp-done" if pct == 100 else "")
    right = "" if busy else f"{pct}%"
    return (f'<div class="{cls}" role="progressbar" aria-valuemin="0" aria-valuemax="100"'
            f'{"" if busy else f" aria-valuenow={chr(34)}{pct}{chr(34)}"} aria-label="{html.escape(title)}">'
            f'<div class="dp-head"><span class="dp-title">{html.escape(title)}</span>'
            f'<span class="dp-pct">{right}</span></div>'
            f'<div class="dp-track"><div class="dp-fill" style="width:{pct}%"></div></div>'
            f'<div class="dp-detail"><span>{html.escape(detail)}</span><span>{fmt_eta(eta_s)}</span></div></div>')
