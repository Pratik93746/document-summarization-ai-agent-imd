"""
summarize.py — Document summarisation whose length grows with the document.

The document is split into sections of a few slides or pages each. Every
section gets its own bullet-point summary, then one overview is written from
those. On top of that come cited key points (TextRank) and, for slide decks,
a slide-by-slide outline of titles. Nothing is squeezed into one short paragraph.

Engines (all local, no API):
  * "llm"  : a small instruction-tuned model, Qwen2.5-1.5B-Instruct by default.
             Best on slide bullets; told to use only facts from the text.
  * "bart" : facebook/bart-large-cnn (news summariser), the fallback.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter

import numpy as np

from extract import split_sentences
from retriever import tokenize

DEFAULT_SUMMARIZER = "facebook/bart-large-cnn"


# ------------------------------------------------------------------ TextRank
def _tfidf_matrix(sentences: list[str]) -> np.ndarray:
    toks = [tokenize(s) for s in sentences]
    vocab = {t: i for i, t in enumerate(sorted({t for ts in toks for t in ts}))}
    df = Counter(t for ts in toks for t in set(ts))
    n = len(sentences)
    m = np.zeros((n, max(len(vocab), 1)))
    for i, ts in enumerate(toks):
        for t, c in Counter(ts).items():
            m[i, vocab[t]] = c * math.log(1 + n / df[t])
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def textrank_scores(sentences: list[str], damping: float = 0.85, iters: int = 50) -> np.ndarray:
    m = _tfidf_matrix(sentences)
    sim = m @ m.T
    np.fill_diagonal(sim, 0)
    rows = sim.sum(axis=1, keepdims=True)
    trans = sim / np.where(rows == 0, 1, rows)
    n = len(sentences)
    r = np.ones(n) / n
    for _ in range(iters):
        r = (1 - damping) / n + damping * trans.T @ r
    return r


def textrank_summary(text: str, n_sentences: int = 5) -> list[str]:
    sents = [s for s in split_sentences(text) if len(s.split()) >= 4]
    if len(sents) <= n_sentences:
        return sents
    top = sorted(np.argsort(-textrank_scores(sents))[:n_sentences])
    return [sents[i] for i in top]


def _is_table_or_noise(s: str) -> bool:
    """True for raw table rows ('a | b | c | d') or bare equation fragments."""
    if s.count("|") >= 2:
        return True
    if re.search(r"_{2,}|—{3,}|-{4,}", s):
        return True
    alpha = sum(c.isalpha() for c in s)
    return alpha < max(8, len(s) * 0.35)


def _clean_markdown_math(text: str) -> str:
    """Strip stray markdown bolding and LaTeX delimiters so plain HTML reads cleanly."""
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    text = text.replace("**", "")
    # Unwrap \( ... \) and \[ ... \] and \text{...}
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    text = text.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    text = text.replace(r"\cdot", "·").replace(r"\times", "×").replace(r"\sum", "Σ")
    return re.sub(r"\s+", " ", text).strip()


def key_points(chunks, n: int = 7) -> list[tuple[str, str]]:
    """[(sentence, "Page 3"), ...] in document order, near-duplicates and table noise removed."""
    sents, cites = [], []
    for c in chunks:
        for s in split_sentences(c.text):
            if 6 <= len(s.split()) <= 60 and not _is_table_or_noise(s) and s not in sents:
                sents.append(s)
                cites.append(c.citation)
    if not sents:
        return []
    scores = textrank_scores(sents)
    chosen: list[int] = []
    mat = _tfidf_matrix(sents)
    for i in np.argsort(-scores):
        if all(float(mat[i] @ mat[j]) < 0.6 for j in chosen):  # skip near-duplicates
            chosen.append(int(i))
        if len(chosen) == n:
            break
    return [(sents[i], cites[i]) for i in sorted(chosen)]


def n_key_points(n_units: int) -> int:
    """7 key points for short documents, up to 20 for long ones (about one per two pages/slides)."""
    return min(20, max(7, math.ceil(n_units / 2)))


def group_sections(chunks, target_words: int | None = None, max_units: int | None = None) -> list[dict]:
    """Consecutive pages/slides packed into sections of roughly target_words words,
    and at most max_units slides (4) or pages (3) each, so nothing is squeezed too hard.

    Returns [{"label": "Slides 1–4", "start": 1, "end": 4, "text": ...}] covering every unit in order.
    """
    units: dict[int, list[str]] = {}
    label = chunks[0].label if chunks else "Page"
    for c in chunks:
        units.setdefault(c.number, []).append(c.text)
    nums = sorted(units)
    texts = {n: " ".join(units[n]) for n in nums}
    total = sum(len(t.split()) for t in texts.values())
    target = target_words or min(500, max(150, total // 8))
    max_units = max_units or (4 if label == "Slide" else 3)
    sections, cur = [], []
    for n in nums:
        cur.append(n)
        if sum(len(texts[m].split()) for m in cur) >= target or len(cur) >= max_units:
            sections.append(cur)
            cur = []
    if cur:
        if sections and len(cur) == 1 and sum(len(texts[m].split()) for m in cur) < target / 3:
            sections[-1].extend(cur)          # fold a tiny tail into the last section
        else:
            sections.append(cur)
    out = []
    for sec in sections:
        name = f"{label}s {sec[0]}–{sec[-1]}" if len(sec) > 1 else f"{label} {sec[0]}"
        out.append({"label": name, "start": sec[0], "end": sec[-1], "text": " ".join(texts[m] for m in sec)})
    return out


_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")


def parse_bullets(text: str) -> list[str]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    bullets = [m.group(1).strip() for ln in lines if (m := _BULLET.match(ln))]
    if bullets:
        return bullets
    return [s for s in split_sentences(text) if len(s.split()) >= 3]


# ------------------------------------------------------ faithfulness checks
def _stem(w: str) -> str:
    for suf in ("ing", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def _content(text: str) -> set[str]:
    return {_stem(t) for t in tokenize(text)}


def support(claim: str, source_words: set[str]) -> float:
    """Share of the claim's content words that occur in the source text."""
    words = _content(claim)
    return len(words & source_words) / len(words) if words else 0.0


def _pairs(text: str) -> set[tuple[str, str]]:
    seq = [_stem(t) for t in tokenize(text)]
    return set(zip(seq, seq[1:]))


def is_supported(claim: str, source_words: set[str], source_pairs: set, min_support: float = 0.8) -> bool:
    """Every word pair of the claim must appear in the source (one may be missing in long claims).

    Word-level overlap alone lets through swaps like "even number of ones" when the
    text says "even number of zeros"; checking adjacent word pairs catches them.
    """
    if support(claim, source_words) < min_support:
        return False
    pairs = _pairs(claim)
    missing = len(pairs - source_pairs)
    return missing <= (1 if len(pairs) >= 8 else 0)


def clean_bullets(bullets: list[str], source: str, max_n: int = 5, min_support: float = 0.8,
                  min_words: int = 4, fallback_n: int = 3) -> list[str]:
    """Keep only bullets the source text supports; drop fragments, table noise, and repeats.

    If fewer than fallback_n survive, fill up with the section's own key sentences
    (TextRank), skipping raw table rows.
    """
    src, src_pairs = _content(source), _pairs(source)
    kept: list[str] = []

    def is_repeat(b):
        w = _content(b)
        return any(len(w & _content(k)) / max(1, len(w | _content(k))) >= 0.6 for k in kept)

    for b in bullets:
        b = _clean_markdown_math(b).rstrip(" -:")
        if (len(b.split()) < min_words or is_title_like(b) or _is_table_or_noise(b)
                or not is_supported(b, src, src_pairs, min_support) or is_repeat(b)):
            continue
        kept.append(b)
        if len(kept) == max_n:
            break
    if len(kept) < fallback_n:
        candidates = [x for x in textrank_summary(source, fallback_n + 6)
                      if len(x.split()) >= 6 and not is_title_like(x) and not _is_table_or_noise(x)]
        for sent in candidates:            # the section's own key sentences, never invented
            if len(kept) >= fallback_n:
                break
            if not is_repeat(sent):
                kept.append(sent)
    return kept


def is_title_like(text: str) -> bool:
    """A bare slide title ("How a DFA Computes.") rather than a statement."""
    words = [w for w in re.findall(r"[A-Za-z][\w'-]*", text)]
    if not words or len(words) > 6 or re.search(r"\d", text):
        return False
    caps = sum(w[0].isupper() for w in words)
    return caps / len(words) >= 0.75


def trim_to_sentence(text: str) -> str:
    """Drop a final sentence that was cut off by the length limit."""
    text = " ".join(text.split())
    if not text or text[-1] in ".!?":
        return text
    cut = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
    return text[: cut + 1] if cut > 0 else text


# --------------------------------------------------------------- engines
SMALL_LLM, LARGE_LLM = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"


def total_ram_bytes() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 8 * 2**30


def choose_llm(ram_bytes: int | None = None) -> str:
    """0.5B (~1 GB) on machines with up to 12 GB of memory, 1.5B (~3 GB) on bigger ones."""
    return SMALL_LLM if (ram_bytes or total_ram_bytes()) <= 12 * 2**30 else LARGE_LLM


DEFAULT_LLM = choose_llm()

# ------------------------------------------------------------ summary cache
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "doc-assistant", "summaries")
SUMMARY_VERSION = 4   # bump when the way summaries are made changes, so old cached ones are ignored


def _cache_path(file_hash: str, model: str) -> str:
    return os.path.join(CACHE_DIR, f"v{SUMMARY_VERSION}-{file_hash}-{re.sub(r'[^A-Za-z0-9]+', '_', model)}.json")


def cache_get(file_hash: str, model: str) -> dict | None:
    try:
        with open(_cache_path(file_hash, model)) as f:
            out = json.load(f)
        out["sections"] = [tuple(x) for x in out.get("sections", [])]
        out["key_points"] = [tuple(x) for x in out.get("key_points", [])]
        out["outline"] = [tuple(x) for x in out.get("outline", [])]
        return out
    except (OSError, ValueError):
        return None


def cache_put(file_hash: str, model: str, summary: dict) -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(_cache_path(file_hash, model), "w") as f:
            json.dump(summary, f)
    except OSError:
        pass
SYSTEM = ("You are a clear, organized study and document assistant like ChatGPT or Gemini. "
          "Use ONLY facts stated in the provided text. Never invent models, terms, or numbers not in the text. "
          "Write in plain, readable English without LaTeX markup (no \\( or \\) or \\text).")
SECTION_PROMPT = ("Organize {label} of this {kind} clearly for a reader.\n"
                  "Use this exact format:\n"
                  "Topic: <3 to 7 word title of what these slides/pages cover>\n"
                  "Summary:\n"
                  "- <2 to 4 clear, complete-sentence bullet points explaining the main concept>\n"
                  "Examples:\n"
                  "- <1 to 2 concrete examples, formulas, or numbers from the text, or 'None' if none>\n\n"
                  "TEXT:\n{text}")
OVERVIEW_PROMPT = ("Below are topic summaries of a {kind} with {n} {unit}s. Write a clear 3 to 5 sentence "
                   "overview explaining what this document is about, its main topic, and key takeaways. "
                   "Use plain prose only, no bullet points, no LaTeX.\n\nSECTION SUMMARIES:\n{parts}")


def parse_structured_section(raw: str, source: str, fallback_topic: str) -> dict:
    """Parse 'Topic: ... / Summary: ... / Examples: ...' from LLM output."""
    topic = ""
    summary_lines: list[str] = []
    example_lines: list[str] = []
    mode = "summary"

    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("topic:"):
            topic = _clean_markdown_math(s.split(":", 1)[1]).strip(" -:")
            continue
        if low.startswith("summary:"):
            mode = "summary"
            rest = s.split(":", 1)[1].strip()
            if rest:
                summary_lines.append(rest)
            continue
        if low.startswith("example"):
            mode = "examples"
            rest = s.split(":", 1)[1].strip() if ":" in s else ""
            if rest and rest.lower() not in ("none", "n/a", "none."):
                example_lines.append(rest)
            continue
        m = _BULLET.match(s)
        item = m.group(1).strip() if m else s
        if mode == "examples":
            if item.lower() not in ("none", "n/a", "none."):
                example_lines.append(item)
        else:
            summary_lines.append(item)

    cleaned_summary = clean_bullets(summary_lines, source, max_n=4, min_support=0.5, fallback_n=2)
    cleaned_examples = [
        _clean_markdown_math(e) for e in example_lines
        if len(e.split()) >= 3 and support(e, _content(source)) >= 0.4
    ][:2]
    return {
        "topic": topic or fallback_topic,
        "summary": cleaned_summary,
        "examples": cleaned_examples,
    }


class LocalLLM:
    """A small chat model run locally with transformers (Apple GPU, CUDA or CPU)."""

    def __init__(self, name: str = DEFAULT_LLM):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(self.device).eval()

    def generate(self, prompt: str, max_new_tokens: int = 200) -> str:
        return self.generate_batch([prompt], max_new_tokens)[0]

    def generate_batch(self, prompts: list[str], max_new_tokens: int = 160) -> list[str]:
        """Several prompts in one pass: on a GPU this costs about the same time as one."""
        texts = [self.tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                               {"role": "user", "content": p}],
                                              add_generation_prompt=True, tokenize=False) for p in prompts]
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.15, no_repeat_ngram_size=4,
                                      pad_token_id=self.tok.pad_token_id)
        n = enc["input_ids"].shape[1]
        return [self.tok.decode(row[n:], skip_special_tokens=True).strip() for row in out]


class Summarizer:
    def __init__(self, model_name: str | None = None, engine: str | None = None):
        from qa import HERE, best_models
        import os
        best = best_models()
        if model_name and engine is None:
            from transformers import AutoConfig
            engine = "bart" if getattr(AutoConfig.from_pretrained(model_name), "is_encoder_decoder", False) else "llm"
        self.engine = engine or best.get("summarizer_engine", "llm")
        self.batch = 4 if self.engine == "llm" else 1
        name = model_name or (best.get("summarizer_llm", DEFAULT_LLM) if self.engine == "llm"
                              else best.get("summarizer", DEFAULT_SUMMARIZER))
        if name.startswith("./") or name.startswith("models/"):
            name = os.path.join(HERE, name)
        if self.engine == "llm":
            try:
                self.llm = LocalLLM(name)
                self.model_name = name
                return
            except Exception as e:  # not downloadable / not enough memory → BART
                print(f"[summarize] LLM unavailable ({e}); falling back to BART")
                self.engine, self.batch, name = "bart", 1, best.get("summarizer", DEFAULT_SUMMARIZER)
        self._load_bart(name)

    def _load_bart(self, name: str):
        from transformers import AutoConfig, pipeline
        from qa import device_index
        self.model_name = name
        self.prefix = "summarize: " if AutoConfig.from_pretrained(name).model_type == "t5" else ""
        self.pipe = pipeline("summarization", model=name, device=device_index())
        self.window = 600

    # ---- BART helpers (also used by evaluate.py)
    def summarize_text(self, text: str, max_len: int = 150, min_len: int = 40) -> str:
        if self.engine == "llm":
            return " ".join(self._section("this text", text))
        words = text.split()
        if len(words) < 40:
            return text
        min_len = min(min_len, max(10, len(words) // 4))
        out = self.pipe(self.prefix + " ".join(words[: self.window]), max_length=max_len,
                        min_length=min_len, do_sample=False, truncation=True,
                        no_repeat_ngram_size=3, num_beams=4, length_penalty=1.5,
                        early_stopping=True)
        return out[0]["summary_text"].strip()

    # ---- one section / the overview
    def _section(self, label: str, text: str, kind: str = "document") -> list[str]:
        text = " ".join(text.split()[:900])
        if self.engine == "llm":
            return parse_bullets(self.llm.generate(SECTION_PROMPT.format(label=label, kind=kind, text=text)))
        return [s for s in split_sentences(self.summarize_text(text, max_len=110, min_len=30))]

    def _sections(self, items: list[tuple[str, str, str]]) -> list[list[str]]:
        """items: [(label, text, kind)] → bullets for each, in one batch when the engine allows."""
        if self.engine == "llm":
            prompts = [SECTION_PROMPT.format(label=lab, kind=kind, text=" ".join(text.split()[:900]))
                       for lab, text, kind in items]
            outs = [parse_bullets(o) for o in self.llm.generate_batch(prompts)]
        else:
            outs = [self._section(lab, text, kind) for lab, text, kind in items]
        return [clean_bullets(b, text) for b, (_, text, _) in zip(outs, items)]

    def _structured_sections(self, items: list[tuple[str, str, str]],
                             title_map: dict[int, str] | None = None,
                             ranges: list[tuple[int, int]] | None = None) -> list[dict]:
        """Return [{"label", "topic", "summary", "examples"}] for each section."""
        if self.engine == "llm":
            prompts = [SECTION_PROMPT.format(label=lab, kind=kind, text=" ".join(text.split()[:900]))
                       for lab, text, kind in items]
            raws = self.llm.generate_batch(prompts)
            out = []
            for idx, (raw, (lab, text, _)) in enumerate(zip(raws, items)):
                fallback_topic = lab
                if title_map and ranges and idx < len(ranges):
                    s0, s1 = ranges[idx]
                    titles_in_sec = [title_map[n] for n in range(s0, s1 + 1) if n in title_map]
                    if titles_in_sec:
                        fallback_topic = titles_in_sec[0]
                parsed = parse_structured_section(raw, text, fallback_topic)
                out.append({"label": lab, **parsed})
            return out

        outs = self._sections(items)
        out = []
        for idx, (bullets, (lab, _, _)) in enumerate(zip(outs, items)):
            topic = lab
            if title_map and ranges and idx < len(ranges):
                s0, s1 = ranges[idx]
                titles_in_sec = [title_map[n] for n in range(s0, s1 + 1) if n in title_map]
                if titles_in_sec:
                    topic = titles_in_sec[0]
            out.append({"label": lab, "topic": topic, "summary": bullets, "examples": []})
        return out

    def _overview(self, parts: list[str], n: int, unit: str) -> str:
        kind = "slide presentation" if unit == "Slide" else "document"
        if self.engine == "llm":
            text = self.llm.generate(OVERVIEW_PROMPT.format(kind=kind, n=n, unit=unit.lower(),
                                                            parts="\n".join(parts)[:6000]), 260)
        else:
            text = self.summarize_text(" ".join(parts), max_len=220, min_len=60)
        lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*|\*\*", "", ln).strip() for ln in text.splitlines()]
        return trim_to_sentence(_clean_markdown_math(" ".join(ln for ln in lines if ln)))

    # ---- the whole document, streamed section by section
    def iter_summary(self, chunks, titles=None):
        """Yields the summary as it grows; the last item is complete ("done": True)."""
        if not chunks:
            yield {"overview": "No text could be read from this document.", "sections": [], "topics": [],
                   "key_points": [], "outline": [], "done": True,
                   "progress": {"done": 1, "total": 1, "covered": 0, "units": 0, "unit": "Page", "next": None}}
            return
        unit = chunks[0].label
        n_units = max(c.number for c in chunks)
        sections = group_sections(chunks)
        title_map = dict(titles or [])
        total = len(sections) + 1                       # every section, then the overview
        result = {"overview": "", "sections": [], "topics": [], "outline": list(titles or []), "done": False,
                  "key_points": key_points(chunks, n_key_points(n_units)), "engine": self.model_name,
                  "progress": {"done": 0, "total": total, "covered": 0, "units": n_units, "unit": unit,
                               "next": "overview"}}
        step = max(1, getattr(self, "batch", 1))
        if sections:
            last = sections[min(step, len(sections)) - 1]
            result["progress"]["next"] = (sections[0]["label"] if last is sections[0]
                                          else f"{unit}s {sections[0]['start']}–{last['end']}")
        yield dict(result)
        kind = "slide presentation" if unit == "Slide" else "document"
        for i in range(0, len(sections), step):
            group = sections[i:i + step]
            t0 = time.time()
            items = [(sec["label"], sec["text"], kind) for sec in group]
            if self.engine == "stub":
                outs = self._sections(items)
                structured = [{"label": sec["label"], "topic": sec["label"], "summary": b or ["(no text)"], "examples": []}
                              for sec, b in zip(group, outs)]
            else:
                structured = self._structured_sections(
                    items, title_map=title_map, ranges=[(sec["start"], sec["end"]) for sec in group]
                )
            print(f"[timing] summarised {group[0]['label']}…{group[-1]['end']} in {time.time() - t0:.1f}s", flush=True)
            k = i + len(group)
            result["topics"] = result["topics"] + structured
            result["sections"] = result["sections"] + [(t["label"], t["summary"] or ["(no text)"]) for t in structured]
            if k < len(sections):
                nxt = sections[min(k + step, len(sections)) - 1]
                nxt_label = (sections[k]["label"] if nxt is sections[k]
                             else f"{unit}s {sections[k]['start']}–{nxt['end']}")
            else:
                nxt_label = "overview"
            result["progress"] = {**result["progress"], "done": k, "covered": group[-1]["end"], "next": nxt_label}
            yield dict(result)
        parts = [f"{t['topic']} ({t['label']}): " + " ".join(t["summary"]) for t in result["topics"]]
        result["overview"] = self._overview(parts, n_units, unit)
        result["done"] = True
        result["progress"] = {**result["progress"], "done": total, "next": None}
        yield dict(result)

    def summarize(self, chunks, titles=None) -> dict:
        out = None
        for out in self.iter_summary(chunks, titles):
            pass
        return out


if __name__ == "__main__":
    import sys
    from extract import extract_and_chunk

    full, chunks = extract_and_chunk(sys.argv[1])
    for s, c in key_points(chunks, n_key_points(max(c.number for c in chunks))):
        print(f"• {s} ({c})")
