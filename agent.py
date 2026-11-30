"""
agent.py — The document agent: load → summarize → answer questions.

    from agent import DocAgent
    agent = DocAgent()
    doc = agent.load("report.pdf")
    agent.start_summary(doc)                   # starts summarising in the background
    agent.summarize(doc)                       # {"overview", "sections", "key_points", "outline"}
    agent.ask(doc, "When did the monsoon arrive?")

Questions that ask for an overview ("summarize", "what is this about",
"main points") are sent to the summariser; everything else goes through
retrieval + extractive QA.

Speed: models can be loaded at start-up (warm_up), the summary starts in the
background as soon as a file is loaded, finished summaries are cached on disk
by file content, and the reranker loads only when the first question is asked.
"""
from __future__ import annotations

import hashlib
import re
import threading
import time

from extract import extract_document
from retriever import HybridRetriever
from summarize import DEFAULT_LLM, cache_get, cache_put, key_points, n_key_points

SUMMARY_INTENT = re.compile(
    r"\b(summar\w*|overview|gist|tl;?dr|main (points|ideas|idea|topics)|key (points|takeaways)|"
    r"what is (this|the) (document|doc|pdf|ppt|presentation|deck|file|paper|report) about)\b", re.I)


def file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class DocAgent:
    def __init__(self):
        self._qa = self._summarizer = None
        self._shared = HybridRetriever()  # holds the embedding + rerank models
        self._jobs: dict[str, dict] = {}  # file hash → background summary job
        self._lock = threading.Lock()

    # ------------------------------------------------------------ models
    @property
    def qa(self):
        if self._qa is None:
            from qa import QASystem
            self._qa = QASystem()
        return self._qa

    @property
    def summarizer(self):
        with self._lock:
            if self._summarizer is None:
                from summarize import Summarizer
                try:
                    self._summarizer = Summarizer()
                except Exception as e:  # model unavailable → key points only
                    print(f"[agent] abstractive summariser unavailable: {e}")
                    self._summarizer = False
        return self._summarizer

    def warm_up(self) -> threading.Thread:
        """Load the models in the background so the first upload and summary don't wait."""
        def run():
            for name, load in (("search model", lambda: self._shared.encoder),
                               ("summary model", lambda: self.summarizer),
                               ("QA model", lambda: self.qa),
                               ("reranker", lambda: self._shared.reranker)):
                t0 = time.time()
                try:
                    load()
                    print(f"[timing] {name} loaded in {time.time() - t0:.1f}s", flush=True)
                except Exception as e:
                    print(f"[agent] could not preload {name}: {e}", flush=True)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t

    def _summary_model(self) -> str | None:
        if self._summarizer:
            return self._summarizer.model_name
        if self._summarizer is False:
            return None
        from qa import best_models
        return best_models().get("summarizer_llm", DEFAULT_LLM)

    # ------------------------------------------------------------ loading
    def load(self, path: str, progress=None) -> dict:
        """progress(fraction 0..1, message): reading pages/slides is 0–70%, indexing 70–100%."""
        say = progress or (lambda f, m: None)
        t0 = time.time()
        say(0.0, "Opening the file…")
        kind = "slide" if path.lower().endswith(("ppt", "pptx")) else "page"
        full_text, chunks, titles = extract_document(
            path, progress=lambda i, n: say(0.7 * i / n, f"Reading {kind} {i} of {n}"))
        if not chunks:
            raise ValueError("No readable text found. If it's a scanned PDF, install Tesseract for OCR.")
        t1 = time.time()
        if self._shared._encoder is None and self._shared.use_dense:
            say(0.7, "Loading the search model (first run only)…")
        r = HybridRetriever(use_dense=self._shared.use_dense, use_rerank=False)
        r._encoder = self._shared.encoder
        r.use_dense = r._encoder is not None
        say(0.7, "Indexing passages for search…")
        r.build_index([c.text for c in chunks],
                      progress=lambda d, n: say(0.7 + 0.29 * d / n, f"Indexing passages: {d} of {n}"))
        say(1.0, "Ready")
        print(f"[timing] read {max(c.number for c in chunks)} {kind}s in {t1 - t0:.1f}s, "
              f"indexed {len(chunks)} passages in {time.time() - t1:.1f}s", flush=True)
        return {"path": path, "hash": file_hash(path), "full_text": full_text, "chunks": chunks,
                "retriever": r, "titles": titles, "label": chunks[0].label,
                "units": max(c.number for c in chunks), "words": len(full_text.split()), "summary": None}

    # ------------------------------------------------------------ summary
    def _generate_summary(self, doc: dict):
        if self.summarizer:
            yield from self.summarizer.iter_summary(doc["chunks"], doc["titles"])
        else:  # no abstractive model available: key points and outline only
            yield {"overview": "", "sections": [], "outline": doc["titles"], "done": True,
                   "key_points": key_points(doc["chunks"], n_key_points(doc["units"]))}

    def start_summary(self, doc: dict) -> None:
        """Start summarising in the background (no-op if done, cached or already running)."""
        with self._lock:
            job = self._jobs.get(doc["hash"])
            if doc["summary"] is not None or (job and (job["thread"].is_alive() or job["final"])):
                return
            job = {"partial": None, "final": None, "error": None}
            self._jobs[doc["hash"]] = job

        def run():
            t0 = time.time()
            try:
                model = self._summary_model()
                cached = cache_get(doc["hash"], model) if model else None
                if cached:
                    job["final"] = doc["summary"] = cached
                    return
                out = None
                for out in self._generate_summary(doc):
                    job["partial"] = out
                model = self._summary_model()
                if model and out and out.get("done"):
                    cache_put(doc["hash"], model, out)
                job["final"] = doc["summary"] = out
                print(f"[timing] summary ready in {time.time() - t0:.1f}s", flush=True)
            except Exception as e:
                job["error"] = e
        job["thread"] = threading.Thread(target=run, daemon=True)
        job["thread"].start()

    def summarize_iter(self, doc: dict, poll: float = 0.2):
        """Yields the summary as it grows; joins the background job if one is running."""
        if doc["summary"] is not None:
            yield doc["summary"]
            return
        model = self._summary_model()
        cached = cache_get(doc["hash"], model) if model else None
        if cached:
            doc["summary"] = cached
            yield cached
            return
        self.start_summary(doc)
        job = self._jobs[doc["hash"]]
        last = None
        while job["thread"].is_alive():
            if job["partial"] is not last and job["partial"] is not None:
                last = job["partial"]
                yield last
            elif job["partial"] is None:
                yield None          # still loading the model: lets the UI show it is busy
            time.sleep(poll)
        if job["error"] is not None:
            err = {"overview": f"Summary failed: {job['error']}", "sections": [], "outline": doc["titles"],
                   "key_points": key_points(doc["chunks"], n_key_points(doc["units"])), "done": True}
            self._jobs.pop(doc["hash"], None)
            yield err
            return
        doc["summary"] = job["final"]
        yield doc["summary"]

    def summarize(self, doc: dict) -> dict:
        out = None
        for part in self.summarize_iter(doc):
            out = part if part is not None else out
        return out

    def summary_status(self, doc: dict) -> str:
        """'done', 'running' or 'idle' — for the UI."""
        if doc["summary"] is not None:
            return "done"
        job = self._jobs.get(doc["hash"])
        if job and job["final"] is not None:
            return "done"
        return "running" if job and job["thread"].is_alive() else "idle"

    # ------------------------------------------------------------ questions
    _RAG_PROMPT = (
        "Answer the user's question using ONLY the document excerpts below.\n"
        "Organize your answer clearly like ChatGPT/Gemini:\n"
        "- Start with a clear, direct 1-2 sentence answer.\n"
        "- Follow with organized bullet points explaining the concept or details.\n"
        "- Include any concrete examples, numbers, or formulas from the excerpts if relevant.\n"
        "- Cite the slide/page in brackets like [Slide 4] or [Page 2].\n"
        "- Write in plain text/markdown (no raw LaTeX like \\( or \\)).\n"
        "- If the excerpts do not contain the answer, reply with exactly: NOT_IN_DOC\n\n"
        "{history_block}"
        "EXCERPTS:\n{context}\n\n"
        "QUESTION: {question}"
    )

    _FOLLOWUP_RE = re.compile(r"\b(it|this|that|they|them|those|these|more|example|above|same)\b", re.I)

    @staticmethod
    def _history_text(history: list[dict] | None, max_turns: int = 2) -> str:
        if not history:
            return ""
        recent = history[-(max_turns * 2):]
        lines = []
        for msg in recent:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = str(msg.get("content", "")).strip()
            if content:
                lines.append(f"{role}: {content[:300]}")
        return ("CONVERSATION HISTORY:\n" + "\n".join(lines) + "\n\n") if lines else ""

    def _retrieval_query(self, question: str, history: list[dict] | None) -> str:
        """Expand short follow-up questions using the previous user question for retrieval."""
        if history and len(question.split()) <= 8 and self._FOLLOWUP_RE.search(question):
            prev_users = [m["content"] for m in history if m.get("role") == "user" and m.get("content")]
            if prev_users:
                return f"{prev_users[-1]} {question}"
        return question

    def _has_grounding(self, question: str, passages: list[dict], qa_res: dict) -> bool:
        """True only if the question has real evidence in the retrieved passages."""
        if qa_res.get("found"):
            return True
        from qa import _STOP_WORDS
        q_terms = [
            t for t in re.findall(r"[A-Za-z0-9]+", question.lower())
            if len(t) >= 3 and t not in _STOP_WORDS
        ]
        if not q_terms:
            return False
        doc_text = " ".join(p["text"].lower() for p in passages)
        hits = sum(1 for t in q_terms if re.search(rf"\b{re.escape(t)}\b", doc_text))
        return hits >= max(1, (len(q_terms) + 1) // 2)

    def _ask_rag(self, question: str, passages: list[dict], history: list[dict] | None = None) -> str | None:
        """Generate an organized ChatGPT/Gemini-style answer from retrieved passages using LocalLLM."""
        summ = self.summarizer
        llm = getattr(summ, "llm", None) if summ else None
        if llm is None:
            return None
        context = "\n\n".join(f"[{p['citation']}] {p['text']}" for p in passages)[:5000]
        prompt = self._RAG_PROMPT.format(
            history_block=self._history_text(history),
            context=context,
            question=question,
        )
        try:
            reply = llm.generate(prompt, max_new_tokens=320).strip()
        except Exception:
            return None
        if not reply or "NOT_IN_DOC" in reply:
            return None
        # Clean stray LaTeX delimiters while keeping markdown bullets/headings
        reply = reply.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
        reply = re.sub(r"\\text\{([^}]*)\}", r"\1", reply)
        # Reject answers that come from LLM pretraining rather than the document
        from summarize import _content, support
        src_words = _content(" ".join(p["text"] for p in passages))
        if support(reply, src_words) < 0.4:
            return None
        return reply

    def ask(self, doc: dict, question: str, k: int = 4, history: list[dict] | None = None) -> dict:
        if SUMMARY_INTENT.search(question):
            return {"summary": self.summarize(doc), "found": True}
        r = doc["retriever"]
        if r._reranker is None and self._shared.use_rerank:   # loaded on the first question only
            r._reranker = self._shared.reranker
            r.use_rerank = r._reranker is not None
        search_q = self._retrieval_query(question, history)
        hits = r.retrieve(search_q, k=k)
        passages = [{"text": h["text"], "citation": doc["chunks"][h["index"]].citation,
                     "retrieval_score": h["score"]} for h in hits]
        qa_res = self.qa.answer(search_q, passages)
        if not self._has_grounding(search_q, passages, qa_res):
            return qa_res
        rag_text = self._ask_rag(question, passages, history=history)
        if rag_text:
            top_cite = qa_res.get("citation") or (passages[0]["citation"] if passages else "")
            top_ev = qa_res.get("evidence") or (passages[0]["text"][:280] if passages else "")
            score = max(qa_res.get("score", 0.0), 0.75)
            return {
                "answer": rag_text,
                "evidence": top_ev,
                "citation": top_cite,
                "score": score,
                "found": True,
                "is_rag": True,
                "sources": passages,
            }
        return qa_res

    def search(self, doc: dict, query: str, max_results: int = 20) -> list[dict]:
        """Case-insensitive exact keyword/phrase search across all chunks."""
        q = (query or "").strip()
        if not q:
            return []
        pat = re.compile(re.escape(q), re.I)
        hits: list[dict] = []
        for ch in doc["chunks"]:
            matches = list(pat.finditer(ch.text))
            if not matches:
                continue
            m0 = matches[0]
            start = max(0, m0.start() - 80)
            end = min(len(ch.text), m0.end() + 140)
            snippet = ("…" if start > 0 else "") + ch.text[start:end].strip() + ("…" if end < len(ch.text) else "")
            hits.append({"citation": ch.citation, "snippet": snippet, "count": len(matches)})
            if len(hits) >= max_results:
                break
        return hits

    def generate_quiz(self, doc: dict, n: int = 5) -> list[dict]:
        """Generate n study flashcards [{question, answer, citation}] from the document."""
        from summarize import key_points
        pts = key_points(doc["chunks"], max(n, 5))
        summ = self.summarizer
        llm = getattr(summ, "llm", None) if summ else None
        if llm is not None and pts:
            facts = "\n".join(f"- [{cite}] {sent}" for sent, cite in pts[:8])
            prompt = (
                f"Create {n} study quiz flashcards from ONLY the facts below.\n"
                "Use this exact format for each:\n"
                "Q: <question>\n"
                "A: <concise answer> [Slide/Page]\n\n"
                f"FACTS:\n{facts}"
            )
            try:
                raw = llm.generate(prompt, max_new_tokens=360)
                cards: list[dict] = []
                cur_q = ""
                for ln in raw.splitlines():
                    s = ln.strip()
                    if s.lower().startswith("q:"):
                        cur_q = s[2:].strip()
                    elif s.lower().startswith("a:") and cur_q:
                        ans = s[2:].strip()
                        m = re.search(r"\[((?:Slide|Page)\s+\d+)\]", ans, re.I)
                        cite = m.group(1) if m else ""
                        ans_clean = re.sub(r"\s*\[(?:Slide|Page)\s+\d+\]\s*", "", ans, flags=re.I).strip()
                        cards.append({"question": cur_q, "answer": ans_clean or ans, "citation": cite})
                        cur_q = ""
                if cards:
                    return cards[:n]
            except Exception:
                pass
        # Deterministic fallback from key points
        return [
            {"question": f"What key point is stated in {cite}?", "answer": sent, "citation": cite}
            for sent, cite in pts[:n]
        ]


if __name__ == "__main__":
    import sys

    a = DocAgent()
    d = a.load(sys.argv[1])
    print(a.summarize(d))
    for q in sys.argv[2:]:
        r = a.ask(d, q)
        print(f"\nQ: {q}\nA: {r.get('answer')}  [{r.get('citation', '')}]")
