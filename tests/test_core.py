"""Unit tests for the model-free parts of the pipeline (run: pytest -q)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from extract import Chunk, chunk_units, extract_and_chunk, split_sentences  # noqa: E402
from metrics import exact_match, f1_score, normalize_answer, squad_scores  # noqa: E402
from qa import answer_sentence, pick_best  # noqa: E402
from retriever import BM25Index, reciprocal_rank_fusion  # noqa: E402
from summarize import textrank_summary  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


# --------------------------------------------------------------- extraction
def test_split_sentences_keeps_abbreviation_free_sentences():
    s = split_sentences("Rain fell in Delhi. Winds were strong! Was it a cyclone? Yes.")
    assert s == ["Rain fell in Delhi.", "Winds were strong!", "Was it a cyclone?", "Yes."]


def test_chunks_never_cross_pages_and_keep_page_number():
    units = [("Page", 1, "Alpha one. Alpha two."), ("Page", 2, "Beta one. Beta two.")]
    chunks = chunk_units(units, max_words=100)
    assert [c.number for c in chunks] == [1, 2]
    assert all(isinstance(c, Chunk) for c in chunks)
    assert "Beta" not in chunks[0].text


def test_long_page_is_split_with_sentence_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(40))  # 200 words
    chunks = chunk_units([("Page", 3, text)], max_words=50, overlap_sentences=1)
    assert len(chunks) >= 4
    assert all(len(c.text.split()) <= 55 for c in chunks)
    # overlap: last sentence of chunk k starts chunk k+1
    assert split_sentences(chunks[0].text)[-1] == split_sentences(chunks[1].text)[0]
    assert all(c.number == 3 for c in chunks)


def test_citation_label():
    assert Chunk("x", "Slide", 4, 0).citation == "Slide 4"


def test_extract_pdf_fixture(tmp_path):
    from reportlab.pdfgen import canvas

    path = tmp_path / "doc.pdf"
    c = canvas.Canvas(str(path))
    c.drawString(72, 720, "The monsoon onset over Kerala was on 1 June.")
    c.showPage()
    c.drawString(72, 720, "Rainfall was 108 percent of the long period average.")
    c.save()
    full, chunks = extract_and_chunk(str(path))
    assert "monsoon" in full
    assert [c.number for c in chunks] == [1, 2]
    assert chunks[1].label == "Page"


def test_extract_pptx_fixture(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Cyclone Report"
    s.placeholders[1].text = "Cyclone Biparjoy made landfall in Gujarat."
    rows = s.shapes.add_table(2, 2, Inches(1), Inches(4), Inches(4), Inches(1)).table
    rows.cell(0, 0).text, rows.cell(0, 1).text = "Wind", "150 km/h"
    s.notes_slide.notes_text_frame.text = "Speaker note about damage."
    path = tmp_path / "deck.pptx"
    prs.save(path)
    full, chunks = extract_and_chunk(str(path))
    assert chunks[0].label == "Slide" and chunks[0].number == 1
    for needle in ("Biparjoy", "150 km/h", "Speaker note"):
        assert needle in full


def test_unsupported_extension(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("hi")
    with pytest.raises(ValueError):
        extract_and_chunk(str(p))


# ---------------------------------------------------------------- retrieval
def test_bm25_ranks_relevant_chunk_first():
    docs = ["The cat sat on the mat.", "Monsoon rainfall in Kerala was heavy.", "Stocks fell today."]
    idx = BM25Index(docs)
    assert idx.search("How heavy was the rainfall in Kerala?", k=1)[0][0] == 1


def test_rrf_combines_rankings():
    fused = reciprocal_rank_fusion([[0, 1, 2], [1, 0, 2]])
    assert set(fused[:2]) == {0, 1} and fused[2] == 2


# ------------------------------------------------------------------ metrics
def test_normalize_and_scores():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert exact_match("the Eiffel tower", ["Eiffel Tower"]) == 1
    assert f1_score("Paris France", ["Paris"]) == pytest.approx(2 / 3)
    assert exact_match("", []) == 1  # correct abstention on unanswerable
    assert exact_match("Paris", []) == 0
    s = squad_scores(["Paris", ""], [["Paris"], []])
    assert s["exact"] == 100.0 and s["f1"] == 100.0


# ----------------------------------------------------------------- QA utils
def test_answer_sentence_returns_full_sentence():
    ctx = "Intro line. The onset was on 1 June over Kerala. Next line."
    start = ctx.index("1 June")
    assert answer_sentence(ctx, start, start + 6) == "The onset was on 1 June over Kerala."


def test_pick_best_prefers_highest_score_and_abstains_below_threshold():
    cands = [{"answer": "a", "score": 0.3}, {"answer": "b", "score": 0.8}]
    assert pick_best(cands, threshold=0.1)["answer"] == "b"
    assert pick_best([{"answer": "a", "score": 0.05}], threshold=0.1) is None
    assert pick_best([], threshold=0.1) is None


# ------------------------------------------------------------ summarization
def test_textrank_picks_central_sentences_in_original_order():
    sents = [
        "Heavy rainfall hit Mumbai on Monday.",
        "Rainfall in Mumbai caused flooding across the city.",
        "My cat likes fish.",
        "Flooding from the heavy rainfall disrupted Mumbai trains.",
    ]
    out = textrank_summary(" ".join(sents), n_sentences=2)
    assert "cat" not in out
    assert len(out) == 2


# ------------------------------------------------------------ score fusion
def _stub_qa(fusion, threshold=0.1):
    from qa import QASystem
    qa = QASystem.__new__(QASystem)  # skip model loading
    qa.fusion, qa.threshold = fusion, threshold
    answers = {"irrelevant passage": ("wrong", 0.9), "relevant passage": ("right", 0.6)}

    def pipe(question, context, **kw):
        a, s = answers[context]
        return [{"answer": a, "score": s, "start": 0, "end": len(a)}]
    qa.pipe = pipe
    return qa


def test_fusion_prefers_answer_from_highly_reranked_passage():
    chunks = [{"text": "irrelevant passage", "retrieval_score": -4.0},
              {"text": "relevant passage", "retrieval_score": 5.0}]
    assert _stub_qa(fusion=False).answer("q", chunks)["answer"] == "wrong"
    assert _stub_qa(fusion=True).answer("q", chunks)["answer"] == "right"


def test_threshold_makes_agent_abstain():
    chunks = [{"text": "relevant passage", "retrieval_score": 1.0}]
    assert _stub_qa(fusion=False, threshold=0.7).answer("q", chunks)["found"] is False


# ------------------------------------------------- summary scales with length
def _deck(n_slides=26, sentences=4):
    import random
    rng = random.Random(0)
    vocab = ("rainfall monsoon cyclone heatwave drought flood forecast radar satellite humidity wind pressure "
             "temperature coast district farmers alert warning season onset reservoir crop river").split()
    def sent(i, j):
        w = rng.sample(vocab, 4)
        return f"Slide {i} item {j} reports {w[0]} {w[1]} near {w[2]} {w[3]} today."
    return [Chunk(" ".join(sent(i, j) for j in range(sentences)), "Slide", i, i - 1)
            for i in range(1, n_slides + 1)]


def test_sections_cover_every_slide_in_order_and_scale_with_length():
    from summarize import group_sections
    secs = group_sections(_deck(26))
    assert 5 <= len(secs) <= 10                       # a 26-slide deck gets several sections
    assert secs[0]["start"] == 1 and secs[-1]["end"] == 26
    assert all(a["end"] + 1 == b["start"] for a, b in zip(secs, secs[1:]))  # no gaps
    assert secs[0]["label"].startswith("Slides 1–")
    assert len(group_sections(_deck(3))) == 1         # a short deck is one section


def test_key_points_count_grows_with_document():
    from summarize import n_key_points
    assert n_key_points(3) == 7 and n_key_points(26) == 13 and n_key_points(200) == 20


def test_parse_bullets_strips_markers_and_chatter():
    from summarize import parse_bullets
    out = parse_bullets("Here is a summary:\n- Rain was 108% of normal.\n* Onset on 30 May\n2. Heatwave in Rajasthan")
    assert out == ["Rain was 108% of normal.", "Onset on 30 May", "Heatwave in Rajasthan"]


def test_summary_has_a_section_per_group_with_stub_engine():
    from summarize import Summarizer
    s = Summarizer.__new__(Summarizer)
    s.engine, s.model_name = "stub", "stub"
    from extract import split_sentences
    s._section = lambda label, text, kind="document": split_sentences(text)[:2]
    s._overview = lambda parts, n, unit: "overview"
    deck = _deck(26)
    parts = list(s.iter_summary(deck, titles=[(i, f"Title {i}") for i in range(1, 27)]))
    final = parts[-1]
    assert final["overview"] == "overview"
    whole = " ".join(c.text for c in deck)
    assert len(final["sections"]) >= 5 and all(b in whole for _, bs in final["sections"] for b in bs)
    assert len(final["outline"]) == 26 and len(final["key_points"]) >= 7
    assert len(parts) > 2                              # streams partial results


def test_short_slides_still_get_small_sections():
    from summarize import group_sections
    deck = [Chunk(f"Slide {i} says one short thing about rain.", "Slide", i, i - 1) for i in range(1, 27)]
    secs = group_sections(deck)
    assert len(secs) >= 6 and all(s["end"] - s["start"] + 1 <= 4 for s in secs)


# ------------------------------------------------------------ progress
def _pptx(tmp_path, n=6):
    from pptx import Presentation
    prs = Presentation()
    for i in range(n):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = f"Title {i}"
        s.placeholders[1].text = f"Rainfall over region {i} was {90 + i} percent of normal this season."
    p = tmp_path / "d.pptx"
    prs.save(p)
    return str(p)


def test_extraction_reports_progress_per_slide(tmp_path):
    from extract import extract_document
    seen = []
    extract_document(_pptx(tmp_path, 6), progress=lambda i, n: seen.append((i, n)))
    assert seen == [(i, 6) for i in range(1, 7)]


def test_agent_load_progress_rises_to_100(tmp_path):
    import agent as ag
    a = ag.DocAgent()
    fr = []
    a.load(_pptx(tmp_path, 5), progress=lambda f, msg: fr.append(f))
    assert fr == sorted(fr) and fr[-1] == 1.0 and len(fr) >= 6


def test_summary_progress_counts_sections():
    from summarize import Summarizer
    s = Summarizer.__new__(Summarizer)
    s.engine, s.model_name = "stub", "stub"
    s._section = lambda label, text, kind="document": ["b"]
    s._overview = lambda parts, n, unit: "o"
    parts = list(s.iter_summary(_deck(26)))
    pr = [p["progress"] for p in parts]
    assert pr[0]["done"] == 0 and pr[-1]["done"] == pr[-1]["total"]
    assert [p["done"] for p in pr] == list(range(len(pr)))
    assert pr[-2]["covered"] == 26


def test_progress_bar_html_shows_percent():
    from progress_ui import progress_html
    h = progress_html(0.437, "Summarizing", "slides 1–12 of 26")
    assert "44%" in h and "slides 1–12 of 26" in h and "width:44%" in h.replace(" ", "")


# ------------------------------------------------------------- speed
def test_small_model_chosen_on_8gb_machine():
    from summarize import choose_llm
    assert choose_llm(8 * 2**30) == "Qwen/Qwen2.5-0.5B-Instruct"
    assert choose_llm(16 * 2**30) == "Qwen/Qwen2.5-1.5B-Instruct"


def test_sections_are_summarised_in_batches():
    from summarize import Summarizer
    s = Summarizer.__new__(Summarizer)
    s.engine, s.model_name, s.batch = "stub", "stub", 4
    calls = []
    s._sections = lambda items: calls.append(len(items)) or [["b"] for _ in items]
    s._overview = lambda parts, n, unit: "o"
    parts = list(s.iter_summary(_deck(26)))           # 7 sections → batches of 4 and 3
    assert calls == [4, 3]
    assert [p["progress"]["done"] for p in parts] == [0, 4, 7, 8]
    assert len(parts[-1]["sections"]) == 7


def test_summary_cache_roundtrip(tmp_path, monkeypatch):
    import summarize
    monkeypatch.setattr(summarize, "CACHE_DIR", str(tmp_path))
    assert summarize.cache_get("abc", "m") is None
    summarize.cache_put("abc", "m", {"overview": "x", "sections": [["Slides 1–4", ["b"]]], "done": True})
    got = summarize.cache_get("abc", "m")
    assert got["overview"] == "x" and got["sections"][0][0] == "Slides 1–4"


def test_agent_prepares_summary_in_background(tmp_path, monkeypatch):
    import time
    import agent as ag
    import summarize
    monkeypatch.setattr(summarize, "CACHE_DIR", str(tmp_path / "cache"))
    a = ag.DocAgent()
    s = summarize.Summarizer.__new__(summarize.Summarizer)
    s.engine, s.model_name, s.batch = "stub", "stub", 4
    s._section = lambda label, text, kind="document": ["b"]
    s._overview = lambda parts, n, unit: "o"
    a._summarizer = s
    pptx_path = _pptx(tmp_path, 6)
    d = a.load(pptx_path)
    a.start_summary(d)
    for _ in range(100):
        if d["summary"] is not None:
            break
        time.sleep(0.02)
    assert d["summary"]["done"] and d["summary"]["overview"] == "o"
    d2 = a.load(pptx_path)                               # same file again → cached, instant
    assert next(a.summarize_iter(d2))["done"]


# ------------------------------------------------------- faithful bullets
SOURCE = ("A DFA is a five-tuple (Q, Sigma, delta, q0, F). The DFA reads the input one symbol at a time. "
          "A two-state DFA accepts binary strings with an even number of zeros. Reading 1 keeps the current state. "
          "For regular languages we can decide emptiness, finiteness, membership and equivalence.")


def test_clean_bullets_drops_unsupported_fragments_and_repeats():
    from summarize import clean_bullets
    raw = ["DFA", "A DFA is a five-tuple of states, alphabet, transitions, start state and accepting states.",
           "A two-state DFA accepts binary strings with an even number of zeros.",
           "A two-state DFA accepts binary strings with an even number of zeros!",          # repeat
           "DFA accepts binary strings with an odd number of ones divisible by seven.",    # not in the text
           "Pushdown automata use a stack to recognise context-free grammars."]             # not in the text
    out = clean_bullets(raw, SOURCE)
    assert "DFA" not in out
    assert any("even number of zeros" in b for b in out)
    assert sum("even number of zeros" in b for b in out) == 1
    assert not any("odd number" in b or "Pushdown" in b for b in out)


def test_clean_bullets_falls_back_to_source_sentences():
    from summarize import clean_bullets
    out = clean_bullets(["Totally unrelated claim about weather radars in Kerala."], SOURCE)
    assert len(out) >= 2 and all(b in SOURCE for b in out)       # copied from the slides


def test_overview_is_trimmed_to_whole_sentences():
    from summarize import trim_to_sentence
    assert trim_to_sentence("First point. Second point is cut off mid") == "First point."
    assert trim_to_sentence("Complete.") == "Complete."


# ------------------------------------------------------------- UI rendering
def test_summary_html_escapes_text_and_marks_citations():
    from ui import summary_html
    s = {"overview": "Deck about <script>alert(1)</script> automata.",
         "sections": [("Slides 1–4", ["A DFA has states & transitions."])],
         "key_points": [("Rain was 106% of normal.", "Slide 3")],
         "outline": [(1, "Intro"), (2, "DFA")], "done": True}
    h = summary_html(s)
    assert "<script>" not in h and "&lt;script&gt;" in h
    assert '<mark class="da-cite">Slide 3</mark>' in h
    assert "Slides 1–4" in h and "states &amp; transitions" in h
    assert "<li value=\"2\">DFA</li>" in h


def test_summary_html_empty_and_working_states():
    from ui import summary_html
    assert "Upload a document" in summary_html(None)
    working = summary_html({"overview": "", "sections": [("Slide 1", ["x y z w"])], "key_points": [],
                            "outline": [], "done": False})
    assert "once every section is summarised" in working


def test_answer_markdown_cites_with_a_mark():
    from ui import answer_markdown
    md = answer_markdown({"found": True, "answer": "30 May", "evidence": "Onset was on 30 May.",
                          "citation": "Slide 2", "score": 0.91})
    assert "**30 May**" in md and "<mark>Slide 2</mark>" in md and "91%" in md
    assert "Not in this document" in answer_markdown({"found": False, "answer": "x"})


def test_suggestions_come_from_real_slide_titles():
    from ui import suggested_questions
    titles = [(1, "Theory of Computation"), (2, "Deterministic Finite Automaton"), (3, "Thank you"),
              (4, "Subset Construction"), (5, "Pumping Lemma for Regular Languages"), (6, "References")]
    qs = suggested_questions(titles)
    assert len(qs) == 3 and all(q.startswith("What does the document say about") for q in qs)
    assert not any("Thank you" in q or "References" in q for q in qs)
    assert suggested_questions([]) == []


def test_clean_bullets_drops_bare_slide_titles_but_keeps_short_facts():
    from summarize import clean_bullets
    src = ("How a DFA Computes. The DFA reads the input one symbol at a time. Moore and Mealy Machines. "
           "Moore machines produce output depending only on the current state. Onset was on 30 May.")
    out = clean_bullets(["How a DFA Computes.", "Moore and Mealy Machines.", "Onset was on 30 May.",
                         "The DFA reads the input one symbol at a time."], src)
    assert "How a DFA Computes." not in out and "Moore and Mealy Machines." not in out
    assert "Onset was on 30 May." in out


def test_case_insensitive_query_alignment_and_fallback():
    from qa import align_query_case, format_qa_query, keyword_fallback
    ctx = "GloVe is an unsupervised learning algorithm for obtaining vector representations for words."
    assert align_query_case("what is glove?", ctx) == "what is GloVe?"
    assert format_qa_query("glove", ctx) == "What is GloVe?"
    assert format_qa_query("What is glove?", ctx) == "What is GloVe?"

    chunks = [{"text": ctx, "citation": "Slide 4"}]
    hit = keyword_fallback("glove", chunks)
    assert hit is not None and "GloVe" in hit["answer"] and hit["citation"] == "Slide 4"
    assert keyword_fallback("quantum teleportation", chunks) is None


def test_structured_section_parsing_and_table_noise_filter():
    from summarize import parse_structured_section, _is_table_or_noise
    from ui import summary_html

    assert _is_table_or_noise("P(x | ice) | 1.9e-4 | 6.6e-5 | 3.0e-3")
    assert not _is_table_or_noise("GloVe learns word vectors from co-occurrence statistics.")

    raw = (
        "Topic: GloVe Word Vector Training\n"
        "Summary:\n"
        "- GloVe learns word vectors from global co-occurrence counts.\n"
        "- It uses a weighted least-squares objective.\n"
        "Examples:\n"
        "- Ice and steam co-occurrence probabilities illustrate word ratios.\n"
    )
    src = ("GloVe learns word vectors from global co-occurrence counts using a weighted least-squares "
           "objective. Ice and steam co-occurrence probabilities illustrate word ratios.")
    parsed = parse_structured_section(raw, src, "Slides 1-4")
    assert parsed["topic"] == "GloVe Word Vector Training"
    assert len(parsed["summary"]) >= 2
    assert len(parsed["examples"]) == 1

    html_out = summary_html({"overview": "Overview.", "topics": [{"label": "Slides 1-4", **parsed}], "done": True})
    assert "GloVe Word Vector Training" in html_out
    assert "Examples &amp; key details" in html_out


def test_out_of_context_question_is_rejected():
    import agent as ag
    a = ag.DocAgent()
    passages = [{"text": "GloVe learns word vectors from global co-occurrence counts.", "citation": "Slide 1"}]
    assert not a._has_grounding("Who is the president of France?", passages, {"found": False})
    assert a._has_grounding("What is GloVe?", passages, {"found": True})

    # Stub LLM that hallucinates outside knowledge should be rejected by support check
    class _StubLLM:
        def generate(self, prompt, max_new_tokens=320):
            return "Emmanuel Macron is the president of France and lives in Paris."
    class _StubSumm:
        llm = _StubLLM()
    a._summarizer = _StubSumm()
    assert a._ask_rag("Who is the president of France?", passages) is None


def test_header_aware_table_extraction_and_followup_query(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches
    import agent as ag

    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Model Comparison"
    tbl = s.shapes.add_table(2, 2, Inches(1), Inches(3), Inches(4), Inches(1)).table
    tbl.cell(0, 0).text, tbl.cell(0, 1).text = "Model", "Score"
    tbl.cell(1, 0).text, tbl.cell(1, 1).text = "GloVe", "91%"
    p = tmp_path / "tbl.pptx"
    prs.save(p)
    full, _ = extract_and_chunk(str(p))
    assert "Model: GloVe, Score: 91%" in full

    a = ag.DocAgent()
    hist = [{"role": "user", "content": "What is GloVe?"}, {"role": "assistant", "content": "A word vector model."}]
    expanded = a._retrieval_query("Give an example of it", hist)
    assert "GloVe" in expanded
    assert "CONVERSATION HISTORY" in a._history_text(hist)


def test_document_search_and_quiz_generation():
    import agent as ag
    from ui import quiz_html, search_results_html

    a = ag.DocAgent()
    a._summarizer = False
    doc = {"chunks": [Chunk("GloVe learns word vectors from co-occurrence statistics. It scales well.", "Slide", 2, 0)]}
    hits = a.search(doc, "glove")
    assert len(hits) == 1 and hits[0]["citation"] == "Slide 2"
    assert "Slide 2" in search_results_html("glove", hits)
    assert "No matches found" in search_results_html("missing", [])

    cards = a.generate_quiz(doc, n=1)
    assert len(cards) == 1 and "GloVe" in cards[0]["answer"]
    assert "Reveal answer" in quiz_html(cards)
