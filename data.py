"""
data.py — Dataset loading with a local cache (./data).

SQuAD v2 is downloaded straight from the official SQuAD GitHub repo, so it
works even where the Hugging Face hub is blocked.  CNN/DailyMail (for the
summariser) comes from the Hugging Face `datasets` library.
"""
from __future__ import annotations

import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
SQUAD_URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/{}-v2.0.json"


def _squad_json(split: str) -> dict:
    name = {"train": "train", "validation": "dev", "dev": "dev"}[split]
    path = os.path.join(DATA_DIR, f"squad_{name}_v2.json")
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        print(f"Downloading SQuAD v2 {name} …")
        urllib.request.urlretrieve(SQUAD_URL.format(name), path)
    with open(path) as f:
        return json.load(f)["data"]


def load_squad_articles(split: str = "validation") -> list[dict]:
    """[{title, paragraphs: [{context, qas: [{id, question, answers:[str], answer_starts:[int]}]}]}]"""
    out = []
    for art in _squad_json(split):
        paras = []
        for p in art["paragraphs"]:
            qas = [{"id": q["id"], "question": q["question"],
                    "answers": [a["text"] for a in q["answers"]],
                    "answer_starts": [a["answer_start"] for a in q["answers"]]}
                   for q in p["qas"]]
            paras.append({"context": p["context"], "qas": qas})
        out.append({"title": art["title"], "paragraphs": paras})
    return out


def load_squad_flat(split: str = "validation") -> list[dict]:
    """[{id, question, context, answers:[str], answer_starts:[int]}] in file order."""
    return [{**q, "context": p["context"]}
            for art in load_squad_articles(split)
            for p in art["paragraphs"] for q in p["qas"]]


def load_cnn_dailymail(split: str = "test", n: int = 200) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split=f"{split}[:{n}]")
    return [{"article": r["article"], "summary": r["highlights"]} for r in ds]
