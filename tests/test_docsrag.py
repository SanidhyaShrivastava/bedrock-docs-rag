"""Offline tests: no AWS calls. A fake embedder (bag of words) and a scripted chat model stand in for Bedrock."""
import re
from pathlib import Path

import numpy as np
import pytest

from docsrag.bedrock import Reply
from docsrag.documents import Page, chunk_pages, load_pdf
from docsrag.index import Index
from docsrag.rag import NOT_FOUND, answer

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = sorted((ROOT / "samples").glob("*.pdf"))
VOCAB = ["leave", "annual", "backups", "kept", "uptime", "laptop", "device", "ceo", "regions", "days"]


class BagEmbedder:
    model_id, dims = "fake-embed", len(VOCAB)

    def __init__(self):
        self.tokens = 0

    def embed(self, text):
        words = re.findall(r"[a-z]+", text.lower())
        self.tokens += len(words)
        v = np.array([words.count(w) for w in VOCAB], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v)


class ScriptedLLM:
    model_id = "fake-llm"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, user, system, max_tokens=500):
        self.prompts.append(user)
        return Reply(self.reply, 100, 20, 50.0, self.model_id)


def test_samples_parse_into_page_numbered_chunks():
    pages = load_pdf(SAMPLES[0])
    assert [p.page for p in pages] == list(range(1, len(pages) + 1))
    chunks = chunk_pages(pages)
    assert chunks and all(c.page in {p.page for p in pages} for c in chunks)
    assert all(len(c.text) <= 750 for c in chunks)


def test_chunks_never_cross_pages_and_overlap():
    pages = [Page("a.pdf", 1, "One. " * 300), Page("a.pdf", 2, "Two. " * 10)]
    chunks = chunk_pages(pages, size=200, overlap=50)
    assert {c.page for c in chunks} == {1, 2} and all("Two" not in c.text for c in chunks if c.page == 1)


def test_index_round_trip_and_staleness(tmp_path):
    idx = Index.build(SAMPLES, BagEmbedder())
    idx.save(tmp_path)
    again = Index.load(tmp_path)
    assert len(again.chunks) == len(idx.chunks) and np.allclose(again.vectors, idx.vectors)
    assert again.is_current(SAMPLES) and not again.is_current(SAMPLES[:1])


def test_answer_maps_citations_to_file_and_page():
    idx = Index.build(SAMPLES, BagEmbedder())
    llm = ScriptedLLM("Backups are kept for 30 days [1].")
    a = answer("How long are backups kept?", idx, BagEmbedder(), llm)
    assert a.found and a.citations and a.citations[0].number == 1
    assert a.citations[0].source.endswith(".pdf") and a.citations[0].page >= 1
    assert "[1] (" in llm.prompts[0]                    # passages are numbered with file and page


def test_refusal_is_normalised_and_has_no_citations():
    idx = Index.build(SAMPLES, BagEmbedder())
    llm = ScriptedLLM("I couldn't find this in the documents.\n\nThe passages talk about leave, not the CEO [2].")
    a = answer("Who is the CEO?", idx, BagEmbedder(), llm)
    assert not a.found and a.text == NOT_FOUND and a.citations == []


def test_out_of_range_citations_are_ignored():
    idx = Index.build(SAMPLES, BagEmbedder())
    a = answer("annual leave days", idx, BagEmbedder(), ScriptedLLM("24 days [1][9]."), k=3)
    assert [c.number for c in a.citations] == [1]


def test_cost_is_reported():
    idx = Index.build(SAMPLES, BagEmbedder())
    a = answer("uptime", idx, BagEmbedder(), ScriptedLLM("99.9 percent [1]."))
    assert a.input_tokens == 100 and a.output_tokens == 20 and a.cost_usd == pytest.approx(0.0)  # fake models: no price
