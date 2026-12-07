"""Streamlit chat UI: pick or upload PDFs, build the index, ask questions, see citations and cost per answer.

Run: .venv/bin/streamlit run app.py
"""
import hashlib
from pathlib import Path

import streamlit as st

from docsrag.bedrock import CHAT_MODELS, ChatModel, TitanEmbedder
from docsrag.index import Index
from docsrag.rag import answer

ROOT = Path(__file__).resolve().parent
SAMPLES = sorted((ROOT / "samples").glob("*.pdf"))
UPLOADS = ROOT / "uploads"

st.set_page_config(page_title="Chat with your PDFs (Amazon Bedrock)", page_icon="📄", layout="wide")


@st.cache_resource
def embedder():
    return TitanEmbedder()


@st.cache_resource
def chat_model(model_id: str):
    return ChatModel(model_id)


def doc_set_key(pdfs: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(pdfs):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:12]


def get_index(pdfs: list[Path]) -> Index:
    folder = ROOT / "index" / doc_set_key(pdfs)
    if (folder / "manifest.json").exists():
        idx = Index.load(folder)
        if idx.is_current(pdfs):
            return idx
    bar = st.sidebar.progress(0.0, text="Indexing…")
    idx = Index.build(pdfs, embedder(), progress=lambda i, n: bar.progress(i / n, text=f"Embedding chunk {i}/{n}"))
    idx.save(folder)
    bar.empty()
    return idx


# ---- sidebar: documents and model
st.sidebar.header("Documents")
use_samples = st.sidebar.toggle("Use the sample documents (a fictional company)", value=True)
uploaded = st.sidebar.file_uploader("…or upload your own PDFs", type=["pdf"], accept_multiple_files=True)
pdfs = list(SAMPLES) if use_samples else []
if uploaded:
    UPLOADS.mkdir(exist_ok=True)
    for f in uploaded:
        dest = UPLOADS / Path(f.name).name
        dest.write_bytes(f.getbuffer())
        pdfs.append(dest)
model_name = st.sidebar.selectbox("Answer model", list(CHAT_MODELS))
st.sidebar.caption("Embeddings: Amazon Titan Text Embeddings v2. Costs are estimates from AWS on-demand prices.")

st.title("Chat with your PDFs")
st.caption("Answers come only from your documents, with page citations. If the answer isn't there, it says so.")

if not pdfs:
    st.info("Turn on the sample documents or upload a PDF to start.")
    st.stop()

index = get_index(pdfs)
st.sidebar.success(f"{len(pdfs)} file(s), {index.manifest['chunks']} passages indexed")
with st.sidebar.expander("Files"):
    for p in pdfs:
        st.write(f"• {p.name}")

if "history" not in st.session_state:
    st.session_state.history = []
if st.sidebar.button("Clear chat", disabled=not st.session_state.history):
    st.session_state.history = []
    st.rerun()


def show(ans, model):
    st.markdown(ans.text)
    if ans.citations:
        pages = {}                                   # several passages can come from the same page: list it once
        for c in ans.citations:
            pages.setdefault((c.source, c.page), []).append(c)
        with st.expander(f"Sources ({len(pages)} page{'s' if len(pages) > 1 else ''})"):
            for (source, page), cs in pages.items():
                nums = ", ".join(str(c.number) for c in cs)
                st.markdown(f"**[{nums}] {source}, page {page}**")
                for c in cs:
                    st.caption(c.text[:600] + ("…" if len(c.text) > 600 else ""))
    elif not ans.found:
        st.caption(f"Searched {ans.searched} relevant passage(s); none contained the answer.")
    per_answer = f"${ans.cost_usd:.5f}" if ans.cost_usd < 0.001 else f"${ans.cost_usd:.4f}"
    st.caption(f"⏱ {ans.latency_ms / 1000:.1f} s · ≈ {per_answer} per answer (≈ ${ans.cost_usd * 1000:.2f} per 1,000) · "
               f"{model} · {ans.input_tokens + ans.embed_tokens:,} input tokens")


for role, content, model in st.session_state.history:
    with st.chat_message(role):
        if role == "user":
            st.markdown(content)
        else:
            show(content, model)

if q := st.chat_input("Ask a question about the documents"):
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents…"):
            ans = answer(q, index, embedder(), chat_model(CHAT_MODELS[model_name]))
        show(ans, model_name)
    st.session_state.history += [("user", q, None), ("assistant", ans, model_name)]
