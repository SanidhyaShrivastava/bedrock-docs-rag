"""Command line: build an index from PDFs, then ask questions.

  .venv/bin/python -m docsrag.cli ingest samples/*.pdf        # -> index/
  .venv/bin/python -m docsrag.cli ask "How long are backups kept?"
"""
import argparse
from pathlib import Path

from docsrag.bedrock import CHAT_MODELS, ChatModel, TitanEmbedder
from docsrag.index import Index
from docsrag.rag import answer


def main(argv=None):
    ap = argparse.ArgumentParser(prog="docsrag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest"); ing.add_argument("pdfs", nargs="+"); ing.add_argument("--index", default="index")
    ask = sub.add_parser("ask"); ask.add_argument("question"); ask.add_argument("--index", default="index")
    ask.add_argument("--model", default="Claude Haiku 4.5", choices=list(CHAT_MODELS))
    a = ap.parse_args(argv)
    emb = TitanEmbedder()
    if a.cmd == "ingest":
        idx = Index.build([Path(p) for p in a.pdfs], emb,
                          progress=lambda i, n: print(f"\rembedding {i}/{n}", end="", flush=True))
        idx.save(a.index)
        print(f"\nindexed {idx.manifest['chunks']} chunks from {len(a.pdfs)} file(s) -> {a.index}/")
    else:
        ans = answer(a.question, Index.load(a.index), emb, ChatModel(CHAT_MODELS[a.model]))
        print(ans.text)
        for c in ans.citations:
            print(f"  [{c.number}] {c.source}, page {c.page}")
        print(f"  ({ans.latency_ms:.0f} ms, ~${ans.cost_usd:.5f})")


if __name__ == "__main__":
    main()
