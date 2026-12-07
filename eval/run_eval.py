"""Score the assistant on eval/questions.json (the fictional sample PDFs) for each answer model.

  answer accuracy    answerable questions whose reply contains every expected string
  citation accuracy  answerable questions whose citations include the right file and page
  correct refusals   unanswerable questions answered with the not-found message
  false refusals     answerable questions wrongly refused

Run: .venv/bin/python eval/run_eval.py        ->  prints a table and writes eval/results.md
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from docsrag.bedrock import CHAT_MODELS, ChatModel, TitanEmbedder  # noqa: E402
from docsrag.index import Index  # noqa: E402
from docsrag.rag import answer  # noqa: E402


def main():
    spec = json.loads((ROOT / "eval" / "questions.json").read_text())
    pdfs = sorted((ROOT / "samples").glob("*.pdf"))
    emb = TitanEmbedder()
    folder = ROOT / "index" / "eval-samples"
    idx = Index.load(folder) if (folder / "manifest.json").exists() else None
    if idx is None or not idx.is_current(pdfs):
        idx = Index.build(pdfs, emb)
        idx.save(folder)
    qs = spec["questions"]
    ans_q = [q for q in qs if q.get("answerable", True)]
    un_q = [q for q in qs if not q.get("answerable", True)]
    rows, misses = [], []
    for name, model_id in CHAT_MODELS.items():
        llm = ChatModel(model_id)
        correct = cited = refused_ok = false_refusal = 0
        lat, cost = [], 0.0
        for q in qs:
            a = answer(q["q"], idx, emb, llm)
            lat.append(a.latency_ms); cost += a.cost_usd
            if q.get("answerable", True):
                norm = lambda t: t.lower().replace("-", " ")
                ok = a.found and all(norm(e) in norm(a.text) for e in q["expect"])
                good_cite = any(c.source == q["source"] and c.page == q["page"] for c in a.citations)
                correct += ok; cited += good_cite; false_refusal += not a.found
                if not (ok and good_cite):
                    misses.append((name, q["q"], a.text[:160], [(c.source, c.page) for c in a.citations]))
            else:
                refused_ok += not a.found
                if a.found:
                    misses.append((name, q["q"], a.text[:160], []))
        rows.append((name, correct, cited, refused_ok, false_refusal, statistics.median(lat),
                     sorted(lat)[int(0.9 * len(lat))], cost / len(qs) * 100))
    lines = ["# Eval results", "",
             f"{len(ans_q)} answerable and {len(un_q)} unanswerable questions about the two fictional sample PDFs. "
             "Embeddings: Titan Text Embeddings v2. Retrieval: top 5 passages.", "",
             "| Answer model | Answer accuracy | Citation accuracy | Correct refusals | False refusals | "
             "Latency p50 / p90 | Cost per 100 questions (est.) |", "|---|---|---|---|---|---|---|"]
    for name, c, ci, r, fr, p50, p90, c100 in rows:
        lines.append(f"| {name} | {c}/{len(ans_q)} | {ci}/{len(ans_q)} | {r}/{len(un_q)} | {fr}/{len(ans_q)} | "
                     f"{p50 / 1000:.1f} s / {p90 / 1000:.1f} s | ${c100:.3f} |")
    if misses:
        lines += ["", "Misses:", ""] + [f"- {m}: \"{q}\" → {t!r} cites {c}" for m, q, t, c in misses]
    out = "\n".join(lines) + "\n"
    (ROOT / "eval" / "results.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
