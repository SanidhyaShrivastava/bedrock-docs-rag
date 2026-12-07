# Eval results

13 answerable and 4 unanswerable questions about the two fictional sample PDFs. Embeddings: Titan Text Embeddings v2. Retrieval: top 5 passages.

| Answer model | Answer accuracy | Citation accuracy | Correct refusals | False refusals | Latency p50 / p90 | Cost per 100 questions (est.) |
|---|---|---|---|---|---|---|
| Claude Haiku 4.5 | 13/13 | 13/13 | 4/4 | 0/13 | 1.6 s / 1.8 s | $0.094 |
| Amazon Nova Lite | 13/13 | 13/13 | 4/4 | 0/13 | 1.4 s / 1.8 s | $0.005 |
