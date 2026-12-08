# ResearchMind AI

[![CI](https://github.com/chsushen/ResearchMInd-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/chsushen/ResearchMInd-AI/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

A retrieval-augmented generation (RAG) **prototype for asking questions about your own PDF
papers**, with page-level citations. Upload PDFs, ask a question, and get an answer built from
the most relevant passages, each tagged `[Paper title, p. N]`.

## What it does

- **PDF ingestion** page by page, so every chunk keeps its page number.
- **Hybrid search**: a vector search (ChromaDB) and a keyword search (BM25) run in parallel and
  are merged with Reciprocal Rank Fusion, `RRF(d) = Σ 1 / (60 + rank(d))`.
- **Answers**: with a Gemini API key, an LLM writes the answer from the retrieved passages.
  Without a key, it simply lists the top passages with their page numbers (no summary).
- **Multi-paper view**: a side-by-side table showing the best-matching passage from each paper
  for dimensions like method, datasets and limitations, plus BibTeX export.
- **Possible-disagreement flag**: a simple keyword heuristic that flags two passages when they
  mention the same metric with opposite wording (e.g. "higher" vs "lower"). It is a pointer for
  manual checking, not real contradiction detection.
- **Rate-limiting demo**: free vs. "pro" request quotas. The tier comes from a request header
  that any client can set, so this is a demo of rate limiting, not a billing system.

> **Limitations.** Without a Gemini key, the "vector" search uses hashed token vectors, which
> are not semantic embeddings, so results then depend mostly on keyword overlap. Retrieved
> passages and LLM answers are not fact-checked; always read the cited page. The default
> Gemini model names (`GEMINI_MODEL`, `text-embedding-004`) may need updating as Google retires
> models. There is no formal retrieval-quality evaluation yet.

## Install and run

```bash
git clone https://github.com/chsushen/ResearchMInd-AI.git
cd ResearchMInd-AI
pip install -e .
export GEMINI_API_KEY=...   # optional
```

**Streamlit app (everything in one process):**

```bash
streamlit run frontend/app.py
```

**CLI:**

```bash
researchmind search --query "sparse attention in transformers" --top-k 6
researchmind deep-research --topic "physics-informed neural networks"
researchmind server --port 8000      # API docs at http://localhost:8000/docs
```

**Docker:** `docker compose up --build` starts the UI (port 8501), the API (port 8000) and
ChromaDB (port 8001).

## API

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/upload` | Upload a PDF (page-level chunking) |
| `POST` | `/api/query` | Hybrid search + answer with page citations |
| `POST` | `/api/deep-research` | Passages from several papers, comparison table, disagreement flags |
| `POST` | `/api/compare` | Side-by-side passage table across papers |
| `POST` | `/api/extract-bibtex` | BibTeX entry for a paper |
| `GET` | `/api/usage` | Demo rate-limit quota |
| `GET` | `/api/health` | Health and chunk count |

## Tests

```bash
pip install pytest && pytest
```

The tests cover PDF parsing, the RRF formula, rate limiting, API endpoints and the
disagreement heuristic (it must not flag passages that agree).

## Roadmap

- Use a real local embedding model when no API key is set.
- Evaluate retrieval quality (e.g. recall@k) on a labelled set of questions.
- Replace the keyword disagreement heuristic with an NLI model.

## License

Apache License 2.0, see [LICENSE](LICENSE). Author: Sushen Chunduri.
