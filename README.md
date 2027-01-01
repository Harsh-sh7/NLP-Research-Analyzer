# NLP Research Analyzer

A research agent that plans, searches the web, reads pages and writes a report with sources, plus a workspace for analysing your own documents.

**Live demo:** https://nlp-research-analyzer-yazf.vercel.app/ (the free server sleeps when idle, so the first request can take about a minute)

## How the agent works

```
Planner ──► Researcher ──► Scraper ──► Synthesizer ──► Reviewer ──► report
Llama 3.1    Tavily         hybrid      Llama 3.3       Llama 3.1
8B           search         retrieval   70B             8B
                ▲                                          │
                └────── draft rejected (one retry) ────────┘
```

1. **Planner** splits the query into 3–5 sub-questions.
2. **Researcher** searches the web for each one.
3. **Scraper** reads up to 6 pages, shared evenly between sub-questions, and picks the best passages for each.
4. **Synthesizer** writes the report from those passages only.
5. **Reviewer** passes or rejects the draft. A rejected draft gets one more round of search with the reviewer's feedback.

Each step streams to the browser over a WebSocket.

## Retrieval evaluation

How often is the passage that answers a question among the top results? Measured on 50 questions over 388 passages from the sample documents (7 papers and 9 short articles):

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| TF-IDF | 0.32 | 0.68 | 0.76 | 0.505 |
| MiniLM embeddings | 0.52 | 0.84 | 0.88 | 0.679 |
| **Hybrid (default)** | 0.50 | **0.88** | **0.92** | **0.684** |

The agent uses the top 3 passages per sub-question, so Hit@3 matters most: hybrid finds the answer for 44 of 50 questions, TF-IDF for 34.

**Limits:** the set is small, and the questions are worded differently from the documents on purpose, which favours embeddings. It measures retrieval only, not the quality of the final reports.

Reproduce it with `python -m backend.evals.run_retrieval`.

## Document workspace

Upload PDF or TXT files to get a similarity heatmap, K-Means clusters with silhouette scores, LDA topics, a 2D projection, keywords and TextRank summaries. Documents can be compared by TF-IDF or by MiniLM embeddings.

## Design decisions

- **ONNX Runtime instead of PyTorch.** Free hosts give 512 MB of RAM, and the PyTorch version of MiniLM ran out of memory there. ONNX with 8-bit weights adds about 100 MB instead. The whole backend then uses about 490 MB (measured on macOS), which is still tight for 512 MB, so `RETRIEVAL_MODE=tfidf` turns the model off and brings it to about 390 MB.
- **No vector database.** Each job ranks at most a few hundred passages once, so a NumPy dot product is enough.
- **The server starts without its database.** It reports the problem at `/health` and returns a clear 503 instead of failing to boot.

## Run it locally

You need Python 3.11, Node.js 22 and MongoDB. Document analysis works without API keys; the agent needs free keys from [Groq](https://console.groq.com/) and [Tavily](https://app.tavily.com/).

```bash
git clone https://github.com/Harsh-sh7/NLP-Research-Analyzer.git
cd NLP-Research-Analyzer

python3.11 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements-dev.txt
python -m backend.download_models
cp backend/.env.example backend/.env    # then fill in the keys
uvicorn backend.app.main:app --reload
```

In a second terminal:

```bash
cd frontend && npm ci && npm run dev
```

Run every backend command from the repository root.

| Task | Command |
|---|---|
| Tests | `pytest backend/tests` |
| Retrieval evaluation | `python -m backend.evals.run_retrieval` |
| Deployment | see [backend/DEPLOY.md](backend/DEPLOY.md) |

## Stack

FastAPI, LangGraph, MongoDB, scikit-learn, NLTK, ONNX Runtime (via fastembed), React 19, TypeScript, Vite, Tailwind.

## Layout

```
backend/agent/      LangGraph pipeline: nodes/ and tools/ (search, scraping, retrieval)
backend/app/        FastAPI app: endpoints, services, database, auth
backend/evals/      retrieval questions, runner and results
backend/tests/      test suite
frontend/src/       React app
```
