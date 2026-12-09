# SEC Filings Analyst RAG

Ask natural-language questions about companies' SEC 10-K filings and get answers with citations to the exact filing, year and Item they came from.

Instead of asking an LLM to answer from memory, the system first finds the relevant passages in the real filings, then asks Claude to answer only from them.

## Features

- **Cited answers**: every answer lists its sources (company, fiscal year, Item), so each claim can be checked against the filing.
- **Filing-aware parsing**: 10-K HTML is split into its Items (1, 1A, 7, 7A, 8, ...) and chunked along section boundaries, with a contextual header on each chunk.
- **Table-preserving chunking**: tables are only cut between rows, and every later piece repeats the table's header row.
- **Hybrid retrieval**: vector search and keyword (BM25) search, merged with Reciprocal Rank Fusion, with optional Claude reranking.
- **Multi-company and multi-year questions**: each company and year is searched separately so none of them crowds out the others.
- **Chat with memory**: follow-ups like "What about MSFT?" are rewritten into standalone questions, and conversations are saved.
- **Built-in evals**: DeepEval suites for retrieval, generation, the full pipeline, answer quality and scope safety.

## How it works

```
EDGAR ──► download ──► parse into Items ──► chunk ──► embed ──► ChromaDB
                                                                   │
                                                         + keyword index (BM25)
                                                                   │
question ──► rewrite follow-up ──► extract filters ──► vector + keyword search
               (uses chat history)   (ticker/year)          │ merged by rank (RRF)
                                              top-k chunks ─┴─► Claude ──► cited answer
                                       + last 3 exchanges ──┘                │
                                                                 saved to data/chats.db
```

Retrieval takes the top 30 results from each search, merges them with Reciprocal Rank Fusion, and keeps the best 8. Keyword search catches exact terms that meaning-based search can miss, such as product names and codes ("CUDA", "H100", "Vision Pro"). With `SEC_RAG_RERANK=true`, Claude (Haiku by default) also rescores the top fused candidates by reading the question and each chunk together.

## Results

Retriever eval on 40 golden questions, scored with DeepEval and a Claude judge:

| Metric | Baseline | Current pipeline |
|---|---|---|
| Contextual Recall | 0.74 | 0.96 |
| Contextual Precision | 0.72 | 0.98 |

Judge scores vary slightly between runs, so differences under about 0.03 are likely noise. How each eval works and how to rerun it: [docs/evaluation.md](docs/evaluation.md).

## Tech stack

Python 3.11+ · Claude (Anthropic API) · ChromaDB · sentence-transformers (`BAAI/bge-small-en-v1.5`, runs locally) · SQLite FTS5 · FastAPI · Streamlit · DeepEval · Typer · Pydantic

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev]"
cp .env.example .env             # Windows: copy .env.example .env
```

Edit `.env` and set `ANTHROPIC_API_KEY` and your EDGAR user agent (SEC requires a contact email in it). Then build the index and ask a question:

```bash
sec-rag download AAPL MSFT NVDA --years 3   # fetch 10-Ks from EDGAR
sec-rag parse                               # raw HTML -> sections per Item (local, free)
sec-rag index                               # chunk + embed (local model) + keyword index
sec-rag ask "What supply chain risks does Apple describe in FY2024?"
```

What each command does, step by step: [docs/commands.md](docs/commands.md).

## Usage

```bash
uvicorn sec_rag.api.main:app --reload   # API, interactive docs at http://localhost:8000/docs
streamlit run app/streamlit_app.py      # chat UI with saved conversations
pytest                                  # unit tests
```

| Endpoint | Purpose |
|---|---|
| `POST /query`, `POST /query/stream` | Ask a question; pass `conversation_id` for follow-ups and saving |
| `POST /conversations` | Start a conversation |
| `GET /conversations` | List conversations, newest activity first |
| `GET /conversations/{id}` | One conversation with its messages and sources |
| `DELETE /conversations/{id}` | Delete a conversation |

Without a `conversation_id`, queries are one-off and nothing is saved.

## Configuration

All settings are environment variables prefixed `SEC_RAG_` (defaults live in `src/sec_rag/config.py`). The ones you are most likely to change:

| Variable | Default | What it does |
|---|---|---|
| `ANTHROPIC_API_KEY` | (required) | Claude API key |
| `SEC_RAG_EDGAR_USER_AGENT` | placeholder | Descriptive User-Agent with your email, required by SEC EDGAR |
| `SEC_RAG_LLM_MODEL` | `claude-opus-5-5` | Model that writes the answers |
| `SEC_RAG_RETRIEVAL_MODE` | `hybrid` | `hybrid`, `dense` or `keyword` |
| `SEC_RAG_TOP_K` | `8` | Chunks sent to the model |
| `SEC_RAG_RERANK` | `false` | Claude reranking of the top fused chunks (slower, more precise) |
| `SEC_RAG_CHAT_HISTORY_TURNS` | `3` | Earlier exchanges sent with a follow-up |

## Project structure

```
src/sec_rag/
├── ingestion/    # EDGAR download, HTML parser, section-aware chunker
├── indexing/     # embeddings, ChromaDB store, SQLite FTS5 keyword index, offline jobs
├── retrieval/    # query parser (tickers, years), RRF fusion, retriever, reranker
├── generation/   # prompts and streaming Claude calls
├── chat/         # saved conversations, follow-up rewriting
├── api/          # FastAPI service
├── pipeline.py   # rewrite -> retrieve -> generate
└── cli.py        # sec-rag download | parse | index | ask
app/              # Streamlit chat UI
evals/            # one DeepEval file per eval, plus the judge and run storage
goldens/          # evaluation questions and reference answers
tests/            # unit tests (parser, chunker, retrieval, chat, evals)
docs/             # command walkthrough and evaluation guide
```

## Evaluation

Four DeepEval suites, from single components up to the whole application: **retriever** (contextual recall and precision), **generator** (faithfulness and answer relevancy on frozen excerpts), **RAG pipeline** (context relevance, faithfulness, answer relevance) and **application** (answer correctness and completeness, plus scope safety). Each runs with `python -m evals.<file> run` and can compare its last two runs. Costs, goldens and every command: [docs/evaluation.md](docs/evaluation.md).

## Limitations and roadmap

- Answers come only from the filings you have downloaded and indexed. Other companies and years are out of scope by design.
- Reranking is off by default because it adds latency and cost.
- Safety evals currently cover scope adherence. Toxicity and leakage metrics are still to do.
- Operations evals (latency, cost, tokens per answer) and a regression suite that compares the whole eval suite against a saved baseline are still to do.
