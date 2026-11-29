# ArXiv AI — Knowledge Graph & GraphRAG

Explore **arXiv cs.AI** papers as a **Neo4j** graph and query them in natural language using
a **local LLM** (**Ollama + Qwen3**). 100% local, with no paid APIs.

```mermaid
flowchart LR
    Q[Question] --> R[Router]
    R -->|Structural question| C[Text-to-Cypher]
    R -->|Topical question| H[Hybrid search + graph expansion]
    C -->|No rows| H
    C --> A[Answer]
    H --> A
```

The router sends questions about graph structure and statistics (top authors, most-cited
papers, counts) to text-to-Cypher. Topical questions use hybrid full-text and vector
retrieval, fused with reciprocal rank fusion. If a structural query is rejected, fails or
returns no rows, the app falls back to hybrid retrieval. You can ask in any language: the
search terms are translated to English and the answer is written in your language.

## Features

- **Chat:** GraphRAG question answering, with the route, the Cypher query (or search
  terms) and the raw rows available under each answer.
- **Optional model reasoning:** record Qwen3's reasoning and read it in a collapsed section
  under each answer. It is never mixed into the answer itself.
- **Insights:** PageRank ranking, Leiden community summaries and papers per month.
- **Graph:** interactive one-hop author and citation neighbourhood of any paper.
- **Ingestion:** from the command line or from the sidebar, with citation data from
  OpenAlex and embeddings from Ollama.

## Requirements

[Conda](https://conda.io/projects/conda/en/latest/user-guide/install/index.html), Docker,
and [Ollama](https://ollama.com/download). The Conda environment installs Python 3.11.

## 1. Start Neo4j

```bash
cp .env.example .env
docker compose up -d
```

Update `NEO4J_PASSWORD` in `.env` (at least 8 characters) before running `docker compose`.

Neo4j Browser: <http://localhost:7474> (credentials are in `.env`).

## 2. Install Ollama and the models

```bash
ollama pull qwen3:4b-instruct
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

The project uses three models:

| Model | Setting | Role |
| --- | --- | --- |
| `qwen3:4b-instruct` | `OLLAMA_MODEL` | Default. Routes questions, writes Cypher and answers, with no reasoning, so it is fast and the answer is clean. |
| `qwen3:4b` | `OLLAMA_THINK_MODEL` | Used only when **Record model reasoning** is on. Its reasoning is returned separately and shown in the collapsed *Reasoning* section. |
| `nomic-embed-text` | `EMBED_MODEL` | Creates 768-dimensional paper and question embeddings for vector search. |

To use different models, download them and update the matching variables in `.env`. If you
change the embedding model to one with a different dimension, update `EMBED_DIM` in
`config.py` and re-create the vector index.

## 3. Ingest

```bash
conda env create -f environment.yml
conda activate arxiv-ai-graphrag
python -m src.ingestion.pipeline --limit 50 --offset 0
```

`--limit` sets the number of papers to fetch, and `--offset` selects where to start in
arXiv's results. Increase the offset to ingest older batches (for example, use `--offset
50` for the next 50 results). Papers already ingested as full papers are skipped; use
`--force` to re-ingest them. Cited-paper stubs do not count as already ingested.
Ingestion creates the graph constraints and indexes, fetches papers and citation data, and
creates embeddings when Ollama is available. If an embedding request fails, the paper is
still ingested without one. Activate the environment in each new terminal.

To add embeddings to existing papers that were ingested before semantic search was
enabled, run `python -m src.ingestion.backfill_embeddings`. Use `--limit` to cap the
number of papers processed, for example `--limit 500`. Omit `--limit` to process all
complete papers that have no embedding.

You can also ingest from the app's sidebar (number of papers and offset).

## 4. Launch the app

```bash
streamlit run app.py
```

Try asking: *"Which papers are cited the most?"* or *"Which papers discuss LLM agents?"*

- **Chat:** the answer is shown first. Under it, **🔎 Cypher query and raw data** lets you
  inspect the query (or the hybrid-search terms) and the rows used to verify the response.
- **Insights:** PageRank rankings, community summaries and monthly publication counts. The
  tab can compute the analytics when they are missing.
- **Graph:** renders the selected paper's one-hop author and citation neighbourhood.
  Choose one of the top PageRank papers or enter an arXiv ID.

### Model reasoning

The sidebar toggle **Record model reasoning (slower)** is off by default.

- **Off:** the fast instruct model handles every step and no reasoning is recorded.
- **On:** each step runs on the thinking model and its reasoning is saved with the message.
  Under the answer, open **🧠 Reasoning** to read it step by step ("Choosing the search
  strategy", "Preparing the search terms", "Writing the Cypher query", "Writing the
  answer"). The section is collapsed, so the answer stays easy to read.

Reasoning counts toward the token cap, so if an answer comes back empty in this mode, raise
`OLLAMA_THINK_MAX_TOKENS`. An empty model reply is reported as an error, and answer
generation falls back to the raw results rather than displaying reasoning as an answer.

## Configuration

Settings are read from `.env` (see `.env.example`); defaults are in `config.py`.

| Variable | Default | Description |
| --- | --- | --- |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j Bolt address. |
| `NEO4J_USER` | `neo4j` | Neo4j user. |
| `NEO4J_PASSWORD` | — | Neo4j password (at least 8 characters). |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server. |
| `OLLAMA_MODEL` | `qwen3:4b-instruct` | Default non-reasoning model. |
| `OLLAMA_THINK_MODEL` | `qwen3:4b` | Model used when reasoning is recorded. |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model (768 dimensions). |
| `OLLAMA_TIMEOUT_S` | `120` | Read timeout per LLM call. |
| `OLLAMA_THINK_TIMEOUT_S` | `300` | Read timeout per call when reasoning is recorded. |
| `OLLAMA_KEEP_ALIVE` | `30m` | How long models stay loaded between questions. |
| `OLLAMA_NUM_CTX` | `4096` | Context window. |
| `OLLAMA_MAX_TOKENS` | `400` | Token cap per call. |
| `OLLAMA_THINK_MAX_TOKENS` | `2500` | Token cap per call when reasoning is recorded. |
| `MAX_PAPERS` | `100` | Default number of papers to ingest. |
| `OPENALEX_EMAIL` | empty | Optional; OpenAlex responds faster ("polite pool"). |

## CLI commands

Run these commands from the repository root with the Conda environment active:

```bash
python -m src.ingestion.pipeline --limit 50 --offset 0
python -m src.ingestion.pipeline --limit 50 --offset 0 --force

python -m src.ingestion.backfill_embeddings
python -m src.ingestion.backfill_embeddings --limit 500

python -m src.database.analytics
python -m pytest
```

`pipeline` accepts `--limit`, `--offset` and `--force`. Embedding backfill accepts an
optional `--limit`; analytics takes no options.

## Graph analytics

Neo4j starts with the Graph Data Science (GDS) plugin configured in `docker-compose.yml`;
the first container start downloads it. After ingestion, compute PageRank scores and
Leiden communities from the **Insights** tab or with:

```bash
python -m src.database.analytics
```

The results are written to `Paper.pagerank` and `Paper.community`. The repository helpers
`get_top_pagerank(client, n)` and `get_community_summary(client)` retrieve the rankings and
community sizes with their three most-cited titles. These database procedures are invoked
only by application code through `client.run_write`, not by LLM-generated Cypher.

This project uses the GDS Community Edition with Neo4j Community Edition. GDS Community
Edition limits algorithm concurrency to four; the graph projections also need to fit in
available memory. Higher GDS concurrency requires an Enterprise Edition license. See the
[GDS system requirements](https://neo4j.com/docs/graph-data-science/current/installation/System-requirements/)
and [Docker installation guide](https://neo4j.com/docs/graph-data-science/current/installation/installation-docker/).

## Tests

```bash
python -m pytest
```

The tests need no Neo4j or Ollama: database and LLM calls are replaced with fakes. They
cover ID and Cypher cleanup, read-only query safety, the ingestion pipeline and embedding
backfill, repository queries, GDS analytics, hybrid retrieval, GraphRAG routing and the
graph-view helpers.

## Design notes

- **Citations:** Only references with an arXiv ID are kept. References not in the corpus
  become `:Paper {stub: true}` nodes (title and URL, no abstract). This surfaces highly
  cited foundational papers.
- **Authors** are identified by name, so two authors with the same name are merged
  (an intentional KISS tradeoff).
- **Safety:** Generated Cypher is filtered to allow read-only queries and is also executed
  in a Neo4j read transaction.
- **Routing and fallback:** A classifier chooses between text-to-Cypher and hybrid
  retrieval. Cypher gets one automatic correction attempt; if it is unusable or returns
  nothing, the question is answered with hybrid retrieval.
- **Hybrid retrieval:** Full-text (Lucene, retried as escaped plain keywords if the model's
  syntax is invalid) and vector results are merged with reciprocal rank fusion. If
  embeddings are unavailable, retrieval uses full-text only.
- **Two-model setup:** Reasoning is optional and handled by a separate thinking model, so
  normal answers are fast and clean. Reasoning is captured from Ollama's separate field
  (or inline `<think>` tags) and stored apart from the answer.
- **Indexes:** The full-text index on paper titles and abstracts supports keyword search.
  The vector index stores 768-dimensional embeddings and supports semantic search. The
  published-date and citation-count indexes support filtering and ranking.
- **Derived relationships and evaluation:** No derived-relationship workflow or evaluation
  harness/CLI is currently implemented.
- Very recent papers may not yet be available in OpenAlex; they are ingested without
  citations.

## Project structure

```text
config.py                         Environment-backed settings
app.py                            Streamlit chat, insights, and graph interface
environment.yml                   Conda environment (Python 3.11)
requirements.txt                  Python dependencies
docker-compose.yml                Local Neo4j with the Graph Data Science plugin
.env.example                      Template for .env
src/
  ingestion/
    arxiv_fetcher.py              Fetch cs.AI papers from arXiv
    citation_enricher.py          Enrich papers and references with OpenAlex
    pipeline.py                   Ingest papers, citations, and embeddings
    backfill_embeddings.py        Add embeddings to existing papers
  database/
    neo4j_client.py               Neo4j read/write client
    schema.py                     Constraints and full-text, property, and vector indexes
    repository.py                 Graph writes, reads, and statistics
    analytics.py                  GDS PageRank and Leiden analytics
  llm/
    llm_client.py                 Ollama chat, embeddings, and reasoning capture
    graph_rag.py                  Question router, Cypher, and answer generation
    retrieval.py                  Hybrid full-text/vector retrieval and graph expansion
  ui/
    graph_view.py                 Paper-neighbourhood graph data
tests/
  test_basics.py                  IDs, Cypher safety, ingestion, repository, analytics
  test_graph_rag.py               Routing and search-term extraction
  test_retrieval.py               Hybrid retrieval
  test_graph_view.py              Neighbourhood graph helpers
```