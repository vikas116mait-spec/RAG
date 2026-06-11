# RAG Starter

A small Retrieval-Augmented Generation starter you can run locally.

It indexes documents into a SQLite-backed vector store using a no-dependency
hashing embedder. When `OPENAI_API_KEY` is set, `ask` can generate grounded
answers from the retrieved chunks. Without an API key, it still works as a
retrieval/search tool.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"

python -m rag ingest examples/docs
python -m rag search "What is this project for?"
python -m rag ask "How do I add my own documents?"
```

If you do not want OpenAI generation yet, install the base package instead:

```bash
pip install -e .
```

## Use Milvus

Start a local Milvus stack:

```bash
docker-compose up -d
python -m rag check-milvus
python -m rag init-milvus
```

The compose stack also runs a PDF RAG web app and API on `http://localhost:12406`.
Open that URL in your browser, upload a PDF, and ask questions against the
`rag.rag_chunking_accuracy` Milvus collection. PDF chunks keep page metadata, so results
show both the human page number and the zero-based `PageIndex`.

The chat UI includes optional Thinking and Web search modes. Thinking mode adds
a concise "How I checked" section without exposing private reasoning. Web search
mode augments PDF evidence with live web snippets when the indexed PDF alone is
not enough. You can tune the no-key DuckDuckGo search adapter with:

```bash
export RAG_WEB_SEARCH_RESULTS=4
export RAG_WEB_SEARCH_TIMEOUT=8
```

Retrieval is tuned for answer accuracy over speed: vector candidates from Milvus
are combined with lexical BM25-style matching over scanned chunks, then the best
candidates are reranked with a ColBERT-style late-interaction reranker. This
improves exact PDF QA, page citations, and summary questions where the first
pages are usually more useful than random high-vector chunks. You can tune it
with:

```bash
export RAG_VECTOR_CANDIDATES=160      # vector candidates fetched before rerank
export MILVUS_INDEX_TYPE=DISKANN
export MILVUS_METRIC_TYPE=COSINE
export MILVUS_DISKANN_SEARCH_LIST=200 # higher can improve recall, with more latency
export RAG_LEXICAL_SCAN_LIMIT=16000   # chunks scanned for exact keyword matches
export RAG_MILVUS_QUERY_WINDOW_LIMIT=16384
export RAG_CONTEXT_CHARS=22000        # max retrieved context sent to the LLM
export RAG_ANSWER_CANDIDATES=40       # candidates considered before answer evidence filtering
export RAG_ANSWER_CONTEXT_RESULTS=6   # strongest chunks sent to the LLM
export RAG_DISPLAY_SOURCES=3         # max cited evidence items shown below each answer
export RAG_EMBEDDING_PROVIDER=fastembed
export RAG_EMBEDDING_MODEL=mixedbread-ai/mxbai-embed-large-v1
export RAG_RERANK_PROVIDER=late-interaction
export RAG_RERANK_MODEL=colbert-ir/colbertv2.0
```

Generated answers use a NotebookLM-style shape: a direct answer first, then a
short "Why this is supported" evidence rationale. The API returns only the
evidence used by the answer instead of every retrieved chunk.

The Milvus-backed app uses FastEmbed with the pretrained
`mixedbread-ai/mxbai-embed-large-v1` model by default. The app uses FastEmbed's
query and passage embedding APIs so models that need retrieval prefixes are used
correctly. If you change embedding models, re-upload the PDF with **Replace
current index** enabled or switch to a new collection so the Milvus vector
dimension matches the new model.

Milvus vector indexes are created with `DISKANN` by default in this stack.
DISKANN requires `queryNode.enableDisk: true`, so compose mounts
`milvus_config/milvus.yaml` into the Milvus container. Existing collections keep
their old index type; re-upload with **Replace current index** enabled to rebuild
the collection with DISKANN.

```bash
curl http://localhost:12406/health
curl -X POST http://localhost:12406/pdf/upload \
  -F "file=@/path/to/document.pdf" \
  -F "reset=true" \
  -F "use_ocr=false"
curl -X POST http://localhost:12406/collections/init
curl -X POST http://localhost:12406/ingest/path \
  -H "Content-Type: application/json" \
  -d '{"path":"examples/docs","reset":true}'
curl -X POST http://localhost:12406/search \
  -H "Content-Type: application/json" \
  -d '{"query":"What makes this a RAG project?","top_k":5}'
```

OCR is configured as an OpenAI-compatible chat completions endpoint:

```bash
python -m rag check-ocr
curl http://localhost:12406/ocr/check
curl -X POST http://localhost:12406/ocr/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Hello, what can you do?","max_tokens":100}'
```

Answer generation can use a local OpenAI-compatible LLM endpoint:

```bash
export LLM_BASE_URL="http://10.10.110.25:11434/v1"
export LLM_MODEL=""  # optional; auto-discovered from /v1/model or /v1/models
curl http://localhost:12406/llm/check
```

For an Ollama-native server, use the `/api` base URL:

```bash
export LLM_BASE_URL="http://10.120.130.57:11434/api"
export LLM_MODEL="qwen3.6:27b-q4_K_M"
export LLM_API_KEY="..."
curl http://localhost:12406/llm/check
```

The CLI automatically loads `.env` from the project root. The included local
`.env` targets the `rag` database and `rag_chunking` collection:

```bash
python -m rag check-milvus
python -m rag inspect-milvus --details
python -m rag init-milvus
```

For a standalone diagnostic script:

```bash
python scripts/check_milvus_connection.py
```

You can also export settings explicitly:

```bash
export RAG_BACKEND=milvus
export MILVUS_URI="http://localhost:19530"
export MILVUS_USERNAME=""
export MILVUS_PASSWORD=""
export MILVUS_DB="rag"
export MILVUS_COLLECTION="rag_chunking"

python -m rag inspect-milvus --details
python -m rag init-milvus
python -m rag ingest examples/docs
python -m rag search "How do I add documents?"
```

Run the local quality tests after changing retrieval or prompts:

```bash
python -m unittest discover -s tests -v
```

To capture the actual generated answers from the running API and validate them
against fixed QA cases:

```bash
python scripts/evaluate_answers.py --base-url http://localhost:12406
```

The evaluator writes:

```text
reports/rag_answer_quality_latest.json
reports/rag_answer_quality_latest.md
```

The local Milvus client endpoint is `localhost:19530`. The local Milvus health
endpoint is exposed as `localhost:19191` to avoid conflicts with other services.

You can also pass the endpoint directly:

```bash
python -m rag inspect-milvus \
  --milvus-uri http://localhost:19530 \
  --milvus-db rag \
  --details
```

Create the RAG collection:

```bash
python -m rag init-milvus \
  --milvus-uri http://localhost:19530 \
  --milvus-db rag \
  --collection rag_chunking
```

## Add Your Own Documents

Put files under a folder like `docs/`, then ingest them:

```bash
python -m rag ingest docs
```

Supported text-like extensions include `.md`, `.txt`, `.rst`, `.py`, `.js`,
`.ts`, `.json`, `.yaml`, `.yml`, and `.csv`.

## Optional OpenAI Answer Generation

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4o-mini"

python -m rag ask "What should I know from these docs?"
```

The model is instructed to answer only from retrieved context and cite chunk
numbers like `[1]`.

## Commands

```bash
python -m rag ingest PATH [--db .rag/index.sqlite3]
python -m rag search "query" [--top-k 5]
python -m rag ask "question" [--top-k 5] [--no-generate]
```

## Project Layout

```text
rag/
  chunking.py     Split source documents into retrievable chunks
  cli.py          Command-line interface
  documents.py    File discovery and reading
  embeddings.py   Local hashing embedder
  generation.py   Optional OpenAI answer generation
  store.py        SQLite vector store
```
