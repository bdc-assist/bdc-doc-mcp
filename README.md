# r-doc-mcp

The documentation RAG MCP of r-assist.

Serving side only: the API/MCP servers and the vector DB. Content is built and pushed
by [r-doc-builder](../r-doc-builder), which lives outside this security boundary and
talks to the ingest API — nothing here scrapes, chunks, or calls a completion LLM.

```
r_doc_mcp/config.py      env-driven query embeddings + DB settings
r_doc_mcp/db.py          vector-DB backends behind one interface (chroma today; DB_BACKEND selects)
r_doc_mcp/api.py         FastAPI: /health /search /chunks + token-guarded /ingest/upsert /ingest/reset
r_doc_mcp/mcp_server.py  search_docs MCP tool for AI agents — self-contained, same search as the API
tests/                   self-checks + API / agent notebooks
```

## Setup

```bash
uv sync
cp .env.example .env    # then fill in keys/URLs
```

Embeddings (for queries) use a local Ollama, e.g. `bge-m3`. **This must be the same model
r-doc-builder embedded the documents with** — vectors from different models don't mix
(`bge-m3` is 1024-dim, `text-embedding-3-small` 1536); switching models means a full
re-push from the builder.

To run the three repos together from scratch, follow "From clone to chat" in r-assist's README.

## API

```bash
uv run python -m r_doc_mcp.mcp_server --http    # one process on MCP_PORT (8001): /mcp plus /health, /search, /ingest/*
```

That is the main way to run it. To run the API alone, when the MCP server isn't running:

```bash
uv run uvicorn r_doc_mcp.api:app --port 8000     # docs at /docs (or: python -m r_doc_mcp.api, binds API_HOST:API_PORT)
```

Never run both at once on the same `DB_PATH`: chroma isn't process-safe, so use one process per database.

| Endpoint | Body | Returns |
|---|---|---|
| `GET /health` | — | `{status, documents, last_ingest}` — `last_ingest`: `{doc_type: UTC time}` of each one's last finished push |
| `POST /search` | `{query, k, mode?, doc_type?, date_from?, date_to?}` (`k` 1-1000) | ranked chunks + metadata + score |
| `GET /chunks?doc_type=form` | — | every chunk of those doc_types (CSV, required), unranked, `[{content, metadata}]`: for a small type a client lists, like the forms to prefill (bdc-assist#64). A type doc_types.yaml doesn't declare is a 404; `&limit=N` returns at most N |
| `POST /ingest/upsert` | `[{id, content, embedding, metadata}]` | `{upserted, documents}` |
| `POST /ingest/lookup` | `{sources: [str], doc_types: [str]}` (either may be omitted) | `{id: metadata}` of the stored chunks with one of those sources or doc_types |
| `POST /ingest/update` | `[{id, metadata}]` | `{updated}` — metadata only, content and vectors stay; ids not stored are skipped and not counted |
| `POST /ingest/delete` | `[id]` | `{deleted, documents}` |
| `POST /ingest/done` | `{doc_types: [str]}` | `{last_ingest}` — stamps those doc_types as just pushed, changed or not |
| `POST /ingest/reset` | — | `{status}` (clears `last_ingest` too) |

`mode` is `embedding` (default; semantic similarity, score = distance, lower is better)
or `keyword` (fuzzy literal word matching — ignores case/punctuation and common words
like "is", "the", "to", and tolerates small typos, so `picsure` finds "PIC-SURE", except
in terms with a digit: `phs000179` never finds "phs000178"; score = occurrence count,
higher is better — use for exact names/acronyms).
`doc_type` is a CSV of types to search (e.g. `page,faq`). Types and the default scope
come from <CONFIG_DIR>/doc_types.yaml (default config/; examples/bdc/doc_types.yaml is a
filled-in one). When doc_type is omitted only the types flagged default are searched;
with no defaults declared, everything is.
`date_from`/`date_to` (`YYYY-MM-DD`, inclusive) filter by date; only chunks that carry
a date match, so a date filter implicitly narrows to those.

The `/ingest/*` endpoints are the write path for r-doc-builder: they take finished
records (embeddings pre-computed on the builder side) and require
`Authorization: Bearer $INGEST_TOKEN`; with `INGEST_TOKEN` unset, ingest is disabled.
A request takes at most 5000 records (or lookup values); a batch the DB refuses (an empty or
repeated id, embeddings of mixed size or another size than the stored ones) is a 422 and
writes nothing. Chunks without a doc_type, or with one doc_types.yaml doesn't declare, are
stored with a logged warning: the default search scope never finds them.
r-doc-builder looks up what is stored for a file's sources before embedding, so a re-push
embeds only new or changed chunks. Metadata merges into what is stored on upsert and update;
a `null` value deletes that key.
Answering is the caller's job — an agent brings its own LLM.

## Doc types

`config/doc_types.yaml` declares the doc_type values r-doc-builder pushes for this
project — it drives the default search scope and the search_docs tool description,
so a new deployment only needs a new YAML file, not a code change. Each type has a
`description` (shown to the agent) and a `default` flag (searched when the caller
gives no doc_type; `true` or `false`, unquoted, else the server won't start). Set `CONFIG_DIR=examples/bdc` (or `examples/fastapi`) to see a
filled-in example. `examples/fixture` serves r-doc-builder's fake, BDC-shaped test corpus: the
same doc_types and default scope as `examples/bdc` (`tests/test_doc_types.py` keeps them in step). Each `CONFIG_DIR` gets its own collection in the DB, named after the folder
(`config`, `bdc`, ...; `COLLECTION_NAME` overrides it), so switching examples never mixes or
overwrites another's chunks, and `--reset` only clears the current one. The name must be 3-512
of `a-z A-Z 0-9 . _ -`, starting and ending with a letter or digit (chroma's rule; a folder
`my docs` stops the server at startup: set `COLLECTION_NAME`).

The wording of the search_docs tool description lives in `config/prompts.yaml`, a template
with `{project}`, `{k}`, `{types}` and `{scope}` filled from doc_types.yaml and `SEARCH_K`.
Edit it freely (literal braces as `{{ }}`); the server reads it once at startup.

## DB backends

`r_doc_mcp/db.py` keeps the vector DB behind a five-method interface
(`count/search/scan/upsert/reset`); everything chroma-specific — filter syntax,
`DB_PATH`, the collection — lives in its `ChromaDB` class. To swap in a remote DB
(postgres/pgvector, qdrant, ...), implement the same methods, register the class in
`BACKENDS`, and set `DB_BACKEND`.

## MCP

```bash
uv run python -m r_doc_mcp.mcp_server           # stdio
uv run python -m r_doc_mcp.mcp_server --http    # streamable HTTP on MCP_HOST:MCP_PORT (default 127.0.0.1:8001), plus the API
```

Exposes one tool, `search_docs` — same search as the API but queries the DB directly,
so no separate API process is needed. Needs a pushed DB + embeddings.

Stdio clients (Claude Desktop/Code, Cursor) launch the server themselves — register it:

```json
{"mcpServers": {"r-doc-mcp": {
  "command": "uv",
  "args": ["--directory", "/path/to/r-doc-mcp", "run", "python", "-m", "r_doc_mcp.mcp_server"]
}}}
```

The `mcpServers` key above is the client's own label for the server; the name the server
reports for itself is `MCP_SERVER_NAME` (default `r-doc-mcp`).

Network clients: run `--http` and point them at `http://host:8001/mcp` instead. `--http` also
serves the API routes (`/health /search /ingest/*`) from the same process, so a deployment runs one
server and r-doc-builder pushes to `DOC_MCP_URL=http://host:8001`: chroma isn't process-safe, so a
separate API process ingesting into the same `DB_PATH` would write under the MCP server's index.
Only `/ingest/*` is token-guarded; keep `/mcp` and `/search` on a trusted network.
`/mcp` is stateless (no session state, plain JSON replies): every request stands alone, so a
client can keep one session open across server restarts (r-assist's `keep_session: true`).
FastMCP logs at WARNING only: its per-request INFO lines cost 35% of the CPU under load.

Smoke test: `uv run python tests/test_mcp.py`

## Container image

CI builds `ghcr.io/bdc-assist/bdc-doc-mcp:sha-<commit>` on every push to `main` (`.github/workflows/ci.yml`).
A merge whose PR title is `feat:`, `fix:` or breaking (`!`) is also released: tag `vX.Y.Z`, a GitHub Release,
image tags `X.Y.Z` / `X.Y` on the same digest, and the Helm chart in `chart/` (on the bdc-assist/ci `common`
chart, with the `/data` volume) as `oci://ghcr.io/bdc-assist/charts/bdc-doc-mcp`. Environments live in the
private `bdc-assist/deploy` repo.
It runs `mcp_server --http` (one process: `/mcp` plus `/health`, `/search`, `/ingest/*`) on `0.0.0.0:$PORT`
(default `8000`) as UID `10001`, with the chroma DB at `DB_PATH=/data`. Mount one persistent volume there,
used by one container only (chroma isn't process-safe). `CONFIG_DIR` picks the config folder in the image and
names the chroma collection after it (`/app/examples/bdc` → `bdc`); without it the server uses the generic
`config/` and the collection `config`:

```bash
docker run -p 8001:8000 --env-file .env -e CONFIG_DIR=/app/examples/bdc \
  -e DB_PATH=/data -v doc-mcp-db:/data <image>
```

## Tests

```bash
uv run python tests/test_doc_types.py # doc_types.yaml + prompts.yaml -> default scope + tool description — no network
uv run python tests/test_api.py       # ingest+search round-trip over a temp DB, auth — no network
uv run python tests/test_compare_db.py  # the DB comparison below, on throwaway DBs — no network
uv run python tests/compare_db.py DIR_A DIR_B [--collection C] [--atol X]  # do two DB dirs hold the same chunks? (servers stopped)
uv run python tests/test_keyword.py   # keyword ranking, pure function, no DB or API
uv run python tests/test_mcp.py       # starts the server over stdio and exercises its tools; needs a pushed DB + embeddings
```

Notebooks (each starts the API on a free port and shuts it down at the end; both need a
pushed DB):

- `tests/api_test.ipynb` — plain API walkthrough: `/health`, `/search`, `doc_type` filter.
  Only needs the local embeddings.
- `tests/agent_test.ipynb` — a tool-calling agent (`deepagents`): the configured LLM gets
  `search_docs` as a LangChain tool and decides when to call it. Also needs the completion
  provider reachable.
