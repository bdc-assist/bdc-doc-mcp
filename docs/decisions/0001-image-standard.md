# 0001: Adopting the bdc-assist image standard

Nov 30, 2026. Step 3 of `bdc-assist/ci` `STANDARD.md`. Packaging and CI, plus lockfile-only security upgrades; no application code changed.

| Choice | Why |
| --- | --- |
| The image runs `mcp_server --http`: one process serving `/mcp` and the API routes. | That is the supported deployment (README); chroma isn't process-safe, so API and MCP share one process per DB. |
| `CMD` is `sh -c 'exec env MCP_HOST=0.0.0.0 MCP_PORT=${PORT:-8000} python -m r_doc_mcp.mcp_server --http'`. | Spec requires `PORT` and `0.0.0.0`; the app reads `MCP_HOST`/`MCP_PORT`. `exec` makes Python PID 1 (SIGTERM tested: exit 0). Binding to a non-localhost address also keeps FastMCP from rejecting non-localhost `Host` headers (tested). |
| `DB_PATH=/data` in the image; `/data` exists and is owned by UID `10001`. | Root filesystem is read-only; the DB lives on a mounted volume. A fresh Docker named volume inherits the ownership. |
| Existing `GET /health` kept as the health endpoint. | Spec: keep an existing one and declare it in the chart. |
| CI runs the four offline self-checks, not `tests/test_mcp.py`. | `test_mcp.py` needs a pushed DB and an embedding service. |
| Lockfile upgrades: `certifi` → 2026.11.20, `aiohttp` → 3.14.5 (+ `yarl` 1.25.1), `urllib3` → 2.8.0, `filelock` → 4.3.2, `oauthlib` → 4.0.1 (all transitive). | Trivy: `certifi` had a fixable CRITICAL (GHSA-6q48-6c7w-9gw2), which fails the image build; the others had fixable HIGHs. `filelock` (via huggingface-hub) and `oauthlib` (via chromadb's kubernetes client) cross a major version; self-checks and the container smoke test pass. |
| Ruff findings ignored per file, not fixed. | They predate CI (ruff 0.17 defaults); fixing them changes code. |
| `.gitignore` whitelists `.dockerignore` and `.github`. | Its `/.*` rule would otherwise keep both out of git. |
| Package name stays `r-doc-mcp`. | Renaming is a step 6 question in the spec. |
