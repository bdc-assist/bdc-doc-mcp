"""Ingest + search round-trip through the HTTP API against a throwaway chroma DB.
No network: embeddings are pushed pre-computed (as r-doc-builder does), and embedding-mode
searches use a fake embedder. test_mcp.py covers the real one against the pushed DB."""
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# must be set before r_doc_mcp.config is imported (real env wins over .env)
_tmp = tempfile.mkdtemp(prefix="r_test_chroma_")
os.environ["DB_PATH"] = _tmp
os.environ["COLLECTION_NAME"] = "test"
os.environ["INGEST_TOKEN"] = "test-token"
os.environ["CONFIG_DIR"] = str(Path(__file__).resolve().parent.parent / "examples" / "bdc")

from fastapi.testclient import TestClient

from r_doc_mcp.api import app

client = TestClient(app)
AUTH = {"Authorization": "Bearer test-token"}

CHUNKS = [
    {"id": "1", "content": "PIC-SURE offers an API for querying data.",
     "embedding": [0.1, 0.2], "metadata": {"doc_type": "docs", "nested": {"dropped": True}}},
    {"id": "2", "content": "Joining BDC as a new user.",
     "embedding": [0.3, 0.4], "metadata": {"doc_type": "page"}},
    {"id": "3", "content": "BDC webinar on PIC-SURE.",
     "embedding": [0.5, 0.6], "metadata": {"doc_type": "event", "date_num": 20250115}},
]


def test_ingest_requires_token():
    assert client.post("/ingest/reset").status_code == 401
    assert client.post("/ingest/upsert", json=[], headers={"Authorization": "Bearer wrong"}).status_code == 401
    # the token is checked before the body: a caller without it used to get the schema's 422 details
    assert client.post("/ingest/upsert", json={"x": 1}).status_code == 401
    assert client.post("/ingest/lookup", json={"sources": 5}).status_code == 401
    token = os.environ.pop("INGEST_TOKEN")
    try:
        assert client.post("/ingest/reset", headers=AUTH).status_code == 403, "no token set => ingest disabled"
    finally:
        os.environ["INGEST_TOKEN"] = token


def test_ingest_and_search_roundtrip():
    assert client.post("/ingest/reset", headers=AUTH).status_code == 200

    res = client.post("/ingest/upsert", json=CHUNKS, headers=AUTH)
    assert res.status_code == 200, res.text
    assert res.json() == {"upserted": 3, "documents": 3}

    assert client.get("/health").json() == {"status": "ok", "documents": 3, "last_ingest": {}}

    # keyword search honors the default scope: the event chunk is excluded
    hits = client.post("/search", json={"query": "PIC-SURE", "mode": "keyword"}).json()
    assert [h["metadata"]["doc_type"] for h in hits] == ["docs"], hits
    assert "nested" not in hits[0]["metadata"], "non-scalar metadata must be dropped at the boundary"

    # explicit doc_type reaches the event; date filter narrows to dated docs
    hits = client.post("/search", json={"query": "PIC-SURE", "mode": "keyword", "doc_type": "event"}).json()
    assert [h["metadata"]["doc_type"] for h in hits] == ["event"], hits
    hits = client.post("/search", json={"query": "BDC", "mode": "keyword", "date_from": "2025-01-01"}).json()
    assert [h["metadata"]["doc_type"] for h in hits] == ["event"], hits
    assert client.post("/search", json={"query": "BDC", "mode": "keyword",
                                        "date_to": "2024-12-31"}).json() == []

    # re-pushing the same ids updates, not duplicates
    res = client.post("/ingest/upsert", json=CHUNKS, headers=AUTH)
    assert res.json() == {"upserted": 3, "documents": 3}

    assert client.post("/ingest/reset", headers=AUTH).status_code == 200
    assert client.get("/health").json()["documents"] == 0


def test_search_k_default_from_config():
    import inspect

    from r_doc_mcp import config
    from r_doc_mcp.api import SearchRequest
    from r_doc_mcp.mcp_server import search_docs, tool_description

    assert SearchRequest(query="q").k == config.SEARCH_K
    assert f"(default {config.SEARCH_K})" in tool_description()
    fn = getattr(search_docs, "fn", search_docs)  # plain function, or the mcp wrapper's original
    assert inspect.signature(fn).parameters["k"].default == config.SEARCH_K


def test_azure_embedding_clients():
    """An azure.com EMBEDDING_URL used to raise Unsupported EMBEDDING_MODEL_PROVIDER: the v1 gateway
    gets the plain OpenAI client, a resource root the deployments one, both named after the deployment."""
    from r_doc_mcp import config

    saved = {k: os.environ.get(k) for k in ("EMBEDDING_MODEL_PROVIDER", "EMBEDDING_URL", "EMBEDDING_MODEL",
                                            "OPENAI_API_KEY")}
    cases = [("https://res.services.ai.azure.com/openai/v1", "OpenAIEmbeddings", "openai_api_base"),
             ("https://res.openai.azure.com", "AzureOpenAIEmbeddings", "azure_endpoint")]
    try:
        # empty, not unset: an unset provider could be refilled from .env
        os.environ.update({"EMBEDDING_MODEL_PROVIDER": "", "EMBEDDING_MODEL": "emb-deploy", "OPENAI_API_KEY": "test"})
        for url, cls, endpoint in cases:
            os.environ["EMBEDDING_URL"] = url
            config.get_emb.cache_clear()
            emb = config.get_emb()
            assert type(emb).__name__ == cls, (url, type(emb).__name__)
            assert getattr(emb, endpoint).rstrip("/") == url and emb.model == "emb-deploy", url
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        config.get_emb.cache_clear()


# made-up chunks: two in the default scope (page, docs), three dated ones outside it, at both
# ends and the middle of January so inclusive bounds and doc_type + date combinations show
FILTERED = [
    {"id": "a", "content": "alpha", "embedding": [1.0, 0.0],
     "metadata": {"doc_type": "page", "page_url": "https://x/a", "title": "A", "hierarchy": "A, Intro"}},
    {"id": "b", "content": "beta", "embedding": [0.0, 1.0], "metadata": {"doc_type": "docs", "page_url": "https://x/b"}},
    {"id": "e1", "content": "event one", "embedding": [0.9, 0.1],
     "metadata": {"doc_type": "event", "date": "2025-01-01", "date_num": 20250101}},
    {"id": "u1", "content": "update", "embedding": [0.8, 0.2],
     "metadata": {"doc_type": "update", "date": "2025-01-15", "date_num": 20250115}},
    {"id": "e2", "content": "event two", "embedding": [0.7, 0.3],
     "metadata": {"doc_type": "event", "date": "2025-01-31", "date_num": 20250131}},
]


def test_embedding_search_filters_and_metadata():
    """Embedding mode (the agent's default) offline, with a fake embedder: nearest first, each hit
    {content, metadata, score} with the citation metadata exactly as pushed, and doc_type plus
    date bounds combining (both modes share the filter, keyword mode via scan)."""
    from r_doc_mcp import api

    class FakeEmb:
        def embed_query(self, text):
            return [1.0, 0.0]

    original, api.get_emb = api.get_emb, lambda: FakeEmb()
    try:
        assert client.post("/ingest/reset", headers=AUTH).status_code == 200
        assert client.post("/ingest/upsert", json=FILTERED, headers=AUTH).status_code == 200

        def contents(**body):
            res = client.post("/search", json={"query": "q", **body})
            assert res.status_code == 200, res.text
            return [h["content"] for h in res.json()]

        hits = client.post("/search", json={"query": "q"}).json()
        assert [h["content"] for h in hits] == ["alpha", "beta"], "default scope, nearest first"
        assert all(set(h) == {"content", "metadata", "score"} for h in hits) and hits[0]["score"] < hits[1]["score"]
        assert hits[0]["metadata"] == FILTERED[0]["metadata"], "citation fields come back as pushed"

        jan = {"date_from": "2025-01-01", "date_to": "2025-01-31"}
        assert sorted(contents(doc_type="event", **jan)) == ["event one", "event two"], "bounds are inclusive"
        assert contents(doc_type=" event , update,", date_from="2025-01-02", date_to="2025-01-30") == ["update"]
        assert sorted(contents(mode="keyword", query="event", doc_type="event", date_from="2025-01-02")) == ["event two"]
        assert contents(**jan) == ["event one", "update", "event two"], "a date filter alone drops the default scope"
    finally:
        api.get_emb = original
        client.post("/ingest/reset", headers=AUTH)


def test_ingest_token_edge_cases():
    """Every ingest route answers every wrong Authorization with a 401 and writes nothing (a non-ASCII
    header used to crash compare_digest into a 500); an empty INGEST_TOKEN disables ingest."""
    routes = (("/ingest/upsert", CHUNKS), ("/ingest/reset", None), ("/ingest/lookup", {"sources": ["s"]}),
              ("/ingest/update", [{"id": "1", "metadata": {}}]), ("/ingest/delete", ["1"]),
              ("/ingest/done", {"doc_types": ["docs"]}))
    assert client.post("/ingest/reset", headers=AUTH).status_code == 200
    wrong = [{}, {"Authorization": "Bearer "}, {"Authorization": "Token test-token"},
             {"Authorization": "Bearer wrong"}, {"Authorization": "Bearer tést".encode("latin-1")}]
    for headers in wrong:
        for path, body in routes:
            res = client.post(path, json=body, headers=headers)
            assert res.status_code == 401, (path, headers, res.status_code)
    health = client.get("/health").json()
    assert health["documents"] == 0 and health["last_ingest"] == {}, "a refused call writes nothing"

    os.environ["INGEST_TOKEN"] = ""
    try:
        for path, body in routes:
            assert client.post(path, json=body, headers=AUTH).status_code == 403, path
    finally:
        os.environ["INGEST_TOKEN"] = "test-token"


def test_unexpected_errors_are_json():
    """Any server error reaches the client as JSON {"detail"}: a query embedding of the wrong size
    (switched embedding model, see README) came back as a plain-text 500 every client dies on."""
    from r_doc_mcp import api

    class WrongSizeEmb:
        def embed_query(self, text):
            return [1.0, 0.0, 0.0]  # the collection holds 2-dim vectors

    original, api.get_emb = api.get_emb, lambda: WrongSizeEmb()
    try:
        assert client.post("/ingest/upsert", json=CHUNKS, headers=AUTH).status_code == 200
        res = TestClient(app, raise_server_exceptions=False).post("/search", json={"query": "q"})
        assert res.status_code == 500 and res.json()["detail"], (res.status_code, res.text)
    finally:
        api.get_emb = original
        client.post("/ingest/reset", headers=AUTH)


def test_fake_embedding_provider_searches_offline():
    """EMBEDDING_MODEL_PROVIDER=fake (tests, the fixture rehearsal): the query vector is the same hash
    r-doc-builder's fake provider gives the document, so a chunk's own text finds it first."""
    from r_doc_mcp import config

    saved = os.environ.get("EMBEDDING_MODEL_PROVIDER")
    os.environ["EMBEDDING_MODEL_PROVIDER"] = "fake"
    config.get_emb.cache_clear()
    try:
        emb = config.get_emb()
        assert emb.model == "fake" and len(emb.embed_query("a")) == 32
        texts = ["PIC-SURE builds cohorts.", "Workspaces hold your analyses.", "Billing projects pay for compute."]
        rows = [{"id": str(n), "content": t, "embedding": v, "metadata": {"doc_type": "docs"}}
                for n, (t, v) in enumerate(zip(texts, emb.embed_documents(texts)))]
        client.post("/ingest/reset", headers=AUTH)
        assert client.post("/ingest/upsert", json=rows, headers=AUTH).status_code == 200
        hits = client.post("/search", json={"query": texts[1]}).json()
        assert hits[0]["content"] == texts[1] and hits[0]["score"] < 1e-6, hits
    finally:
        if saved is None:
            os.environ.pop("EMBEDDING_MODEL_PROVIDER", None)
        else:
            os.environ["EMBEDDING_MODEL_PROVIDER"] = saved
        config.get_emb.cache_clear()
        client.post("/ingest/reset", headers=AUTH)


def test_mcp_search_docs_maps_its_arguments():
    """The MCP tool the agent calls hands each argument to the right SearchRequest field (swapped
    date bounds or a dropped doc_type would pass every HTTP test) and rejects bad ones."""
    from pydantic import ValidationError

    from r_doc_mcp.mcp_server import search_docs

    fn = getattr(search_docs, "fn", search_docs)  # plain function, or the mcp wrapper's original
    assert client.post("/ingest/upsert", json=FILTERED, headers=AUTH).status_code == 200
    try:
        def contents(**kw):
            return [h["content"] for h in asyncio.run(fn("event", mode="keyword", doc_type="event", **kw))]

        assert contents(date_from="2025-01-02") == ["event two"]
        assert contents(date_to="2025-01-02") == ["event one"]
        assert len(contents(k=1)) == 1
        for bad in ({"date_from": "January"}, {"mode": "semantic"}):
            try:
                asyncio.run(fn("q", **bad))
                raise AssertionError(f"{bad} must be rejected")
            except ValidationError:
                pass
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_mcp_searches_of_several_users_run_at_once():
    """FastMCP runs a sync tool on the event loop: search_docs was, so concurrent users' searches
    queued behind each other. Four slow searches together must take about as long as one."""
    from r_doc_mcp import api
    from r_doc_mcp.mcp_server import mcp

    class SlowEmb:
        def embed_query(self, text):
            time.sleep(0.5)  # a busy embedding server
            return [1.0, 0.0]

    async def four_users():
        return await asyncio.gather(*(mcp.call_tool("search_docs", {"query": f"q{n}"}) for n in range(4)))

    original, api.get_emb = api.get_emb, lambda: SlowEmb()
    try:
        assert client.post("/ingest/upsert", json=FILTERED, headers=AUTH).status_code == 200
        start = time.monotonic()
        results = asyncio.run(four_users())
        elapsed = time.monotonic() - start
        assert len(results) == 4 and elapsed < 1.5, f"4 searches took {elapsed:.1f}s: they ran one after another"
    finally:
        api.get_emb = original
        client.post("/ingest/reset", headers=AUTH)


def test_search_rejects_k_below_1():
    # k=0 returned [] in keyword mode (a 500 in embedding mode) and k=-1 dropped the last hit:
    # an agent's bad k read as "no results" instead of an error it can correct
    for k in (0, -1):
        res = client.post("/search", json={"query": "x", "k": k, "mode": "keyword"})
        assert res.status_code == 422, (k, res.status_code, res.text)


def test_mcp_server_name_from_config():
    from r_doc_mcp import config
    from r_doc_mcp.mcp_server import mcp

    assert mcp.name == config.MCP_SERVER_NAME


def _lookup(*sources):
    res = client.post("/ingest/lookup", json={"sources": list(sources)}, headers=AUTH)
    assert res.status_code == 200, res.text
    return res.json()


def test_lookup_update_delete_roundtrip():
    """r-doc-builder's diff loop: lookup returns stored {id: metadata} for the listed sources only,
    update rewrites metadata without touching content or vectors, delete removes ids."""
    from r_doc_mcp.db import get_db

    rows = [
        {"id": "a1", "content": "alpha one", "embedding": [1.0, 0.0], "metadata": {"source": "a", "page_url": "ua", "title": "A"}},
        {"id": "a2", "content": "alpha two", "embedding": [0.9, 0.1], "metadata": {"source": "a", "page_url": "ua", "title": "A"}},
        {"id": "b1", "content": "beta", "embedding": [0.0, 1.0], "metadata": {"source": "b", "page_url": "ub"}},
    ]
    try:
        assert client.post("/ingest/reset", headers=AUTH).status_code == 200
        assert client.post("/ingest/upsert", json=rows, headers=AUTH).status_code == 200

        assert _lookup("a", "nope") == {"a1": rows[0]["metadata"], "a2": rows[1]["metadata"]}, "only the listed sources"

        res = client.post("/ingest/update", json=[{"id": "a1", "metadata": {"title": "A2"}}], headers=AUTH)
        assert res.status_code == 200 and res.json() == {"updated": 1}, res.text
        assert _lookup("a")["a1"] == {"source": "a", "page_url": "ua", "title": "A2"}, "metadata merges; other keys stay"
        got = get_db().coll.get(ids=["a1"], include=["documents", "embeddings"])
        assert got["documents"] == ["alpha one"] and list(got["embeddings"][0]) == [1.0, 0.0], "update never touches content or vectors"

        res = client.post("/ingest/delete", json=["a2", "missing"], headers=AUTH)
        assert res.status_code == 200 and res.json() == {"deleted": 1, "documents": 2}, res.text
        assert set(_lookup("a", "b")) == {"a1", "b1"}
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_lookup_by_doc_type():
    """r-doc-builder --prune asks by doc_type for every stored document of the types it pushed; sources
    and doc_types together return the union, and neither returns nothing."""
    rows = [
        {"id": "d1", "content": "d", "embedding": [1.0, 0.0], "metadata": {"source": "d", "doc_type": "docs"}},
        {"id": "f1", "content": "f", "embedding": [0.0, 1.0], "metadata": {"source": "f", "doc_type": "faq"}},
        {"id": "u1", "content": "u", "embedding": [0.5, 0.5], "metadata": {"source": "u"}},
    ]
    try:
        client.post("/ingest/reset", headers=AUTH)
        client.post("/ingest/upsert", json=rows, headers=AUTH)
        post = lambda body: client.post("/ingest/lookup", json=body, headers=AUTH).json()
        assert set(post({"doc_types": ["docs"]})) == {"d1"}
        assert set(post({"sources": ["u"], "doc_types": ["faq", "nope"]})) == {"u1", "f1"}
        assert post({}) == {}
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_chunks_lists_a_whole_doc_type():
    """GET /chunks: every chunk of the named doc_types, unranked, for a client that lists a small type (the forms
    a side panel can prefill) instead of searching it. A type is required: none would be the whole collection."""
    rows = [
        {"id": "f1", "content": "url: u1", "embedding": [1.0, 0.0], "metadata": {"source": "a.md#form", "doc_type": "form"}},
        {"id": "f2", "content": "url: u2", "embedding": [0.0, 1.0], "metadata": {"source": "b.md#form", "doc_type": "form"}},
        {"id": "p1", "content": "page", "embedding": [0.5, 0.5], "metadata": {"source": "a.md", "doc_type": "page"}},
    ]
    try:
        client.post("/ingest/reset", headers=AUTH)
        client.post("/ingest/upsert", json=rows, headers=AUTH)
        res = client.get("/chunks", params={"doc_type": "form"})
        assert res.status_code == 200, res.text
        assert sorted((c["content"], c["metadata"]["source"]) for c in res.json()) == [("url: u1", "a.md#form"), ("url: u2", "b.md#form")]
        assert len(client.get("/chunks", params={"doc_type": " page , form"}).json()) == 3
        for params in ({}, {"doc_type": " , "}):
            assert client.get("/chunks", params=params).status_code == 422, params
        res = client.get("/chunks", params={"doc_type": "form,nope"})
        assert res.status_code == 404 and "nope" in res.json()["detail"], "an undeclared type isn't an empty one"
        assert len(client.get("/chunks", params={"doc_type": "form", "limit": 1}).json()) == 1
        assert client.get("/docs").status_code == 200, "Swagger UI keeps /docs"
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_none_metadata_value_removes_the_key():
    """Chroma merges metadata on upsert and update, so a key a record dropped would live on forever;
    r-doc-builder sends it as None, which must reach Chroma and delete it."""
    row = {"id": "n1", "content": "c", "embedding": [1.0, 0.0],
           "metadata": {"source": "n", "date": "2025-01-01", "date_num": 20250101}}
    try:
        client.post("/ingest/reset", headers=AUTH)
        client.post("/ingest/upsert", json=[row], headers=AUTH)
        client.post("/ingest/update", json=[{"id": "n1", "metadata": {"date": None}}], headers=AUTH)
        assert _lookup("n")["n1"] == {"source": "n", "date_num": 20250101}, "update with None deletes the key"
        client.post("/ingest/upsert", json=[{**row, "metadata": {"source": "n", "date_num": None}}], headers=AUTH)
        assert _lookup("n")["n1"] == {"source": "n"}, "upsert with None deletes the key too"
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_metadata_types_survive_a_lookup():
    """r-doc-builder skips a chunk only when stored metadata == new metadata, so every value must
    come back with the type it was pushed with: an int returning as a float would re-push forever.
    Floats float32 can't hold exactly (0.1, a video's start_seconds) must come back bit-for-bit too."""
    meta = {"source": "t", "n": 3, "ratio": 0.5, "whole": 2.0, "tenth": 0.1, "start_seconds": 12.345,
            "flag": True, "off": False, "s": "x"}
    try:
        client.post("/ingest/reset", headers=AUTH)
        client.post("/ingest/upsert", json=[{"id": "t1", "content": "c", "embedding": [1.0, 0.0], "metadata": meta}], headers=AUTH)
        got = _lookup("t")["t1"]
        assert got == meta and {k: type(v) for k, v in got.items()} == {k: type(v) for k, v in meta.items()}, got
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_new_ingest_routes_accept_empty_bodies():
    client.post("/ingest/reset", headers=AUTH)
    assert _lookup() == {}
    assert client.post("/ingest/update", json=[], headers=AUTH).json() == {"updated": 0}
    assert client.post("/ingest/delete", json=[], headers=AUTH).json() == {"deleted": 0, "documents": 0}
    assert client.post("/ingest/done", json={"doc_types": []}, headers=AUTH).json() == {"last_ingest": {}}


def test_done_stamps_each_doc_types_last_ingest():
    """/health reports when r-doc-builder last finished pushing each doc_type (bdc-assist#37): a later
    push stamps only its own types, the stamps outlive a restart, and a reset clears them with the data."""
    import datetime

    from r_doc_mcp.db import ChromaDB

    try:
        client.post("/ingest/reset", headers=AUTH)
        res = client.post("/ingest/done", json={"doc_types": ["docs", "page"]}, headers=AUTH)
        assert res.status_code == 200, res.text
        first = res.json()["last_ingest"]
        assert set(first) == {"docs", "page"}, first
        assert datetime.datetime.fromisoformat(first["docs"]).utcoffset() == datetime.timedelta(0), "UTC"
        client.post("/ingest/done", json={"doc_types": ["faq"]}, headers=AUTH)
        stamps = client.get("/health").json()["last_ingest"]
        assert set(stamps) == {"docs", "page", "faq"} and stamps["page"] == first["page"], stamps
        assert ChromaDB().last_ingest() == stamps, "stored with the collection, not in this process"
        client.post("/ingest/reset", headers=AUTH)
        assert client.get("/health").json()["last_ingest"] == {}
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_bad_ingest_input_is_a_422():
    """A batch chroma or SQLite refuses was a 500, as if the server broke: now a 422 and nothing written. An empty
    or repeated id, empty or mixed-size embeddings, too many records, a k chroma overflows on."""
    from r_doc_mcp.api import MAX_BATCH

    def row(cid, emb=(1.0, 0.0)):
        return {"id": cid, "content": "c", "embedding": list(emb), "metadata": {"doc_type": "docs"}}

    bad = {"empty id": [row("")], "repeated id": [row("a"), row("a")], "empty embedding": [row("a", ())],
           "mixed sizes": [row("a"), row("b", (1.0, 0.0, 0.0))], "too many": [row(str(n)) for n in range(MAX_BATCH + 1)]}
    try:
        client.post("/ingest/reset", headers=AUTH)
        for name, rows in bad.items():
            res = client.post("/ingest/upsert", json=rows, headers=AUTH)
            assert res.status_code == 422 and res.json()["detail"], (name, res.status_code, res.text[:200])
        assert client.get("/health").json()["documents"] == 0, "a refused batch writes nothing"
        assert client.post("/ingest/upsert", json=[row("a")], headers=AUTH).status_code == 200
        assert client.post("/ingest/upsert", json=[row("b", (1.0, 0.0, 0.0))], headers=AUTH).status_code == 422, \
            "another size than the collection's"
        assert client.post("/ingest/update", json=[{"id": "a", "metadata": {"x": 1}}] * 2, headers=AUTH).status_code == 422
        assert client.post("/ingest/lookup", json={"sources": ["s"] * (MAX_BATCH + 1)}, headers=AUTH).status_code == 422
        for k in (1001, 2**32):
            assert client.post("/search", json={"query": "q", "k": k}).status_code == 422, k
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_empty_metadata_unknown_ids_and_undeclared_doc_types():
    """A chunk with no scalar metadata failed its whole batch with a 500; /ingest/update counted ids it never
    stored. Chunks with no or an undeclared doc_type are stored (r-doc-builder pushes untyped ad-hoc files)
    but logged: the default search scope never finds them."""
    import unittest

    from r_doc_mcp.db import get_db

    rows = [{"id": "e1", "content": "c", "embedding": [1.0, 0.0], "metadata": {}},
            {"id": "e2", "content": "c", "embedding": [0.0, 1.0]},
            {"id": "e3", "content": "c", "embedding": [0.5, 0.5], "metadata": {"tags": ["a"], "doc_type": "nope"}}]
    try:
        client.post("/ingest/reset", headers=AUTH)
        with unittest.TestCase().assertLogs("r_doc_mcp.api", "WARNING") as logs:
            res = client.post("/ingest/upsert", json=rows, headers=AUTH)
        assert res.status_code == 200 and res.json() == {"upserted": 3, "documents": 3}, res.text
        assert "{None: 2, 'nope': 1}" in logs.output[0], logs.output
        with unittest.TestCase().assertNoLogs("r_doc_mcp.api", "WARNING"):
            client.post("/ingest/upsert", json=[{**rows[0], "metadata": {"doc_type": "docs"}}], headers=AUTH)
        updates = [{"id": "e1", "metadata": {}}, {"id": "e2", "metadata": {"a": 1}}, {"id": "ghost", "metadata": {"a": 1}}]
        res = client.post("/ingest/update", json=updates, headers=AUTH)
        assert res.status_code == 200 and res.json() == {"updated": 2}, res.text
        got = get_db().coll.get(ids=["e1", "e2", "ghost"], include=["metadatas"])
        assert dict(zip(got["ids"], got["metadatas"])) == {"e1": {"doc_type": "docs"}, "e2": {"a": 1}}, \
            "{} changes nothing; ghost isn't created"
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_writes_and_reset_take_turns():
    """Concurrent /ingest/done calls each read-modify-wrote the stamps, losing some; a write racing a reset
    held the collection reset() had just deleted: a NotFoundError 500."""
    from concurrent.futures import ThreadPoolExecutor

    def done(t):
        return client.post("/ingest/done", json={"doc_types": [t]}, headers=AUTH).status_code

    def write_or_reset(n):
        if n % 5 == 0:
            return client.post("/ingest/reset", headers=AUTH).status_code
        row = {"id": str(n), "content": "c", "embedding": [1.0, 0.0], "metadata": {"doc_type": "docs"}}
        return client.post("/ingest/upsert", json=[row], headers=AUTH).status_code

    try:
        with ThreadPoolExecutor(8) as pool:
            for _ in range(20):
                client.post("/ingest/reset", headers=AUTH)
                assert set(pool.map(done, [f"t{n}" for n in range(8)])) == {200}
                assert len(client.get("/health").json()["last_ingest"]) == 8, "a stamp was lost"
            codes = list(pool.map(write_or_reset, range(200)))
        assert set(codes) == {200}, codes
    finally:
        client.post("/ingest/reset", headers=AUTH)


def test_http_app_serves_api_and_mcp_in_one_process():
    # run last: http_app() mounts /mcp onto the shared app
    from r_doc_mcp.mcp_server import http_app

    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "0"}}}
    # MCP_HOST is 127.0.0.1 here, so FastMCP only accepts a localhost Host header
    with TestClient(http_app(), base_url="http://127.0.0.1:8001") as c:
        assert c.get("/health").status_code == 200, "api routes still match before the /mcp mount"
        res = c.post("/mcp", json=init, headers={"Accept": "application/json, text/event-stream"})
        # without the lifespan wiring /mcp fails: the session manager's task group never started
        assert res.status_code == 200 and '"serverInfo"' in res.text, res.text
        # stateless: a request needs no session ID nor handshake (a stateful server: 400 "Missing session
        # ID"), so a client's kept session survives a restart; json_response: plain JSON, no SSE framing
        res = c.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                     headers={"Accept": "application/json, text/event-stream"})
        assert res.status_code == 200 and res.json()["result"]["tools"][0]["name"] == "search_docs", res.text


if __name__ == "__main__":
    test_azure_embedding_clients()
    test_search_k_default_from_config()
    test_mcp_server_name_from_config()
    test_ingest_requires_token()
    test_ingest_and_search_roundtrip()
    test_search_rejects_k_below_1()
    test_embedding_search_filters_and_metadata()
    test_ingest_token_edge_cases()
    test_lookup_update_delete_roundtrip()
    test_lookup_by_doc_type()
    test_chunks_lists_a_whole_doc_type()
    test_none_metadata_value_removes_the_key()
    test_metadata_types_survive_a_lookup()
    test_new_ingest_routes_accept_empty_bodies()
    test_done_stamps_each_doc_types_last_ingest()
    test_bad_ingest_input_is_a_422()
    test_empty_metadata_unknown_ids_and_undeclared_doc_types()
    test_writes_and_reset_take_turns()
    test_unexpected_errors_are_json()
    test_fake_embedding_provider_searches_offline()
    test_mcp_search_docs_maps_its_arguments()
    test_mcp_searches_of_several_users_run_at_once()
    test_http_app_serves_api_and_mcp_in_one_process()
    print("api ingest/search self-check passed")
