import datetime
import difflib
import logging
import os
import re
import secrets
from collections import Counter
from typing import Annotated, Literal

from chromadb.errors import DuplicateIDError, InvalidArgumentError
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse
from openai import APIError
from pydantic import BaseModel, Field

from .config import API_HOST, API_PORT, KEYWORD_FUZZY_CUTOFF, SEARCH_K, doc_types, get_emb
from .db import get_db

log = logging.getLogger(__name__)
app = FastAPI(title=f"{doc_types()['project']} Doc RAG", version="0.1", description="Search + ingest doc RAG service")


async def _as_json_error(request, exc):
    # unhandled => plain-text 500, and every client dies on .json() instead of seeing the cause.
    # APIError: embedding provider unreachable, expired key, rate limit (openai/azure/vllm — not ollama).
    # ValueError: a bad *_MODEL_PROVIDER / DB_BACKEND in .env, which otherwise reads as a mystery 500.
    # Exception: anything else, e.g. the DB rejecting a query embedding of the wrong size.
    status = 502 if isinstance(exc, APIError) else 500
    if isinstance(exc, (InvalidArgumentError, DuplicateIDError)) and request.url.path.startswith("/ingest/"):
        # chroma refused the pushed batch (an empty or repeated id, embeddings of mixed size or not the
        # collection's): the pusher's to fix, so a 422. On /search the same error is this server's config: a 500
        status = 422
    return JSONResponse(status_code=status, content={"detail": f"{type(exc).__name__}: {exc}"})


app.add_exception_handler(APIError, _as_json_error)
app.add_exception_handler(ValueError, _as_json_error)
app.add_exception_handler(InvalidArgumentError, _as_json_error)
app.add_exception_handler(DuplicateIDError, _as_json_error)
app.add_exception_handler(Exception, _as_json_error)


class SearchRequest(BaseModel):
    query: str
    # 0 or less: a 422 the agent can correct, not "no results"; over 1000: chroma overflows at 2**32 (a 500)
    k: int = Field(SEARCH_K, ge=1, le=1000)
    # embedding = semantic similarity (score is a distance, lower = better);
    # keyword = case-insensitive word-match count (score is a count, higher = better)
    mode: Literal["embedding", "keyword"] = "embedding"
    doc_type: str | None = None  # CSV of types, e.g. "page,faq"; None = default_types()
    # inclusive date range; only chunks whose source carried a date match, so a date filter
    # implicitly narrows to those
    date_from: datetime.date | None = None
    date_to: datetime.date | None = None


def default_types():
    # default search scope: the doc_types.yaml entries flagged default. Time-sensitive or niche
    # types (events, people) pollute general search — leave them default: false and ask by name
    return [name for name, t in doc_types()["types"].items() if t["default"]]


def _norm(text: str) -> str:
    # lowercase and drop punctuation inside words, so "picsure" matches "PIC-SURE"; \w keeps é and 数据
    return re.sub(r"[^\w\s]", "", text.casefold())


# common words a question brings along: nearly every long chunk has them, and outranked the chunk that
# has the words that matter (a query of only these still searches them)
_STOPWORDS = frozenset({"a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how", "i",
                        "in", "is", "of", "on", "or", "the", "to", "what", "when", "where", "which", "who", "why", "with",
                        "you", "your"})


def _keyword_rank(query: str, docs: list, metas: list, k: int) -> list:
    """Rank docs by fuzzy word matches — case-, punctuation- and small-typo-
    insensitive, common words ignored. Docs matching more distinct query terms rank first, then by
    total occurrences; score = total occurrences."""
    terms = set(_norm(query).split())
    terms = (terms - _STOPWORDS) or terms
    texts = [_norm(content) for content in docs]
    # typo tolerance: also count corpus words spelled close to each term, except a term with a digit:
    # an id or version (phs000179, TLS1.2) spelled close is another one, not a typo
    # ponytail: difflib over the whole filtered vocab per query, on top of the
    # full-collection scan — swap in a real FTS/fuzzy index if this gets slow
    vocab = list({w for text in texts for w in text.split()})
    variants = {t: {t} if re.search(r"\d", t) else
                {t, *difflib.get_close_matches(t, vocab, n=5, cutoff=KEYWORD_FUZZY_CUTOFF)} for t in terms}
    scored = []
    for text, content, meta in zip(texts, docs, metas):
        words = Counter(text.split())  # whole words: "api" must not count inside "rapid"
        counts = [sum(words[v] for v in variants[t]) for t in terms]
        matched = sum(1 for c in counts if c)
        if matched:
            scored.append((matched, sum(counts), content, meta))
    scored.sort(key=lambda s: (-s[0], -s[1]))
    return [{"content": c, "metadata": m, "score": float(total)}
            for matched, total, c, m in scored[:k]]


@app.get("/health")
def health():
    return {"status": "ok", "documents": get_db().count(), "last_ingest": get_db().last_ingest()}


@app.post("/search")
def search(req: SearchRequest):
    types = [t.strip() for t in (req.doc_type or "").split(",") if t.strip()]
    if not types and not (req.date_from or req.date_to):
        # a date filter already narrows to the dated types (event/update) — keeping the
        # default scope there would contradict it and match nothing
        types = default_types()
    date_from = int(req.date_from.strftime("%Y%m%d")) if req.date_from else None
    date_to = int(req.date_to.strftime("%Y%m%d")) if req.date_to else None
    if req.mode == "keyword":
        # ponytail: full scan of the filtered collection per query — move to a real
        # FTS index if the collection outgrows memory
        docs, metas = get_db().scan(types, date_from, date_to)
        return _keyword_rank(req.query, docs, metas, req.k)
    return get_db().search(get_emb().embed_query(req.query), req.k, types, date_from, date_to)


@app.get("/chunks")  # not /docs: FastAPI serves its Swagger UI there
def chunks(doc_type: str, limit: int | None = Query(None, ge=1)):
    """Every chunk of these doc_types (CSV), unranked, each {content, metadata}: for a small type a client
    lists rather than searches, e.g. the forms a side panel can prefill (?doc_type=form, bdc-assist#64).
    limit: at most that many."""
    types = [t.strip() for t in doc_type.split(",") if t.strip()]
    if not types:  # scan() with no types is the whole collection
        raise HTTPException(status_code=422, detail="name a doc_type, e.g. ?doc_type=form")
    declared = doc_types()["types"]
    # 404, not []: a misspelt or undeclared type must not read as "none ingested yet"
    if unknown := [t for t in types if declared and t not in declared]:
        raise HTTPException(status_code=404, detail=f"doc_type not in doc_types.yaml: {', '.join(unknown)} "
                                                    f"(declared: {', '.join(declared)})")
    contents, metas = get_db().scan(types, limit=limit)
    return [{"content": c, "metadata": m} for c, m in zip(contents, metas)]


# --- ingest API: r-doc-builder pushes finished {id, content, embedding, metadata}
# records here; this service never builds content itself ---

# records or values per ingest request: chroma refuses batches over 5461, and SQLite queries over 32766 values
MAX_BATCH = 5000


class Chunk(BaseModel):
    id: str = Field(min_length=1)
    content: str
    embedding: list[float] = Field(min_length=1)
    metadata: dict = {}


def _require_ingest_token(authorization: str | None = Header(default=None)):
    token = os.getenv("INGEST_TOKEN")
    if not token:
        raise HTTPException(status_code=403, detail="ingest disabled: set INGEST_TOKEN on the server")
    # bytes: compare_digest raises on non-ASCII str, which a crafted header turned into a 500
    if not secrets.compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
        raise HTTPException(status_code=401, detail="bad ingest token")


# a route dependency runs before the body is validated: a caller without the token gets its 401, not the
# schema's 422 details, and no validation work
_INGEST = [Depends(_require_ingest_token)]


def _scalar_meta(meta: dict) -> dict:
    # backends only accept scalar metadata values; None passes: it deletes that key (see db.py)
    return {k: v for k, v in meta.items() if v is None or isinstance(v, (str, int, float, bool))}


@app.post("/ingest/upsert", dependencies=_INGEST)
def ingest_upsert(chunks: Annotated[list[Chunk], Body(max_length=MAX_BATCH)]):
    if not chunks:
        return {"upserted": 0, "documents": get_db().count()}
    declared = doc_types()["types"]
    if undeclared := Counter(c.metadata.get("doc_type") for c in chunks
                             if declared and c.metadata.get("doc_type") not in declared):
        # a warning, not a 422: r-doc-builder pushes untyped chunks (ad-hoc files, entries without a doc_type)
        log.warning("upsert: chunks of doc_types not in doc_types.yaml (None: no doc_type), outside the default "
                    "search scope and unknown to search_docs: %s", dict(undeclared))
    get_db().upsert(
        ids=[c.id for c in chunks],
        contents=[c.content for c in chunks],
        embeddings=[c.embedding for c in chunks],
        # None, not {}: chroma refuses the whole batch over one empty metadata
        metadatas=[_scalar_meta(c.metadata) or None for c in chunks],
    )
    return {"upserted": len(chunks), "documents": get_db().count()}


class LookupRequest(BaseModel):
    sources: list[str] = Field([], max_length=MAX_BATCH)
    doc_types: list[str] = Field([], max_length=MAX_BATCH)


class MetadataUpdate(BaseModel):
    id: str = Field(min_length=1)
    metadata: dict


@app.post("/ingest/lookup", dependencies=_INGEST)
def ingest_lookup(req: LookupRequest):
    """Stored {id: metadata} of every chunk whose source or doc_type is listed. r-doc-builder diffs a
    file against it by source (unchanged chunks skipped, metadata-only changes updated, dropped chunks
    deleted), and --prune asks by doc_type for documents no longer in any source."""
    return get_db().lookup(req.sources, req.doc_types)


@app.post("/ingest/update", dependencies=_INGEST)
def ingest_update(updates: Annotated[list[MetadataUpdate], Body(max_length=MAX_BATCH)]):
    """Metadata only: content and vectors stay, so a re-labelled chunk costs no embedding. updated counts
    the ids stored; the others are skipped."""
    if not updates:
        return {"updated": 0}
    return {"updated": get_db().update_metadata([u.id for u in updates],
                                                [_scalar_meta(u.metadata) or None for u in updates])}


@app.post("/ingest/delete", dependencies=_INGEST)
def ingest_delete(ids: Annotated[list[str], Body(max_length=MAX_BATCH)]):
    before = get_db().count()
    if ids:
        get_db().delete(ids)
    documents = get_db().count()
    return {"deleted": before - documents, "documents": documents}


class DoneRequest(BaseModel):
    doc_types: list[str]


@app.post("/ingest/done", dependencies=_INGEST)
def ingest_done(req: DoneRequest):
    """r-doc-builder finished pushing these doc_types (every upsert, update and delete stored), changed
    or not: stamp them with this server's UTC time, which /health reports as their last successful ingest."""
    if req.doc_types:
        get_db().mark_ingested(req.doc_types, datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"))
    return {"last_ingest": get_db().last_ingest()}


@app.post("/ingest/reset", dependencies=_INGEST)
def ingest_reset():
    get_db().reset()
    return {"status": "reset"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=API_HOST, port=API_PORT)
