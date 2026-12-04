import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from r_doc_mcp.api import _keyword_rank

docs = [
    "PIC-SURE offers an API for querying data.",
    "The pic-sure user guide covers API basics and API auth.",
    "Unrelated text about dbGaP.",
]
metas = [{"i": 0}, {"i": 1}, {"i": 2}]

hits = _keyword_rank("PIC-SURE guide", docs, metas, k=5)
# doc 1 matches both terms (case-insensitively), doc 0 one, doc 2 none
assert [h["metadata"]["i"] for h in hits] == [1, 0], hits
assert hits[0]["score"] == 2.0, hits[0]

# punctuation in the query is stripped; k caps the results
hits = _keyword_rank('"API",', docs, metas, k=1)
assert len(hits) == 1 and hits[0]["metadata"]["i"] == 1, hits  # 2 occurrences beats 1

# fuzzy: punctuation-insensitive and typo-tolerant
hits = _keyword_rank("PICSURE", docs, metas, k=5)
assert len(hits) == 2, hits  # matches "PIC-SURE" / "pic-sure"
hits = _keyword_rank("picsur", docs, metas, k=5)  # typo, one letter short
assert len(hits) == 2, hits

assert _keyword_rank("nomatch", docs, metas, k=5) == []

# whole words only: "api" used to score twice inside "rapid therapist" and outrank the real hit
hits = _keyword_rank("api", ["A rapid therapist.", "The API."], [{"i": 0}, {"i": 1}], k=5)
assert [(h["metadata"]["i"], h["score"]) for h in hits] == [(1, 1.0)], hits

# the fuzzy cutoff comes from config: raise it to "identical only" and the typo stops matching
from r_doc_mcp import api, config

hits = _keyword_rank("picsuer", docs, metas, k=5)  # transposed letters: only a fuzzy match finds it
assert len(hits) == 2, hits
assert api.KEYWORD_FUZZY_CUTOFF is config.KEYWORD_FUZZY_CUTOFF
api.KEYWORD_FUZZY_CUTOFF = 1.0
try:
    assert _keyword_rank("picsuer", docs, metas, k=5) == [], "cutoff 1.0 must kill the fuzzy match"
finally:
    api.KEYWORD_FUZZY_CUTOFF = config.KEYWORD_FUZZY_CUTOFF

# common words don't count: a long chunk full of them ("is", "a", "to") outranked the one that answers
answer = "Cloud credits: new users can request pilot funding to cover usage costs."
chatter = "This is a guide to the name of a workspace. It is required to pick one, and a name is how you find it."
hits = _keyword_rank("is a name required to request cloud credits", [chatter, answer], [{"i": 0}, {"i": 1}], k=5)
assert [h["metadata"]["i"] for h in hits] == [1, 0], hits
assert _keyword_rank("the", ["the end"], [{}], k=1), "a query of only common words still searches them"

# a term with a digit is an id or version: one spelled close is another one, not a typo
hits = _keyword_rank("phs000179", ["Study phs000178; phs000178 again.", "Study phs000179."], [{"i": 0}, {"i": 1}], k=5)
assert [h["metadata"]["i"] for h in hits] == [1], hits
hits = _keyword_rank("TLS1.2", ["Only TLS1.3 TLS1.3 is supported.", "TLS1.2 is deprecated."], [{"i": 0}, {"i": 1}], k=5)
assert [h["metadata"]["i"] for h in hits] == [1], hits

# non-ASCII letters are kept: "数据" used to normalize to nothing
hits = _keyword_rank("数据", ["数据 访问 指南", "other"], [{"i": 0}, {"i": 1}], k=5)
assert [h["metadata"]["i"] for h in hits] == [0], hits

print("keyword ranking self-check passed")
