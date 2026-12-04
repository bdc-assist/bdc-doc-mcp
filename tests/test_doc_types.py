"""doc_types.yaml drives the default search scope and the search_docs tool description;
prompts.yaml holds the description's wording."""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["CONFIG_DIR"] = str(ROOT / "examples" / "bdc")  # read once when config is imported below

from r_doc_mcp import config
from r_doc_mcp.api import default_types
from r_doc_mcp.mcp_server import tool_description

cfg = config.doc_types()
assert cfg["project"] == "NHLBI BioData Catalyst®"
assert list(cfg["types"]) == ["docs", "page", "faq", "video", "form", "fellow", "update", "event"]
assert default_types() == ["docs", "page", "faq", "video"], "form is listed via GET /chunks, not searched by default"
desc = tool_description()
for name, t in cfg["types"].items():
    assert f"- {name}: {t['description']}" in desc, name
assert "only docs, page, faq, video are searched" in desc
assert desc.startswith("Search the NHLBI BioData Catalyst® documentation database.")
assert f"(default {config.SEARCH_K})" in desc
assert '"picsure" finds "PIC-SURE"' in desc, "BDC wording comes from examples/bdc/prompts.yaml"
assert "{" not in desc, "every placeholder filled"

config.doc_types.cache_clear()
config.prompts.cache_clear()
config.CONFIG_DIR = str(ROOT / "config")  # CONFIG_DIR is read once at import; patch the module-level name (the test convention)
assert default_types() == ["docs"], "template declares docs as the only default"
assert "- docs:" in tool_description()
assert "PIC-SURE" not in tool_description(), "template wording, not BDC's"

config.doc_types.cache_clear()
empty = ROOT / "tests" / "_empty_config"
empty.mkdir(exist_ok=True)
(empty / "doc_types.yaml").write_text("project: Empty\n", encoding="utf-8")
shutil.copy(ROOT / "config" / "prompts.yaml", empty)
try:
    config.CONFIG_DIR = str(empty)
    assert default_types() == [], "no types => no default scope => unfiltered search"
    assert "every type is searched" in tool_description()
    # a quoted default ("false" is a true string) and a plain-string spec stop the server at startup, file named
    for text in ('types:\n  event:\n    default: "false"\n', "types:\n  misc: just a description\n"):
        (empty / "doc_types.yaml").write_text(text, encoding="utf-8")
        config.doc_types.cache_clear()
        try:
            config.doc_types()
            raise AssertionError(f"accepted: {text!r}")
        except TypeError as e:
            assert "doc_types.yaml" in str(e), e
finally:
    shutil.rmtree(empty)
    config.doc_types.cache_clear()
    config.prompts.cache_clear()
    config.CONFIG_DIR = str(ROOT / "examples" / "bdc")

# each CONFIG_DIR gets its own collection in the shared DB, so examples never overwrite each other's chunks
import subprocess
out = subprocess.run([sys.executable, "-c", "from r_doc_mcp import config; print(config.COLLECTION_NAME)"],
                     capture_output=True, text=True, cwd=ROOT,
                     env={**os.environ, "CONFIG_DIR": "examples/bdc/", "COLLECTION_NAME": ""})  # empty = unset, and beats .env
assert out.stdout.strip() == "bdc", out.stdout + out.stderr

# a collection name chroma refuses (a CONFIG_DIR folder "my docs") and a cutoff off difflib's 0-1 scale failed
# every request; now the server doesn't start
for bad in ({"CONFIG_DIR": "my docs", "COLLECTION_NAME": ""}, {"KEYWORD_FUZZY_CUTOFF": "80"}):
    out = subprocess.run([sys.executable, "-c", "import r_doc_mcp.config"], capture_output=True, text=True, cwd=ROOT,
                         env={**os.environ, **bad}, check=False)
    assert out.returncode != 0 and "ValueError" in out.stderr, (bad, out.stderr[-300:])

# the fake corpus (r-doc-builder's examples/fixture) stays BDC-shaped: same doc_types and default scope,
# its own collection, and a tool description with every placeholder filled
import yaml
fixture, bdc = (yaml.safe_load((ROOT / "examples" / name / "doc_types.yaml").read_text(encoding="utf-8"))
                for name in ("fixture", "bdc"))
assert {n: t["default"] for n, t in fixture["types"].items()} == {n: t["default"] for n, t in bdc["types"].items()}
out = subprocess.run([sys.executable, "-c", "from r_doc_mcp import config; from r_doc_mcp.mcp_server import tool_description; "
                      "d = tool_description(); print(config.COLLECTION_NAME, '{' not in d and 'fixture platform' in d)"],
                     capture_output=True, text=True, cwd=ROOT,
                     env={**os.environ, "CONFIG_DIR": "examples/fixture", "COLLECTION_NAME": ""})
assert out.stdout.split() == ["fixture", "True"], out.stdout + out.stderr

print("doc_types self-check passed")
