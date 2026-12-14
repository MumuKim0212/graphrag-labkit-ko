"""Test fixtures that do not depend on the project's own corpus, golden set or configs.

The project's corpus/, golden/ and configs/ will be replaced by real ones; the tests use the synthetic corpus in
tests/ (synthetic.py, data/pages.jsonl, data/golden.jsonl) and write their own labkit.yaml and config.
"""

import json
import shutil
from pathlib import Path

import pytest

import statutes
import synthetic

DATA = Path(__file__).parent / "data"
PROMPTS = DATA / "prompts"

LABKIT_YAML = """golden:
  files: [golden.jsonl]
  pages: corpus/pages.jsonl
max_score: 2
answerable_default: answer_with_citation
behaviors:
  answer_with_citation: {group: answer, statuses: [answered]}
  abstain: {group: abstain, statuses: [abstained]}
pythonpath: [src]
modules: [graphrag_ko.system, graphrag_ko.judge, graphrag_ko.measures]
measures: [retrieval, citation, status, all_targets, expansion]
index_keys: [corpus, chunking, retrieval.tokenizer, embedding]
index_dir: out/index/{index_key}/{scope}
main_branch: main
"""

BASELINE = """name: 000_baseline
card: null
description: test config
system: hybrid
corpus:
  pages: corpus/pages.jsonl
chunking:
  max_chars: 80
retrieval:
  method: bm25
  tokenizer: ko_kiwi
  k: 3
  pool: 10
"""


@pytest.fixture(scope="session")
def synthetic_raw(tmp_path_factory) -> Path:
    """The three synthetic PDFs, written once per test session."""
    out = tmp_path_factory.mktemp("raw")
    synthetic.write_pdfs(out)
    return out


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    """A labkit project in a temporary folder with the synthetic pages and golden set."""
    (tmp_path / "labkit.yaml").write_text(LABKIT_YAML, encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "baseline.yaml").write_text(BASELINE, encoding="utf-8")
    (tmp_path / "corpus").mkdir()
    shutil.copy(DATA / "pages.jsonl", tmp_path / "corpus" / "pages.jsonl")
    (tmp_path / "golden").mkdir()
    shutil.copy(DATA / "golden.jsonl", tmp_path / "golden" / "golden.jsonl")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LABKIT_ROOT", raising=False)
    return tmp_path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


STATUTE_LABKIT_YAML = """golden:
  files: [golden.jsonl]
  pages: corpus/pages.jsonl
max_score: 2
answerable_default: answer_with_citation
behaviors:
  answer_with_citation: {group: answer, statuses: [answered]}
  abstain: {group: abstain, statuses: [abstained]}
pythonpath: [src]
modules: [graphrag_ko.system, graphrag_ko.judge, graphrag_ko.measures]
measures: [retrieval, citation, status, all_targets, expansion]
index_keys: [corpus, chunking, retrieval.tokenizer, embedding, graph]
index_dir: out/index/{index_key}/{scope}
main_branch: main
"""

STATUTE_BASELINE = """name: 000_baseline
card: null
description: hybrid over the synthetic statutes, fake models
system: hybrid
corpus:
  pages: corpus/pages.jsonl
chunking:
  max_chars: 200
retrieval:
  method: hybrid
  tokenizer: ko_kiwi_content
  k: 3
  pool: 6
embedding: {provider: fake, model: fake-embedding, dims: 64}
answer: {provider: fake, model: fake-answer, prompt: prompts/answer_v1.md, temperature: 0}
judge: {name: rubric-v1, provider: fake, model: fake-judge, prompt: prompts/judge_v1.md}
run: {concurrency: 2, timeout_s: 60, max_retries: 0}
"""

STATUTE_GRAPH = """base: baseline.yaml
name: 001_graph_rules
card: null
description: rule-based graph from ontology/v1.yaml
graph:
  ontology: ontology/v1.yaml
  builder: rules
"""

PRICING = """currency: USD
unit: per_1m_tokens
models:
  fake-answer: {input: 0.0, output: 0.0}
  fake-judge: {input: 0.0, output: 0.0}
  fake-embedding: {input: 0.0}
  fake-extract: {input: 0.0, output: 0.0}
"""


@pytest.fixture
def statute_project(tmp_path, monkeypatch) -> Path:
    """A labkit project over the synthetic statutes (statutes.py): hybrid baseline with fake models, a graph config
    (configs/graph.yaml) with the test ontology as ontology/v1.yaml."""
    (tmp_path / "labkit.yaml").write_text(STATUTE_LABKIT_YAML, encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "baseline.yaml").write_text(STATUTE_BASELINE, encoding="utf-8")
    (tmp_path / "configs" / "pricing.yaml").write_text(PRICING, encoding="utf-8")
    (tmp_path / "prompts").mkdir()
    for name in ("answer_v1.md", "judge_v1.md"):
        (tmp_path / "prompts" / name).write_bytes((PROMPTS / name).read_bytes())
    (tmp_path / "configs" / "graph.yaml").write_text(STATUTE_GRAPH, encoding="utf-8")
    (tmp_path / "ontology").mkdir()
    (tmp_path / "ontology" / "v1.yaml").write_bytes((DATA / "ontology_statutes.yaml").read_bytes())
    statutes.write_project_data(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LABKIT_ROOT", raising=False)
    return tmp_path
