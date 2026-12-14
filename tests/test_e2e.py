"""M1's done-when (docs/DESIGN.md section 5): `labkit run --limit 1` works on the synthetic statute corpus, with the
`hybrid` system, fake embeddings and fake answer and judge models (no network). Then a whole dev run is graded and
evaluated, so the result contract, the judge and the index build's cost record all pass through labkit itself."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import statutes

SRC = Path(__file__).resolve().parents[1] / "src"
PROMPTS = Path(__file__).parent / "data" / "prompts"
LABKIT = Path(sys.executable).with_name("labkit.exe" if sys.platform == "win32" else "labkit")

LABKIT_YAML = """golden:
  files: [golden.jsonl]
  pages: corpus/pages.jsonl
max_score: 2
answerable_default: answer_with_citation
behaviors:
  answer_with_citation: {group: answer, statuses: [answered]}
  abstain: {group: abstain, statuses: [abstained]}
pythonpath: [src]
modules: [graphrag_ko.system, graphrag_ko.judge]
measures: [retrieval, citation, status]
index_keys: [corpus, chunking, retrieval.tokenizer, embedding]
index_dir: out/index/{index_key}/{scope}
main_branch: main
"""

BASELINE = """name: 000_baseline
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

PRICING = """currency: USD
unit: per_1m_tokens
models:
  fake-answer: {input: 0.0, output: 0.0}
  fake-judge: {input: 0.0, output: 0.0}
  fake-embedding: {input: 0.0}
"""


@pytest.fixture
def statute_project(tmp_path, monkeypatch) -> Path:
    (tmp_path / "labkit.yaml").write_text(LABKIT_YAML, encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "baseline.yaml").write_text(BASELINE, encoding="utf-8")
    (tmp_path / "configs" / "pricing.yaml").write_text(PRICING, encoding="utf-8")
    (tmp_path / "prompts").mkdir()
    for name in ("answer_v1.md", "judge_v1.md"):
        (tmp_path / "prompts" / name).write_bytes((PROMPTS / name).read_bytes())
    statutes.write_project_data(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LABKIT_ROOT", raising=False)
    return tmp_path


def labkit(project: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(LABKIT), *args], cwd=project, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})


def build_index(project: Path) -> dict:
    run = subprocess.run([sys.executable, "-m", "graphrag_ko.index", "--config", "configs/baseline.yaml"], cwd=project,
                         capture_output=True, text=True, encoding="utf-8",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})
    assert run.returncode == 0, run.stderr
    (build,) = (project / "out" / "index").glob("*/default/build.json")
    return json.loads(build.read_text(encoding="utf-8"))


def test_golden_check_passes_on_the_statute_corpus(statute_project):
    run = labkit(statute_project, "golden-check", "--split", "dev")
    assert run.returncode == 0, run.stdout + run.stderr


def test_smoke_run_of_one_question_then_show(statute_project):
    record = build_index(statute_project)
    assert record["calls"] and {c["kind"] for c in record["calls"]} == {"embedding"}
    run = labkit(statute_project, "run", "--config", "configs/baseline.yaml", "--split", "dev", "--limit", "1")
    assert run.returncode == 0, run.stdout + run.stderr
    show = labkit(statute_project, "show", "dev_000_baseline", "--json")
    assert show.returncode == 0, show.stdout + show.stderr
    assert "S01" in show.stdout and "answered" in show.stdout


def test_a_whole_dev_run_is_graded_and_evaluated(statute_project):
    build_index(statute_project)
    for args in (("run", "--config", "configs/baseline.yaml", "--split", "dev"),
                 ("grade", "--experiment", "dev_000_baseline"),
                 ("evaluate", "--experiment", "dev_000_baseline")):
        run = labkit(statute_project, *args)
        assert run.returncode == 0, f"{args}: {run.stdout}{run.stderr}"
    summary = json.loads((statute_project / "results" / "dev_000_baseline" / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_questions"] == len(statutes.GOLDEN)
    assert summary["cost"]["index_build_usd"] == 0.0  # build.json was found and priced
    assert set(summary["by_set"]) == {"single", "multi", "unanswerable"}
