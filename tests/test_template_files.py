"""The template's own project files (M5): labkit.yaml, configs/baseline.yaml, configs/examples/ and prompts/ load,
name registered systems and modules, and every example config passes the checks its system makes at start-up. No
model is called (systems are built, not run)."""

import shutil
from pathlib import Path

import pytest

from labkit.config import load_config
from labkit.project import load_project
from labkit.systems import build_system
from graphrag_ko import promptfile
from graphrag_ko.graph_retrieve import expansion_settings
from graphrag_ko.graph_store import graph_settings
from graphrag_ko.system import ANSWER_FIELDS, DECOMPOSE_FIELDS

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((REPO / "configs" / "examples").glob("*.yaml"))
PROMPT_FIELDS = {"answer_v1": ANSWER_FIELDS, "judge_v1": ("question", "expected_behavior", "target_answer", "evidence",
                                                          "status", "answer"),
                 "extract_v1": ("ontology", "text"), "extract_open_v1": ("text",), "decompose_v1": DECOMPOSE_FIELDS,
                 "closed_book_v1": DECOMPOSE_FIELDS}


@pytest.fixture
def template(tmp_path, monkeypatch):
    """A copy of the template's project files; the examples sit in configs/ as a task would put them."""
    for name in ("labkit.yaml",):
        shutil.copy(REPO / name, tmp_path / name)
    shutil.copytree(REPO / "prompts", tmp_path / "prompts")
    (tmp_path / "configs").mkdir()
    for path in [REPO / "configs" / "baseline.yaml", REPO / "configs" / "pricing.yaml", *EXAMPLES]:
        shutil.copy(path, tmp_path / "configs" / path.name)
    shutil.copy(REPO / "configs" / "examples" / "graph-rules.yaml", tmp_path / "configs" / "001-graph-rules.yaml")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LABKIT_ROOT", raising=False)
    return tmp_path


def test_labkit_yaml_loads_the_template_modules_and_measures(template):
    project = load_project(template)
    assert project["modules"] == ["graphrag_ko.system", "graphrag_ko.judge", "graphrag_ko.measures"]
    assert {"all_targets", "expansion"} <= set(project["measures"])
    assert "graph" in project["index_keys"] and "expansion" not in project["index_keys"]


@pytest.mark.parametrize("name", sorted(PROMPT_FIELDS))
def test_each_template_prompt_has_exactly_its_placeholders(name):
    system, user = promptfile.load(REPO / "prompts" / f"{name}.md", PROMPT_FIELDS[name])
    assert system.strip() and user.strip()


def test_every_prompt_file_is_checked():
    assert {p.stem for p in (REPO / "prompts").glob("*.md")} - {"README"} == set(PROMPT_FIELDS)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_each_example_config_builds_its_system(template, path):
    import graphrag_ko.judge  # noqa: F401  (registers rubric-v1, as labkit.yaml's modules would)

    cfg = load_config(template / "configs" / path.name)
    assert cfg["card"] == f"experiments/{cfg['name'][:3]}-{path.stem}.md"
    assert cfg["answer"]["model"] != cfg["judge"]["model"]
    if "graph" in cfg:
        graph_settings(cfg)
    if cfg["system"] == "graph":
        expansion_settings(cfg, "graph")
    system = build_system(cfg)
    for key in ("answer", "decompose"):
        prompt = (cfg.get(key) or {}).get("prompt")
        if prompt:
            assert (template / prompt).is_file(), prompt
    assert callable(getattr(system, "run", None))


def test_the_baseline_builds_the_hybrid_system(template):
    cfg = load_config(template / "configs" / "baseline.yaml")
    assert cfg["system"] == "hybrid" and cfg["retrieval"]["method"] == "hybrid"
    assert build_system(cfg).k == cfg["retrieval"]["k"]


def test_the_demo_runs_the_quick_start_without_a_key(tmp_path, capsys):
    from graphrag_ko import demo

    folder = tmp_path / "demo"
    assert demo.main([str(folder)]) == 0
    out = capsys.readouterr().out
    assert out.count("target_recall: B = ") == 3 and "multi" in out
    assert len([p for p in (folder / "results").iterdir() if p.is_dir()]) == 4
    assert demo.main([str(folder)]) == 2  # an existing folder is never written over
