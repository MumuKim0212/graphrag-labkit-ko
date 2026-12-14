"""graph_build, graph_validate and graph_inspect on a temporary statute project (conftest.py `statute_project`):
one keyed folder, a build record that refuses a stale graph, validation errors refused, and the inspect views."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from labkit.config import load_config
from graphrag_ko import graph_build, graph_rules, graph_store, index
from graphrag_ko.graph_inspect import NotFound, neighborhood, seeds_for_entity, seeds_for_unit, to_mermaid
from graphrag_ko.graph_validate import validate
from graphrag_ko.ontology import load

SRC = Path(__file__).resolve().parents[1] / "src"


def cfg_of(project):
    return load_config(project / "configs" / "graph.yaml")


def module(project, name: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", f"graphrag_ko.{name}", "--config", "configs/graph.yaml", *args],
                          cwd=project, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})


@pytest.fixture
def built(statute_project):
    cfg = cfg_of(statute_project)
    return statute_project, cfg, graph_build.build(cfg)


def test_the_graph_is_built_into_the_index_folder_with_its_record(built):
    project, cfg, folder = built
    assert folder == index.index_folder(cfg)
    assert folder != index.index_folder(load_config(project / "configs" / "baseline.yaml"))  # `graph` is an index key
    record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    g = record["graph"]
    assert g["ontology"] == "ontology/v1.yaml" and g["ontology_version"] == "test-v1" and g["builder"] == "rules"
    assert g["versions"]["rules"] == graph_rules.RULES_VERSION and len(g["ontology_sha256"]) == 64 and g["build_id"] == 0
    assert g["validation"]["ok"] and g["validation"]["provenance_coverage"] == 1.0
    assert g["validation"]["counts"]["undefined"] == 1 and g["nodes_by_class"]["Article"] == 15
    nodes, edges, aliases = graph_store.load(folder)
    assert (len(nodes), len(edges), len(aliases)) == (g["nodes"], g["edges"], g["aliases"])
    assert record["calls"] == [c for c in record["calls"] if c["kind"] == "embedding"]  # rules make no model call
    assert graph_store.verify(folder, cfg) == []


def test_a_folder_is_written_once_and_index_refuses_a_graph_config(built):
    project, cfg, _ = built
    with pytest.raises(FileExistsError):
        graph_build.build(cfg)
    run = subprocess.run([sys.executable, "-m", "graphrag_ko.index", "--config", "configs/graph.yaml"], cwd=project,
                         capture_output=True, text=True, encoding="utf-8",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})
    assert run.returncode == 2 and "graph_build" in run.stderr


def test_an_edited_ontology_makes_the_graph_stale(built):
    project, cfg, folder = built
    path = project / "ontology" / "v1.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("version: test-v1", "version: test-v1b"), encoding="utf-8")
    (problem,) = graph_store.verify(folder, cfg)
    assert "ontology_sha256" in problem and "frozen" in problem
    run = module(project, "graph_validate")
    assert run.returncode == 2 and "ontology_sha256" in run.stderr


def test_an_index_built_without_a_graph_is_not_a_graph_index(statute_project):
    cfg = cfg_of(statute_project)
    folder = index.build(cfg)  # what `python -m graphrag_ko.index` would write, were it not refused
    problems = graph_store.verify(folder, cfg)
    assert any("no graph record" in p for p in problems)
    assert graph_store.verify(index.index_folder(cfg) / "elsewhere", cfg)[0].startswith("no graph index")


def test_a_graph_with_errors_is_not_marked_as_built(statute_project, monkeypatch):
    cfg = cfg_of(statute_project)
    real = graph_rules.build

    def broken(*args):
        nodes, edges, aliases, stats = real(*args)
        nodes[0] = {**nodes[0], "provenance": []}
        return nodes, edges, aliases, stats
    monkeypatch.setattr(graph_rules, "build", broken)
    with pytest.raises(graph_build.GraphErrors, match="no_provenance"):
        graph_build.build(cfg)
    assert not (index.index_folder(cfg) / "build.json").exists()


def test_a_broken_ontology_stops_the_build_before_any_embedding(statute_project, monkeypatch):
    path = statute_project / "ontology" / "v1.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("document_class: Ordinance", "document_class: Law"),
                    encoding="utf-8")
    monkeypatch.setattr(index, "embed_chunks", lambda *a: pytest.fail("embedded before the ontology was checked"))
    run = module(statute_project, "graph_build")
    assert run.returncode == 1 and "OntologyError" in run.stderr and "Traceback" not in run.stderr


def test_validate_names_each_kind_of_error(built):
    project, cfg, folder = built
    ontology = load(project / "ontology" / "v1.yaml")
    nodes, edges, _ = graph_store.load(folder)
    ids = {c["chunk_id"] for c in index.read_pages(folder / "chunks.jsonl")}
    assert validate(ontology, nodes, edges, ids)["ok"]
    article = next(n for n in nodes if n["class"] == "Article")
    term = next(n for n in nodes if n["class"] == "Term")
    bad_edges = edges + [
        {"source": article["id"], "target": term["id"], "relation": "refers_to", "provenance": article["provenance"], "evidence": []},
        {"source": article["id"], "target": "Article:nowhere", "relation": "refers_to", "provenance": [], "evidence": []},
        {"source": article["id"], "target": term["id"], "relation": "mentions", "provenance": [{"chunk_id": "x#p1#c0", "source": "x", "page": 1}], "evidence": []},
    ]
    bad_nodes = nodes + [{**term, "id": "Term:장애 인", "name": "장애 인"}, {**term, "id": "Actor:시장", "class": "Actor"}]
    report = validate(ontology, bad_nodes, bad_edges, ids)
    assert not report["ok"]
    assert {k for k, v in report["counts"].items() if v} >= {"domain_range", "dangling", "no_provenance",
                                                              "unknown_relation", "unknown_units", "unknown_class",
                                                              "duplicate_candidates", "orphans", "undefined"}
    assert report["schema_conformance"] == round(1 - 3 / len(bad_edges), 6)
    assert report["warnings"]["duplicate_candidates"] == ["Term:장애 인 | Term:장애인"]


def test_cardinality_is_a_warning(built):
    project, _, folder = built
    ontology = load(project / "ontology" / "v1.yaml")
    next(r for r in ontology.relations if r.name == "contains").max_targets = 3
    nodes, edges, _ = graph_store.load(folder)
    report = validate(ontology, nodes, edges, {u["chunk_id"] for n in nodes for u in n["provenance"]})
    assert report["ok"] and report["counts"]["cardinality"] == 2  # 주차장 조례 holds 8 articles, 복지 4


def test_inspect_neighborhoods_and_mermaid(built):
    _, _, folder = built
    nodes, edges, _ = graph_store.load(folder)
    (seed,) = seeds_for_entity(nodes, "가람시 주차장 조례 제5조")
    picked, kept = neighborhood(nodes, edges, [seed], hops=1, max_nodes=40)
    ids = [n["id"] for n in picked]
    assert ids[0] == seed and "Article:가람시 장애인 복지 조례 제2조" in ids and "Article:가람시 장애인 복지 조례 제3조" in ids
    assert all(e["source"] in ids and e["target"] in ids for e in kept)
    assert len(neighborhood(nodes, edges, [seed], hops=0, max_nodes=40)[0]) == 1
    assert len(neighborhood(nodes, edges, [seed], hops=2, max_nodes=5)[0]) == 5
    unit = seeds_for_unit(nodes, edges, "가람시 장애인 복지 조례#p2#c0")
    assert "Article:가람시 장애인 복지 조례 제3조" in unit and "Article:가람시 주차장 조례 제7조" in unit
    chart = to_mermaid(picked, kept)
    assert chart.startswith("flowchart LR") and '-->|refers_to|' in chart and chart.count("\n") == len(picked) + len(kept)
    with pytest.raises(NotFound, match="be more precise"):
        seeds_for_entity(nodes, "제")
    with pytest.raises(NotFound):
        seeds_for_unit(nodes, edges, "nowhere#p1#c0")


def test_the_three_commands_run(statute_project):
    run = module(statute_project, "graph_build")
    assert run.returncode == 0 and "nodes by class" in run.stdout and "undefined 1" in run.stdout, run.stderr
    run = module(statute_project, "graph_validate", "--json")
    assert run.returncode == 0 and json.loads(run.stdout)["warnings"]["undefined"] == ["Ordinance:장애인복지법"]
    run = module(statute_project, "graph_inspect", "--entity", "주차장조례", "--mermaid")
    assert run.returncode == 1 and "no node matches" in run.stderr  # a short name is resolved, not a node
    run = module(statute_project, "graph_inspect", "--entity", "Term:정기권")
    assert run.returncode == 0 and "defines" in run.stdout and "uses_term" in run.stdout
