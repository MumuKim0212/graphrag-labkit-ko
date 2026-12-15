"""The graph audit set (graphrag_ko.graph_audit): drawing a seeded sample of a built graph and scoring hand labels."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from labkit.config import load_config
from graphrag_ko import graph_audit, graph_build

SRC = Path(__file__).resolve().parents[1] / "src"
ALIASES = """version: aliases-test
same:
  - {class: Ordinance, names: [가람시 주차장 조례, 가람시 수수료 조례]}
"""


@pytest.fixture
def cfg(statute_project):
    (statute_project / "ontology" / "aliases_v1.yaml").write_text(ALIASES, encoding="utf-8")
    cfg = copy.deepcopy(load_config(statute_project / "configs" / "graph.yaml"))
    cfg["graph"]["resolve"] = {"aliases": "ontology/aliases_v1.yaml", "similar_threshold": 0.01}
    graph_build.build(cfg)
    return cfg


def test_draw_is_seeded_and_lists_each_units_triples(cfg, statute_project):
    rows = graph_audit.draw(cfg, units=4, pairs=2, seed=7)
    assert rows == graph_audit.draw(cfg, units=4, pairs=2, seed=7)
    assert rows != graph_audit.draw(cfg, units=4, pairs=2, seed=8)
    head, units = rows[0], [r for r in rows if r["kind"] == "unit"]
    assert head["kind"] == "audit" and head["seed"] == 7 and head["graph"]["ontology"] == "ontology/v1.yaml"
    assert len(units) == 4 and any(r["triples"] for r in units)
    for r in units:
        assert r["missed"] == [] and all(t["correct"] is None and t["relation"] != "similar_to" for t in r["triples"])
    merges = [r for r in rows if r["kind"] == "merge"]
    similar = [r for r in rows if r["kind"] == "similar"]
    assert len(merges) == 1 and merges[0]["rule"] == "alias_file" and merges[0]["same"] is None
    assert len(similar) == 2 and all(r["same"] is None and r["a_name"] for r in similar)
    with pytest.raises(ValueError, match="more than"):
        graph_audit.draw(cfg, units=10_000, pairs=0, seed=0)


def test_a_stale_graph_is_refused(cfg):
    stale = copy.deepcopy(cfg)
    stale["graph"]["resolve"]["similar_threshold"] = 0.9
    with pytest.raises(ValueError, match="not current"):
        graph_audit.draw(stale, units=1, pairs=0, seed=0)


def test_score_counts_labels_and_never_reads_null_as_false():
    rows = [{"kind": "audit", "graph": {"ontology": "o"}, "seed": 1},
            {"kind": "unit", "chunk_id": "a", "missed": [{"source": "x", "relation": "r", "target": "y"}],
             "triples": [{"relation": "refers_to", "correct": True}, {"relation": "refers_to", "correct": False},
                         {"relation": "contains", "correct": True}]},
            {"kind": "unit", "chunk_id": "b", "missed": ["one more"],
             "triples": [{"relation": "contains", "correct": None}]},
            {"kind": "merge", "same": True}, {"kind": "merge", "same": False}, {"kind": "merge", "same": None},
            {"kind": "similar", "same": None}]
    s = graph_audit.score(rows)
    assert s["triple_precision"] == pytest.approx(2 / 3) and s["triples_unlabeled"] == 1
    assert s["units_complete"] == 1 and s["triple_recall"] == pytest.approx(2 / 3) and s["missed"] == 1
    assert s["by_relation"]["refers_to"]["precision"] == 0.5 and s["by_relation"]["contains"]["unlabeled"] == 1
    assert s["merge_accuracy"] == 0.5 and s["merges_unlabeled"] == 1 and s["similar_precision"] is None
    assert "unlabeled" in graph_audit.format_score(s)
    for bad, message in (([rows[1]], "header"), ([rows[0], {"kind": "merge", "same": "yes"}], "true, false or null"),
                         ([rows[0], {"kind": "edge"}], "unknown kind")):
        with pytest.raises(ValueError, match=message):
            graph_audit.score(bad)


def run(project, *args):
    return subprocess.run([sys.executable, "-m", "graphrag_ko.graph_audit", *args], cwd=project, capture_output=True,
                          text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})


def test_cli_draws_once_refuses_golden_files_and_scores(statute_project):
    root = statute_project
    graph_build.build(load_config(root / "configs" / "graph.yaml"))
    draw = ("draw", "--config", "configs/graph.yaml", "--units", "3", "--pairs", "2", "--seed", "0")
    done = run(root, *draw, "--out", "golden/graph_audit_v1.jsonl")
    assert done.returncode == 0, done.stderr
    assert "3 units" in done.stdout
    again = run(root, *draw, "--out", "golden/graph_audit_v1.jsonl")
    assert again.returncode == 2 and "frozen" in again.stderr
    golden = run(root, *draw, "--out", "golden/golden.jsonl")
    assert golden.returncode == 2 and "golden.files" in golden.stderr
    path = root / "golden" / "graph_audit_v1.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for r in rows:  # a reviewer accepts every triple
        for t in r.get("triples", []):
            t["correct"] = True
    labeled = root / "golden" / "graph_audit_v1_labeled.jsonl"
    labeled.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    done = run(root, "score", "--audit", str(labeled), "--json")
    assert done.returncode == 0, done.stderr
    s = json.loads(done.stdout)
    assert s["units"] == 3 and s["units_complete"] == 3
    assert s["triple_precision"] in (1.0, None) and s["merges"] == 0 and s["similar"] == 0
