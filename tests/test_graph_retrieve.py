"""Graph and neighbor expansion (graphrag_ko.graph_retrieve, systems `graph` and `hybrid-neighbors`) and the graph
measures (graphrag_ko.measures), on the statute project; then the three systems through labkit, retrieval only."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cards import write_card
from labkit.config import load_config
from labkit.contract import check_result, plain
from graphrag_ko import graph_build, index, measures
from graphrag_ko.graph_retrieve import expansion_settings
from graphrag_ko.system import GraphSystem, HybridSystem, NeighborSystem
import statutes

SRC = Path(__file__).resolve().parents[1] / "src"
LABKIT = Path(sys.executable).with_name("labkit.exe" if sys.platform == "win32" else "labkit")
GRAPH = "graph:\n  ontology: ontology/v1.yaml\n  builder: rules\n"
M01 = next(g for g in statutes.GOLDEN if g["qid"] == "M01")


@pytest.fixture
def graph_cfg(statute_project):
    cfg = load_config(statute_project / "configs" / "graph.yaml")
    cfg = {**copy.deepcopy(cfg), "system": "graph", "expansion": {"max_units": 3}}
    graph_build.build(cfg)
    return cfg


def test_expansion_settings_are_checked():
    base = {"retrieval": {"k": 3}}
    assert expansion_settings({**base, "expansion": {"max_units": 2}}, "graph")["seed_units"] == 3
    for section, method, message in (({}, "graph", "max_units is required"),
                                     ({"max_units": 2, "window": 1}, "graph", "unknown keys"),
                                     ({"max_units": 2, "hops": 1}, "neighbors", "unknown keys"),
                                     ({"max_units": 2, "direction": "in"}, "graph", "direction"),
                                     ({"max_units": -1}, "graph", "max_units"),
                                     ({"max_units": 2, "relations": "refers_to"}, "graph", "list of names")):
        with pytest.raises(ValueError, match=message):
            expansion_settings({**base, "expansion": section}, method)
    with pytest.raises(ValueError, match="expansion"):
        expansion_settings(base, "graph")


def test_graph_context_is_the_hybrid_context_plus_bounded_expansion(graph_cfg):
    hybrid = HybridSystem(graph_cfg).retrieve(M01["question"], "default")
    system = GraphSystem(graph_cfg)
    assert system.ready() == (True, "")
    steps = {"calls": []}
    context = system.retrieve(M01["question"], "default", steps)
    assert context[: len(hybrid)] == hybrid and 0 < len(context) - len(hybrid) <= 3
    trace = steps["expansion"]
    assert trace["method"] == "graph" and trace["fallback"] is None
    assert trace["limits"]["exclude_classes"] == ["Ordinance"] and "contains" not in trace["limits"]["relations"]
    assert trace["seeds"] and all(not s["node"].startswith("Ordinance:") for s in trace["seeds"])
    assert [a["chunk_id"] for a in trace["added"]] == [u["chunk_id"] for u in context[len(hybrid):]]
    assert all(u["via"] and u["hop"] >= 0 for u in context[len(hybrid):])
    result = plain({"status": "retrieval_only", "context": context, "steps": steps,
                    "searches": [{"query": "q", "chunk_ids": [u["chunk_id"] for u in context]}]})
    assert check_result(result) is None
    row = measures.all_targets(M01, {"context": context}, {})
    assert row["n_targets"] == 3 and row["target_recall"] >= measures.all_targets(M01, {"context": hybrid}, {})["target_recall"]


def test_limits_hold_and_nothing_added_is_a_named_fallback(graph_cfg):
    q = M01["question"]
    none = GraphSystem({**graph_cfg, "expansion": {"max_units": 0}})
    steps = {}
    assert none.retrieve(q, "default", steps) == HybridSystem(graph_cfg).retrieve(q, "default")
    assert steps["expansion"]["fallback"] == "no new unit"
    no_hops = GraphSystem({**graph_cfg, "expansion": {"max_units": 5, "hops": 0}})
    steps = {}
    no_hops.retrieve(q, "default", steps)
    assert not steps["expansion"]["edges"] and all(a["hop"] == 0 for a in steps["expansion"]["added"])
    narrow = GraphSystem({**graph_cfg, "expansion": {"max_units": 5, "fan_out": 1, "hops": 2}})
    steps = {}
    narrow.retrieve(q, "default", steps)
    per_source = {}
    for e in steps["expansion"]["edges"]:
        per_source[(e["source"], e["hop"])] = per_source.get((e["source"], e["hop"]), 0) + 1
    assert max(per_source.values()) == 1 and len(steps["expansion"]["added"]) <= 5


def test_direction_both_reaches_articles_that_refer_back(graph_cfg):
    q = "장애인복지법에 따라 등록한 사람으로서 가람시에 주소를 둔 사람"  # 복지 조례 제2조, which 주차장 조례 제5조 cites
    one = {"max_units": 10, "relations": ["refers_to"], "seed_units": 1}
    out_steps, both_steps = {}, {}
    GraphSystem({**graph_cfg, "expansion": one}).retrieve(q, "default", out_steps)
    GraphSystem({**graph_cfg, "expansion": {**one, "direction": "both"}}).retrieve(q, "default", both_steps)
    assert out_steps["expansion"]["seeds"][0]["from_unit"] == f"{statutes.WELFARE}#p1#c0"
    assert all(e["direction"] == "out" for e in out_steps["expansion"]["edges"])
    assert {(e["source"], e["direction"]) for e in both_steps["expansion"]["edges"]} >= {
        (f"Article:{statutes.PARKING} 제5조", "in")}
    with pytest.raises(ValueError, match="not relations"):
        GraphSystem({**graph_cfg, "expansion": {"max_units": 1, "relations": ["amends"]}}).ready()


def test_graph_system_is_not_ready_without_a_current_graph(statute_project, graph_cfg):
    path = statute_project / "ontology" / "v1.yaml"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    ok, why = GraphSystem(graph_cfg).ready()
    assert not ok and "frozen" in why
    other = {**graph_cfg, "graph": {**graph_cfg["graph"], "build_id": 9}}
    ok, why = GraphSystem(other).ready()
    assert not ok and "graph_build" in why


def test_neighbors_add_adjacent_chunks_of_the_same_file(statute_project):
    base = load_config(statute_project / "configs" / "baseline.yaml")
    cfg = {**base, "system": "hybrid-neighbors", "retrieval": {**base["retrieval"], "k": 1},
           "expansion": {"max_units": 2, "seed_units": 1}}
    index.build(cfg)
    steps = {}
    context = NeighborSystem(cfg).retrieve(M01["question"], "default", steps)
    seed, added = context[0], context[cfg["retrieval"]["k"]:]
    chunks = index.load(index.index_folder(cfg))[0]
    position = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    assert 0 < len(added) <= 2 and all(u["source"] == seed["source"] for u in added)
    assert all(abs(position[u["chunk_id"]] - position[seed["chunk_id"]]) == 1 for u in added)
    assert steps["expansion"]["method"] == "neighbors" and steps["expansion"]["edges"] == []


def test_the_measures_count_targets_and_what_expansion_added():
    unit = lambda f, p, cid: {"chunk_id": cid, "source": f, "page": p, "content": "x" * 10}  # noqa: E731
    p2, p3, w1, w3 = (unit(statutes.PARKING, 2, "a"), unit(statutes.PARKING, 3, "b"), unit(statutes.WELFARE, 1, "c"),
                      unit(statutes.WELFARE, 3, "d"))
    run = {"context": [p2, p3, w1, w3], "steps": {"expansion": {"added": [{"chunk_id": "c"}, {"chunk_id": "d"}]}}}
    assert measures.all_targets(M01, run, {}) == {"target_recall": 1.0, "all_targets_hit": 1, "n_targets": 3}
    assert measures.all_targets(M01, {"context": [p2]}, {})["all_targets_hit"] == 0
    assert measures.expansion(M01, run, {}) == {"expansion_units": 2, "expansion_chars": 20, "expansion_fallback": 0,
                                                "targets_via_expansion": 1, "expansion_noise": 0.5}
    assert measures.expansion(M01, {"context": [p2], "steps": {}}, {}) == {}
    unanswerable = next(g for g in statutes.GOLDEN if not g["targets"])
    assert measures.all_targets(unanswerable, run, {}) == {}
    assert "expansion_noise" not in measures.expansion(unanswerable, run, {})


def labkit(project, *args):
    return subprocess.run([str(LABKIT), *args], cwd=project, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})


def test_three_systems_compared_through_labkit_retrieval_only(statute_project):
    graph = write_card(statute_project, "001", "graph-rules", "graph expansion over the rule-based graph",
                       "system: graph\n" + GRAPH + "expansion: {max_units: 3}\n")
    neighbors = write_card(statute_project, "002", "neighbors", "adjacent chunks, the non-graph control",
                           "system: hybrid-neighbors\nexpansion: {max_units: 3}\n")
    index.build(load_config(statute_project / "configs" / "baseline.yaml"))
    graph_build.build(load_config(statute_project / graph))
    summaries = {}
    for config, name in (("configs/baseline.yaml", "dev_000_baseline_retrieval"),
                         (graph, "dev_001_graph_rules_retrieval"), (neighbors, "dev_002_neighbors_retrieval")):
        for args in (("run", "--config", config, "--split", "dev", "--retrieval-only"), ("evaluate", "--experiment", name)):
            done = labkit(statute_project, *args)
            assert done.returncode == 0, f"{args}: {done.stdout}{done.stderr}"
        summaries[name] = json.loads((statute_project / "results" / name / "summary.json").read_text(encoding="utf-8"))
    multi = {n: s["by_set"]["multi"]["metrics"] for n, s in summaries.items()}
    base = multi["dev_000_baseline_retrieval"]
    assert base["target_recall"] < 1 and "expansion_units" not in base
    for name in ("dev_001_graph_rules_retrieval", "dev_002_neighbors_retrieval"):
        assert multi[name]["target_recall"] >= base["target_recall"]
        assert 0 < multi[name]["expansion_units"] <= 3 and multi[name]["units"] <= base["units"] + 3
