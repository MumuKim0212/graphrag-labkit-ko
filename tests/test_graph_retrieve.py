"""Graph and neighbor expansion (graphrag_ko.graph_retrieve, systems `graph` and `hybrid-neighbors`) and the graph
measures (graphrag_ko.measures), on the statute project; then the three systems through labkit, retrieval only."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cards import write_card
from labkit.config import load_config
from labkit.contract import check_result, plain
from graphrag_ko import graph_build, graph_store, index, measures
from graphrag_ko.graph_retrieve import GraphExpander, expansion_settings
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
                                     ({"max_units": 2, "seed_rest": "no"}, "graph", "seed_rest"),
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


def test_nodes_outside_the_corpus_are_neither_seeds_nor_reached(graph_cfg):
    """Two articles that only cite the same article of a law outside the corpus are not joined through it."""
    folder = index.index_folder(graph_cfg)
    chunks = {c["chunk_id"]: c for c in index.read_pages(folder / "chunks.jsonl")}
    nodes, edges, aliases = graph_store.load(folder)
    a, b = (next(c for c in chunks if c.startswith(f"{f}#p1#")) for f in (statutes.PARKING, statutes.FEES))
    unit = lambda c: {"chunk_id": c, "source": chunks[c]["source"], "page": chunks[c]["page"]}
    outside = {"id": "Article:지방자치법 제22조", "class": "Article", "name": "지방자치법 제22조", "defined": False,
               "provenance": [unit(a), unit(b)]}
    citing = [(f"Article:{statutes.PARKING} 제1조", a), (f"Article:{statutes.FEES} 제1조", b)]
    extra = [{"source": s, "target": outside["id"], "relation": "refers_to", "provenance": [unit(c)], "evidence": ["x"]}
             for s, c in citing]
    for defined in (False, True):  # the same node as part of the corpus does join them: the test sees the difference
        graph_store.write(folder, [*nodes, {**outside, "defined": defined}], [*edges, *extra], aliases)
        for rank in ("bfs", "ppr"):
            limits = {"max_units": 50, "rank": rank, "direction": "both", "relations": ["refers_to"]}
            got, trace = GraphExpander({**graph_cfg, "expansion": limits}, folder).expand([chunks[a]], chunks)
            assert any(s["node"] == outside["id"] for s in trace["seeds"]) is defined
            assert (b in {u["chunk_id"] for u in got}) is defined


@pytest.mark.parametrize("rank", ["bfs", "ppr"])
def test_seed_rest_false_leaves_every_slot_to_reached_nodes(graph_cfg, rank):
    chunks = {c["chunk_id"]: c for c in index.read_pages(index.index_folder(graph_cfg) / "chunks.jsonl")}
    nodes, edges, _ = graph_store.load(index.index_folder(graph_cfg))
    units = {n["id"]: {u["chunk_id"] for u in n["provenance"]} for n in nodes}
    # a seed article of several chunks that also cites an article elsewhere
    edge = next(e for e in edges if e["relation"] == "refers_to" and len(units[e["source"]]) > 1
                and units[e["target"]] - units[e["source"]])
    first = [chunks[min(units[edge["source"]])]]
    added = {}
    for rest in (True, False):
        limits = {"max_units": 50, "rank": rank, "seed_rest": rest, "direction": "both", "fan_out": 50}
        got, trace = GraphExpander({**graph_cfg, "expansion": limits}, index.index_folder(graph_cfg)).expand(first, chunks)
        seeds = {s["node"] for s in trace["seeds"]}
        added[rest] = {u["chunk_id"] for u in got}
        own = set().union(*(units[s] for s in seeds)) - {first[0]["chunk_id"]}
        assert own
    assert own <= added[True] and not own & added[False] and added[False]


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


def test_ppr_settings_are_checked():
    base = {"retrieval": {"k": 3}}
    s = expansion_settings({**base, "expansion": {"max_units": 2, "rank": "ppr"}}, "graph")
    assert (s["damping"], s["passage_weight"]) == (0.5, 0.05) and "hops" not in s
    inherited = expansion_settings({**base, "expansion": {"max_units": 2, "rank": "ppr", "hops": 2, "fan_out": 1}},
                                   "graph")
    assert inherited["ignored"] == ["fan_out", "hops"] and "hops" not in inherited
    assert expansion_settings({**base, "expansion": {"max_units": 2, "damping": 0.5, "seed_triples": 3}},
                              "graph")["ignored"] == ["damping", "seed_triples"]
    for section, message in (({"max_units": 2, "rank": "ppr", "damping": 1}, "damping"),
                             ({"max_units": 2, "rank": "ppr", "passage_weight": -0.1}, "passage_weight"),
                             ({"max_units": 2, "rank": "walk"}, "rank")):
        with pytest.raises(ValueError, match=message):
            expansion_settings({**base, "expansion": section}, "graph")


def test_ppr_adds_the_best_scored_chunks_after_the_hybrid_context(graph_cfg):
    q = M01["question"]
    cfg = {**graph_cfg, "expansion": {"max_units": 3, "rank": "ppr"}}
    hybrid = HybridSystem(graph_cfg).retrieve(q, "default")
    system = GraphSystem(cfg)
    assert system.ready() == (True, "")
    steps = {"calls": []}
    context = system.retrieve(q, "default", steps)
    added = context[len(hybrid):]
    assert context[: len(hybrid)] == hybrid and 0 < len(added) <= 3
    assert all(u["via"] == "ppr" and u["ppr"] > 0 for u in added)
    assert [u["ppr"] for u in added] == sorted((u["ppr"] for u in added), reverse=True)
    trace = steps["expansion"]
    assert trace["seeds"] and trace["fallback"] is None and trace["limits"]["rank"] == "ppr"
    again = {"calls": []}
    assert system.retrieve(q, "default", again) == context
    expander = system._expander("default")
    reset = np.zeros(len(expander.ppr_index))
    reset[0] = 1.0
    assert expander._pagerank(reset).sum() == pytest.approx(1.0)
    assert check_result(plain({"status": "retrieval_only", "context": context, "steps": steps,
                               "searches": [{"query": q, "chunk_ids": [u["chunk_id"] for u in context]}]})) is None
    row = measures.all_targets(M01, {"context": context}, {})
    assert row["target_recall"] >= measures.all_targets(M01, {"context": hybrid}, {})["target_recall"]


def test_triple_seeds_link_the_question_to_embedded_triples(statute_project):
    cfg = copy.deepcopy(load_config(statute_project / "configs" / "graph.yaml"))
    cfg["graph"]["link"] = {"triples": True}
    folder = graph_build.build(cfg)
    record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    n_triples = record["graph"]["triples"]
    assert n_triples == sum(1 for line in (folder / "graph" / "triples.jsonl").read_text(encoding="utf-8").splitlines())
    assert sum(c["node"] == "graph.link.embed" for c in record["calls"]) == n_triples > 0
    for rank in ("bfs", "ppr"):
        system = GraphSystem({**cfg, "system": "graph",
                              "expansion": {"max_units": 3, "seed": "triples", "seed_triples": 2, "rank": rank}})
        assert system.ready() == (True, "")
        steps = {"calls": []}
        context = system.retrieve(M01["question"], "default", steps)
        trace = steps["expansion"]
        assert trace["seeds"] and all("from_triple" in s for s in trace["seeds"])
        assert len({s["from_triple"] for s in trace["seeds"]}) <= 2
        assert [c["node"] for c in steps["calls"]] == ["retrieve.embed", "retrieve.link.embed"]
        assert len(context) <= 3 + 3
    unlinked = copy.deepcopy(cfg)
    del unlinked["graph"]["link"]
    assert any("link" in p for p in graph_store.verify(folder, unlinked))  # the folder of the linked config
    plain_cfg = load_config(statute_project / "configs" / "graph.yaml")
    graph_build.build(plain_cfg)
    with pytest.raises(ValueError, match="graph.link"):
        GraphSystem({**plain_cfg, "system": "graph", "expansion": {"max_units": 1, "seed": "triples"}}).ready()
