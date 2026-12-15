"""Entity resolution (graphrag_ko.resolve) and the graph settings it reads: certain merges only, every merge logged,
similar names linked and never merged."""

import pytest

from conftest import DATA
from graphrag_ko.embeddings import make_fake
from graphrag_ko.graph_store import graph_settings
from graphrag_ko.graph_validate import validate
from graphrag_ko.ontology import load
from graphrag_ko.resolve import load_alias_file, resolve

ONTOLOGY = load(DATA / "ontology_statutes.yaml")


def unit(i):
    return {"chunk_id": f"d#p1#c{i}", "source": "d", "page": 1}


def node(cls, name, *units):
    return {"id": f"{cls}:{name}", "class": cls, "name": name, "provenance": [unit(i) for i in units]}


def edge(s, r, t, i):
    return {"source": s, "relation": r, "target": t, "provenance": [unit(i)], "evidence": [f"e{i}"]}


NODES = [node("Ordinance", "가람시 주차장 조례", 0, 1), node("Ordinance", "주차장조례", 2), node("Term", "장애인", 0),
         node("Term", "장애 인", 1), node("Term", "장애인 복지", 3), node("Article", "제3조", 0)]
EDGES = [edge("Article:제3조", "cites", "Ordinance:주차장조례", 2), edge("Article:제3조", "cites", "Ordinance:가람시 주차장 조례", 1),
         edge("Article:제3조", "uses_term", "Term:장애 인", 1), edge("Term:장애인", "x", "Term:장애 인", 1)]
GROUPS = [{"class": "Ordinance", "names": ["가람시 주차장 조례", "주차장조례"]}]


def test_alias_file_and_normalized_names_merge_and_are_logged():
    nodes, edges, merges, _, stats = resolve(NODES, EDGES, GROUPS)
    ids = {n["id"] for n in nodes}
    assert "Ordinance:주차장조례" not in ids and "Term:장애 인" not in ids and "Term:장애인 복지" in ids
    kept = next(n for n in nodes if n["id"] == "Ordinance:가람시 주차장 조례")
    assert [u["chunk_id"] for u in kept["provenance"]] == ["d#p1#c0", "d#p1#c1", "d#p1#c2"]
    assert [(m["rule"], m["into"], m["merged"]) for m in merges] == [
        ("alias_file", "Ordinance:가람시 주차장 조례", "Ordinance:주차장조례"),
        ("normalized", "Term:장애인", "Term:장애 인")]
    cites = [e for e in edges if e["relation"] == "cites"]
    assert len(cites) == 1 and len(cites[0]["provenance"]) == 2 and sorted(cites[0]["evidence"]) == ["e1", "e2"]
    assert stats == {"self_loops_dropped": 1, "edges_joined": 1, "merges": 2}
    assert ("Article:제3조", "uses_term", "Term:장애인") in {(e["source"], e["relation"], e["target"]) for e in edges}


def test_a_canonical_name_never_found_takes_the_first_present_node():
    nodes, _, merges, _, _ = resolve([node("Ordinance", "주차장조례", 2)], [],
                                     [{"class": "Ordinance", "names": ["가람시 주차장 조례", "주차장조례"]}])
    assert [n["id"] for n in nodes] == ["Ordinance:가람시 주차장 조례"] and merges[0]["rule"] == "alias_file"


def test_similar_names_get_an_edge_not_a_merge_and_the_edge_validates():
    embed = make_fake("fake-embedding", 64)
    nodes, edges, merges, replies, stats = resolve(NODES, [], [], similar_threshold=0.5,
                                                   embed=lambda text: embed(text, "document"))
    similar = [e for e in edges if e["relation"] == "similar_to"]
    assert similar and all(0.5 <= e["score"] <= 1 for e in similar) and stats["similar_edges"] == len(similar)
    assert ("Term:장애인", "Term:장애인 복지") in {(e["source"], e["target"]) for e in similar}
    assert {n["id"] for n in nodes} >= {"Term:장애인", "Term:장애인 복지"}
    assert len(replies) == len(nodes) - 1  # Article has one node: nothing to compare it with
    report = validate(ONTOLOGY, nodes, similar, {u["chunk_id"] for n in nodes for u in n["provenance"]})
    assert report["counts"]["domain_range"] == 0 and report["counts"]["unknown_relation"] == 0


def test_the_alias_file_is_checked(tmp_path):
    path = tmp_path / "aliases.yaml"
    path.write_text("version: a1\nsame:\n  - {class: Ordinance, names: [가람시 주차장 조례, ' 주차장  조례 ']}\n", encoding="utf-8")
    assert load_alias_file(path, set(ONTOLOGY.classes)) == [{"class": "Ordinance", "names": ["가람시 주차장 조례", "주차장 조례"]}]
    for text, message in (("same: []\nextra: 1\n", "needs `version`"),
                          ("version: a\nsame:\n  - {class: Law, names: [a, b]}\n", "not a class"),
                          ("version: a\nsame:\n  - {class: Ordinance, names: [a]}\n", "at least two")):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_alias_file(path, set(ONTOLOGY.classes))


@pytest.mark.parametrize("graph,message", [
    ({"ontology": "o.yaml", "colour": 1}, "unknown keys"),
    ({"ontology": "o.yaml", "builder": "magic"}, "builder"),
    ({"ontology": "o.yaml", "build_id": "1"}, "build_id"),
    ({"ontology": "o.yaml", "builder": "extract", "extract": {"model": "m"}}, "`model` and `prompt`"),
    ({"ontology": "o.yaml", "builder": "extract", "extract": {"model": "m", "prompt": "p", "schema": "loose"}}, "schema"),
    ({"ontology": "o.yaml", "extract": {"model": "m", "prompt": "p"}}, "only read by builder"),
    ({"ontology": "o.yaml", "resolve": {"similar_threshold": 1.5}}, "similar_threshold"),
    ({"ontology": "o.yaml", "resolve": {"similar_threshold": 0.9}}, "embedding"),
    ({"ontology": "o.yaml", "link": {"triples": True}}, "embedding"),
    ({"ontology": "o.yaml", "link": {"triples": "yes"}}, "true or false"),
    ({"ontology": "o.yaml", "link": {"edges": True}}, "unknown keys"),
])
def test_graph_settings_refuse_mistakes(graph, message):
    with pytest.raises(ValueError, match=message):
        graph_settings({"graph": graph})


def test_graph_settings_fill_defaults():
    s = graph_settings({"graph": {"ontology": "o.yaml", "builder": "extract", "extract": {"model": "m", "prompt": "p"}}})
    assert s["build_id"] == 0 and s["extract"] == {"provider": "gemini", "model": "m", "prompt": "p", "temperature": 0.0,
                                                   "schema": "ontology", "max_failed_units": 0}
