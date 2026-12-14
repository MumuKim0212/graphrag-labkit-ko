"""The rule-based graph of the statute corpus (graphrag_ko.graph_rules with tests/data/ontology_statutes.yaml): what
it finds, where each node and edge comes from, and that the chunk size changes provenance, not the graph."""

import pytest

import statutes
from conftest import DATA
from graphrag_ko.chunking import chunk_pages
from graphrag_ko.graph_rules import ChunkMap, build, document_key
from graphrag_ko.ontology import load

ONTOLOGY = load(DATA / "ontology_statutes.yaml")
P, W, F = statutes.PARKING, statutes.WELFARE, statutes.FEES


def pages() -> list[dict]:
    return [{"file": f, "page": i, "text": t} for f, ps in statutes.PAGES.items() for i, t in enumerate(ps, 1)]


def graph(max_chars: int = 200):
    ps = pages()
    return build(ONTOLOGY, ps, chunk_pages(ps, max_chars))


def triples(edges) -> set[tuple[str, str, str]]:
    return {(e["source"], e["relation"], e["target"]) for e in edges}


def art(doc: str, num: str) -> str:
    return f"Article:{doc} 제{num}"


@pytest.fixture(scope="module")
def built():
    return graph()


def test_every_article_is_a_node_and_its_ordinance_contains_it(built):
    nodes, edges, _, _ = built
    articles = {n["id"] for n in nodes if n["class"] == "Article"}
    expected = {art(P, n) for n in ("1조", "2조", "3조", "4조", "5조", "5조의2", "6조", "7조")} \
        | {art(W, f"{n}조") for n in range(1, 5)} | {art(F, f"{n}조") for n in range(1, 4)}
    assert articles == expected
    contains = {(s, t) for s, r, t in triples(edges) if r == "contains"}
    assert contains == {(f"Ordinance:{a.split(':')[1].rsplit(' 제', 1)[0]}", a) for a in expected}


def test_references_inside_and_across_ordinances_and_through_a_short_name(built):
    t = triples(built[1])
    assert (art(P, "3조"), "refers_to", art(P, "5조")) in t                 # 제5조에 따른
    assert (art(P, "4조"), "refers_to", art(P, "3조")) in t                 # 제3조제2항
    assert (art(P, "5조"), "refers_to", art(W, "2조")) in t                 # 「…」 제2조
    assert (art(P, "5조의2"), "refers_to", art(F, "3조")) in t
    assert (art(P, "7조"), "refers_to", art(P, "3조")) in t                 # 제7조 runs onto p.4
    assert (art(W, "3조"), "refers_to", art(P, "5조")) in t                 # 「…」(이하 …) 제5조
    assert (art(W, "3조"), "overrides", art(P, "7조")) in t                 # 주차장조례 제7조에도 불구하고
    assert (art(W, "3조"), "refers_to", art(P, "7조")) not in t             # a pattern relation is not also a mention
    assert (art(W, "3조"), "cites", f"Ordinance:{P}") in t
    assert not any(s == art(W, "4조") and r in ("refers_to", "cites") for s, r, _ in t)


def test_defined_terms_are_defined_once_and_used_elsewhere(built):
    t = triples(built[1])
    assert {(s, o) for s, r, o in t if r == "defines"} == {(art(P, "2조"), "Term:공영주차장"),
                                                         (art(P, "2조"), "Term:정기권"), (art(W, "2조"), "Term:장애인")}
    assert (art(P, "1조"), "uses_term", "Term:공영주차장") in t
    assert (art(W, "4조"), "uses_term", "Term:장애인") in t
    assert (art(W, "2조"), "uses_term", "Term:장애인") not in t            # the definition is not also a use
    # 장애인 inside 「가람시 장애인 복지 조례」 is part of a name, not a use of the term
    assert all(e["evidence"] == ["장애인"] for e in built[1] if e["target"] == "Term:장애인" and e["relation"] == "uses_term")


def test_the_alias_is_logged_with_where_it_was_defined(built):
    (alias,) = built[2]
    assert (alias["class"], alias["short"], alias["full"], alias["source"]) == ("Ordinance", "주차장조례", P, W)
    assert alias["provenance"] == [{"chunk_id": f"{W}#p2#c0", "source": W, "page": 2}]


def test_provenance_of_spans_mentions_and_edges(built):
    nodes = {n["id"]: n for n in built[0]}
    assert [u["page"] for u in nodes[art(P, "7조")]["provenance"]] == [3, 4]       # an article over two pages
    assert nodes[art(P, "6조")]["defined"] is True                                 # 제6조 삭제 is still an article
    assert sorted({u["page"] for u in nodes[f"Ordinance:{P}"]["provenance"]}) == [1, 2, 3, 4]
    assert nodes["Term:장애인"]["provenance"] == [{"chunk_id": f"{W}#p1#c0", "source": W, "page": 1}]
    assert nodes["Ordinance:장애인복지법"]["defined"] is False                        # outside the corpus
    assert "defined" not in nodes["Term:장애인"]
    for item in [*built[0], *built[1]]:
        assert item["provenance"] and all(set(u) == {"chunk_id", "source", "page"} for u in item["provenance"])
    edge = next(e for e in built[1] if (e["source"], e["relation"]) == (art(W, "3조"), "overrides"))
    assert edge["provenance"][0]["page"] == 2 and "에도 불구하고" in edge["evidence"][0]


def test_a_smaller_chunk_size_changes_provenance_not_the_graph(built):
    small = graph(max_chars=40)
    assert triples(small[1]) == triples(built[1])
    assert {n["id"] for n in small[0]} == {n["id"] for n in built[0]}
    assert len({u["chunk_id"] for n in small[0] for u in n["provenance"]}) > \
        len({u["chunk_id"] for n in built[0] for u in n["provenance"]})


def test_two_builds_write_the_same_graph(built):
    assert graph() == built


def test_a_chunker_that_drops_characters_is_refused():
    ps = pages()
    chunks = chunk_pages(ps, 200)
    chunks[0] = {**chunks[0], "content": chunks[0]["content"][:-3]}
    with pytest.raises(ValueError, match="changes whitespace only"):
        ChunkMap(ps, chunks)


def test_document_keys_drop_an_extension_only():
    assert document_key("가람시 주차장 조례") == "가람시 주차장 조례"
    assert document_key("raw/주차장법.pdf") == "주차장법"
    assert document_key("시행규칙 2026.1.1") == "시행규칙 2026.1.1"
