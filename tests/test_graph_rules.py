"""The rule-based graph of the statute corpus (graphrag_ko.graph_rules with tests/data/ontology_statutes.yaml): what
it finds, where each node and edge comes from, and that the chunk size changes provenance, not the graph."""

import pytest
import yaml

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


ITEM = r"제\d+조(?:의\d+)?(?:제\d+항)?"
LIST = rf"{ITEM}(?:\s*(?:,|및|부터|까지|내지)*\s*{ITEM})*"


def list_ontology(tmp_path, article: dict | None = None, applies: dict | None = None, aliases=()):
    """Two laws whose articles cite lists and ranges of articles."""
    raw = {"version": "list-1", "description": "lists", "out_of_scope": ["none"], "document_class": "Law", "classes": [
        {"name": "Law", "description": "a law", "patterns": ["「(?P<name>[^」]+)」"]},
        {"name": "Article", "description": "an article", "key": "{doc} 제{num}", "sections": [r"^제(?P<num>\d+조(?:의\d+)?)\("],
         "patterns": [rf"(?:「(?P<doc__1>[^」]+)」|(?<![가-힣])(?P<doc__2>{{{{alias:Law}}}}))\s*제(?P<num__1>\d+조(?:의\d+)?)(?:제\d+항)?(?:\s*(?:,|및|부터|까지|내지)*\s*{ITEM})*",
                      r"(?<!법 )제(?P<num__2>\d+조(?:의\d+)?)"], **(article or {})}],
        "relations": [{"name": "applies", "domain": "Article", "range": "Article", "description": "준용",
                       "patterns": [rf"(?P<target>(?:「[^」]+」\s*)?{LIST})(?:까지)?[을를]\s*준용"], **(applies or {})},
                      {"name": "refers_to", "domain": "Article", "range": "Article", "description": "cites"}],
        "aliases": list(aliases)}
    path = tmp_path / "list.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return load(path)


FULL = {"more": r"제(?P<num>\d+조(?:의\d+)?)", "through": r"(?:제\d+항)?\s*(?:부터|내지)\s*"}


def list_links(ontology) -> set[tuple[str, str, str]]:
    ps = [{"file": "갑법", "page": i, "text": t} for i, t in enumerate([
        "제1조(목적) 이 법은 목적을 정한다.", "제2조(정의) 정의를 둔다.", "제2조의2(특칙) 특칙을 둔다.", "제3조(신고) 신고한다.",
        "제4조(준용) 제1조 내지 제3조를 준용한다.", "제5조(벌칙) 제3조, 제4조에 따른 처분."], 1)]
    ps += [{"file": "을법", "page": i, "text": t} for i, t in enumerate([
        "제1조(준용) 「갑법」 제1조, 제3조제2항 및 제5조를 준용한다. 제2조는 따로 정한다.",
        "제2조(범위) 「갑법」 제2조제1항부터 제4조까지에 따른다.", "제3조(약칭) 법 제5조에 따른다."], 1)]
    edges = build(ontology, ps, chunk_pages(ps, 200))[1]
    short = lambda i: i.split(":")[1].replace("갑법 제", "갑").replace("을법 제", "을")
    return {(short(e["source"]), e["relation"], short(e["target"])) for e in edges if e["target"].startswith("Article:")}


def test_without_more_and_through_a_list_gives_its_first_item_and_a_range_its_ends(tmp_path):
    t = list_links(list_ontology(tmp_path))
    assert {x for x in t if x[0] == "을1조"} == {("을1조", "refers_to", "을2조"), ("을1조", "applies", "갑1조")}
    assert {x for x in t if x[0] == "을2조"} == {("을2조", "refers_to", "갑2조")}
    assert {x[2] for x in t if x[0] == "갑4조"} == {"갑1조", "갑3조"}


def test_more_links_every_item_of_a_list_to_the_law_the_first_one_names(tmp_path):
    t = list_links(list_ontology(tmp_path, {"more": FULL["more"]}, {"targets": "all"}))
    assert {x for x in t if x[0] == "을1조"} == {("을1조", "applies", "갑1조"), ("을1조", "applies", "갑3조"),
                                               ("을1조", "applies", "갑5조"), ("을1조", "refers_to", "을2조")}
    assert {x[2] for x in t if x[0] == "을2조"} == {"갑2조", "갑4조"}
    longest = list_links(list_ontology(tmp_path, {"more": FULL["more"]}))
    assert sum(x[:2] == ("을1조", "applies") for x in longest) == 1  # the default keeps one target per match


def test_through_adds_the_articles_inside_a_range_in_this_law_and_in_another(tmp_path):
    t = list_links(list_ontology(tmp_path, FULL, {"targets": "all"}))
    assert {x for x in t if x[0] == "갑4조"} == {("갑4조", "applies", f"갑{n}") for n in ("1조", "2조", "2조의2", "3조")}
    assert {x[2] for x in t if x[0] == "을2조"} == {"갑2조", "갑2조의2", "갑3조", "갑4조"}
    assert {x[2] for x in t if x[0] == "갑5조"} == {"갑3조", "갑4조"}  # a list, not a range


def test_a_fixed_short_name_serves_its_document_only(tmp_path):
    fixed = {"class": "Law", "document": "을법", "short": "법", "full": "갑법"}
    assert ("을3조", "refers_to", "갑5조") not in list_links(list_ontology(tmp_path, FULL))
    assert ("을3조", "refers_to", "갑5조") in list_links(list_ontology(tmp_path, FULL, aliases=[fixed]))
    with pytest.raises(ValueError, match="병법"):
        list_links(list_ontology(tmp_path, FULL, aliases=[{**fixed, "document": "병법"}]))
