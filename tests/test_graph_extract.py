"""LLM extraction (graphrag_ko.graph_extract) with scripted and fake models on the statute project: what a reply may
add to the graph, each refusal counted by reason, the cache, failed units, and the pilot."""

import json
from dataclasses import replace

import pytest

from conftest import DATA, PROMPTS
from labkit.config import load_config
from graphrag_ko import graph_build, graph_extract, graph_store, index, providers
from graphrag_ko.chunking import chunk_stats
from graphrag_ko.graph_extract import parse, render_ontology
from graphrag_ko.ontology import load
from graphrag_ko.qagen import Reply, UnusableReply
import statutes

ONTOLOGY = load(DATA / "ontology_statutes.yaml")
P, W = statutes.PARKING, statutes.WELFARE
CHUNK = {"chunk_id": f"{P}#p2#c0", "source": P, "page": 2,
         "content": "제3조(주차요금) ② 제5조에 따른 감면 대상자는 주차요금의 100분의 50을 감면한다."}


def reply(entities, relations) -> str:
    return json.dumps({"entities": [{"name": n, "class": c} for n, c in entities],
                       "relations": [{"source": s, "relation": r, "target": t, "evidence": e} for s, r, t, e in relations]},
                      ensure_ascii=False)


def test_the_rendered_ontology_names_classes_relations_and_scope():
    text = render_ontology(ONTOLOGY)
    assert "- Article:" in text and "- refers_to (Article -> Article):" in text and "Out of scope" in text
    assert "contains" not in text  # structure comes from the rules builder, not from a model


def test_a_good_triple_is_kept_with_the_keys_the_rules_builder_gives():
    nodes, edges, refused, proposed = parse(
        reply([("제3조", "Article"), ("제5조", "Article")],
              [("제3조", "refers_to", "제5조", "제5조에 따른 감면 대상자")]), CHUNK, ONTOLOGY, "ontology", {}, {})
    assert {n["id"] for n in nodes} == {f"Article:{P} 제3조", f"Article:{P} 제5조"}
    (edge,) = edges
    assert (edge["source"], edge["relation"], edge["target"]) == (f"Article:{P} 제3조", "refers_to", f"Article:{P} 제5조")
    assert edge["provenance"] == [{"chunk_id": CHUNK["chunk_id"], "source": P, "page": 2}]
    assert not refused and proposed == {"entities": 2, "relations": 1}


def test_a_cross_document_name_and_a_short_name_resolve_in_the_key():
    nodes, *_ = parse(reply([(f"「{W}」 제2조", "Article"), ("주차장조례", "Ordinance")], []),
                      {**CHUNK, "source": W}, ONTOLOGY, "ontology", {"Ordinance": ["주차장조례"]}, {"주차장조례": P})
    assert {n["id"] for n in nodes} == {f"Article:{W} 제2조", f"Ordinance:{P}"}


def with_subparts():
    article = replace(ONTOLOGY.classes["Article"], subparts=[r"제\d+[항호](?:의\d+)?", "단서"])
    return replace(ONTOLOGY, classes={**ONTOLOGY.classes, "Article": article})


@pytest.mark.parametrize("name", ["제5조제2항", f"{P} 제5조 제2항제1호의2", f"「{P}」 제5조제2항 단서", "주차장조례 제5조제1호"])
def test_a_paragraph_named_by_the_model_is_its_article(name):
    entities = [("제3조", "Article"), (name, "Article")]
    relations = [("제3조", "refers_to", name, "제5조에 따른 감면 대상자")]
    shorts, flat = {"Ordinance": ["주차장조례"]}, {"주차장조례": P}
    _, (edge,), refused, _ = parse(reply(entities, relations), CHUNK, with_subparts(), "ontology", shorts, flat)
    assert edge["target"] == f"Article:{P} 제5조" and not refused
    _, (edge,), _, _ = parse(reply(entities, relations), CHUNK, with_subparts(), "open", shorts, flat)
    assert edge["target"] == f"Article:{name}"  # no schema, so no class knows its parts


def test_an_article_citing_its_own_paragraph_is_a_self_loop_and_a_branch_number_is_kept():
    o = with_subparts()
    entities = [("제3조", "Article"), ("제3조제1항", "Article"), ("제3조의2", "Article")]
    _, edges, refused, _ = parse(reply(entities, [("제3조", "refers_to", "제3조제1항", "제5조에 따른"),
                                                  ("제3조", "refers_to", "제3조의2", "제5조에 따른")]), CHUNK, o, "ontology", {}, {})
    assert refused == {"self_loop": 1} and edges[0]["target"] == f"Article:{P} 제3조의2"


@pytest.mark.parametrize("entities,relations,reason", [
    ([("제3조", "Paragraph")], [], "unknown_class"),
    ([("", "Article")], [], "empty_name"),
    ([("제3조", "Article"), ("제3조", "Term")], [], "ambiguous_name"),
    ([("제3조", "Article"), ("제5조", "Article")], [("제3조", "amends", "제5조", "제5조에 따른")], "unknown_relation"),
    ([("제3조", "Article"), ("제5조", "Article")], [("제3조", "contains", "제5조", "제5조에 따른")], "unknown_relation"),
    ([("제3조", "Article")], [("제3조", "refers_to", "제9조", "제5조에 따른")], "unknown_endpoint"),
    ([("제3조", "Article"), ("감면 대상자", "Term")], [("제3조", "refers_to", "감면 대상자", "감면 대상자")], "domain_range"),
    ([("제3조", "Article"), (f"{P} 제3조", "Article")], [("제3조", "refers_to", f"{P} 제3조", "제3조")], "self_loop"),
    ([("제3조", "Article"), ("제5조", "Article")], [("제3조", "refers_to", "제5조", "제5조를 준용한다")], "evidence_not_in_text"),
])
def test_each_refusal_is_counted_by_reason(entities, relations, reason):
    nodes, edges, refused, _ = parse(reply(entities, relations), CHUNK, ONTOLOGY, "ontology", {}, {})
    assert refused == {reason: 1} and not edges


def test_an_unparsable_reply_adds_nothing_and_open_mode_skips_the_schema():
    assert parse("not json", CHUNK, ONTOLOGY, "ontology", {}, {})[2] == {"unparsable": 1}
    nodes, edges, refused, _ = parse(reply([("감면", "Benefit"), ("감면 대상자", "Person")],
                                           [("감면 대상자", "receives", "감면", "감면 대상자는")]),
                                     CHUNK, ONTOLOGY, "open", {}, {})
    assert not refused and {n["class"] for n in nodes} == {"Benefit", "Person"} and edges[0]["relation"] == "receives"


# --- builds on the statute project --------------------------------------------------------------------------------

EXTRACT = """base: baseline.yaml
name: 002_graph_extract
card: null
description: extraction with the test ontology
graph:
  ontology: ontology/v1.yaml
  builder: extract
  extract: {provider: scripted, model: fake-extract, prompt: prompts/extract_v1.md, temperature: 0}
"""


def scripted(state):
    """A model that answers from `state["replies"]` (first key found in the user message), counting its calls."""
    def factory(model):
        def complete(messages, temperature):
            user = messages[-1]["content"]
            state["calls"] += 1
            text = next((r for k, r in state["replies"].items() if k in user), reply([], []))
            out = Reply(text=text, model=model, input_tokens=len(user) // 2, output_tokens=10)
            if state.get("fail") and state["fail"] in user:
                raise UnusableReply("refused for the test", out)
            return out
        return complete
    return factory


@pytest.fixture
def extract_project(statute_project, monkeypatch):
    (statute_project / "prompts" / "extract_v1.md").write_bytes((PROMPTS / "extract_v1.md").read_bytes())
    (statute_project / "configs" / "extract.yaml").write_text(EXTRACT, encoding="utf-8")
    state = {"calls": 0, "replies": {
        "제3조(주차요금)": reply([("제3조", "Article"), ("제5조", "Article"), ("제4조", "Article")],
                              [("제3조", "refers_to", "제5조", "제5조에 따른 감면 대상자"),
                               ("제4조", "refers_to", "제3조", "제3조제2항을 적용하지 아니한다")]),
        "제2조(정의) 이 조례에서 \"장애인\"": reply([("제2조", "Article"), ("장애인", "Term"), ("장애인 복지", "Term")],
                                             [("제2조", "defines", "장애인", "\"장애인\"이란")]),
    }}
    monkeypatch.setitem(providers.PROVIDERS, "scripted", scripted(state))
    return statute_project, state


def cfg(project, text=None):
    if text:
        (project / "configs" / "extract.yaml").write_text(text, encoding="utf-8")
    return load_config(project / "configs" / "extract.yaml")


def test_an_extraction_build_records_its_calls_refusals_and_merges(extract_project):
    project, state = extract_project
    folder = graph_build.build(cfg(project))
    record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    g = record["graph"]
    n_chunks = record["chunks"]
    assert state["calls"] == n_chunks and g["stats"]["live_calls"] == n_chunks and g["stats"]["units"] == n_chunks
    assert [c["node"] for c in record["calls"] if c["kind"] == "llm"] == ["graph.extract"] * n_chunks
    assert g["files"] == {"prompts/extract_v1.md": g["files"]["prompts/extract_v1.md"]} and g["builder"] == "extract"
    nodes, edges, _ = graph_store.load(folder)
    triples = {(e["source"], e["relation"], e["target"]) for e in edges}
    assert (f"Article:{P} 제3조", "refers_to", f"Article:{P} 제5조") in triples
    assert (f"Article:{W} 제2조", "defines", "Term:장애인") in triples
    merges = graph_store.index.read_pages(folder / "graph" / "merges.jsonl")
    assert merges == [] and g["merges"] == 0 and g["validation"]["ok"]


def test_the_cache_serves_a_second_key_and_build_id_forces_new_calls(extract_project):
    project, state = extract_project
    first = graph_build.build(cfg(project))
    paid = state["calls"]
    second = graph_build.build(cfg(project, EXTRACT + "  resolve: {}\n"))  # another key, same requests
    assert second != first and state["calls"] == paid
    record = json.loads((second / "build.json").read_text(encoding="utf-8"))
    assert record["graph"]["stats"]["cached_calls"] == paid and "live_calls" not in record["graph"]["stats"]
    assert len([c for c in record["calls"] if c["kind"] == "llm"]) == paid  # the graph's cost, paid earlier or not
    graph_build.build(cfg(project, EXTRACT + "  build_id: 1\n"))
    assert state["calls"] == 2 * paid
    ledger = (project / graph_extract.CACHE_DIR / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger) == 2 * paid


def test_a_failed_unit_stops_the_build_and_a_rerun_pays_only_for_it(extract_project):
    project, state = extract_project
    state["fail"] = "제4조(복지위원회)"
    with pytest.raises(graph_build.GraphErrors, match="1 units failed"):
        graph_build.build(cfg(project))
    assert not (index.index_folder(cfg(project)) / "build.json").exists()
    paid = state["calls"]
    state["fail"] = None
    graph_build.build(cfg(project))
    assert state["calls"] == paid + 1


def test_the_fake_model_builds_and_its_violations_are_refused(extract_project):
    project, _ = extract_project
    folder = graph_build.build(cfg(project, EXTRACT.replace("provider: scripted", "provider: fake")))
    st = json.loads((folder / "build.json").read_text(encoding="utf-8"))["graph"]["stats"]
    assert st["relations_kept"] == 0 and sum(st["refused"].values()) == st["relations_proposed"] > 0


def test_an_edited_prompt_makes_the_graph_stale(extract_project):
    project, _ = extract_project
    c = cfg(project)
    folder = graph_build.build(c)
    path = project / "prompts" / "extract_v1.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    (problem,) = graph_store.verify(folder, c)
    assert "prompts/extract_v1.md" in problem and "frozen" in problem


def test_a_prompt_with_the_wrong_placeholders_is_refused(extract_project):
    project, _ = extract_project
    (project / "prompts" / "extract_open_v1.md").write_bytes((PROMPTS / "extract_v1.md").read_bytes())
    bad = EXTRACT.replace("prompts/extract_v1.md", "prompts/extract_open_v1.md").replace("temperature: 0}", "temperature: 0, schema: open}")
    with pytest.raises(ValueError, match="placeholders"):
        graph_build.build(cfg(project, bad))


def test_the_model_receives_the_ontology_and_no_unfilled_field(extract_project):
    """The starting prompt holds {ontology} in its system text."""
    project, _ = extract_project
    config = cfg(project)
    x = graph_extract.Extractor(config, ONTOLOGY, graph_store.graph_settings(config), project)
    sent = "\n".join(m["content"] for m in x.messages(CHUNK))
    assert render_ontology(ONTOLOGY) in sent and CHUNK["content"] in sent
    assert "{ontology}" not in sent and "{text}" not in sent
    (project / "prompts" / "extract_v1.md").write_text("{ontology} {text}\n=== USER ===\nGo.", encoding="utf-8")
    with pytest.raises(ValueError, match="user text"):
        graph_extract.Extractor(config, ONTOLOGY, graph_store.graph_settings(config), project)


@pytest.mark.parametrize("schema", ["ontology", "open"])
def test_a_prompt_may_name_the_section_a_chunk_belongs_to(extract_project, schema):
    project, _ = extract_project
    body = ("{ontology}\n" if schema == "ontology" else "") + "Extract.\n=== USER ===\nPart of: {unit}\n{text}"
    (project / "prompts" / "extract_unit.md").write_text("<!-- {unit} in the header is not a field -->\n" + body, encoding="utf-8")
    text = EXTRACT.replace("extract_v1.md", "extract_unit.md").replace("temperature: 0}", f"temperature: 0, schema: {schema}}}")
    pages, _ = index.kept_pages(cfg(project, text), project)
    total = len(chunk_stats(pages, cfg(project)["chunking"]["max_chars"])[0])
    out = graph_extract.pilot(cfg(project, text), n=total, seed=1, name="pilot_unit", root=project)
    units = graph_store.index.read_pages(out / "units.jsonl")
    page4 = [u for u in units if u["source"] == P and u["page"] == 4]  # 제7조 starts on p.3 and runs onto p.4
    assert page4 and all(u["unit"] == f"{P} 제7조" for u in page4)
    assert all(u["unit"].startswith(u["source"]) for u in units)


def test_the_pilot_writes_a_hand_check_sheet_and_is_never_overwritten(extract_project):
    project, state = extract_project
    out = graph_extract.pilot(cfg(project), n=4, seed=1, name="pilot_001", root=project)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["units"] == 4 and summary["live_calls"] == 4 and summary["cost"]["usd"] == 0.0
    units = graph_store.index.read_pages(out / "units.jsonl")
    assert len(units) == 4 and all("content" in u and "relations" in u for u in units)
    with pytest.raises(FileExistsError):
        graph_extract.pilot(cfg(project), n=4, seed=1, name="pilot_001", root=project)
    again = graph_extract.pilot(cfg(project), n=4, seed=1, name="pilot_002", root=project)
    assert json.loads((again / "summary.json").read_text(encoding="utf-8"))["cached_calls"] == 4 and state["calls"] == 4
    with pytest.raises(ValueError, match="no price"):
        graph_extract.pilot(cfg(project, EXTRACT.replace("fake-extract", "unpriced-model")), n=1, seed=1,
                            name="pilot_003", root=project)


def test_a_pilot_is_drawn_for_hand_checking_before_the_full_build(extract_project):
    from graphrag_ko import graph_audit

    project, _ = extract_project
    graph_extract.pilot(cfg(project), n=4, seed=1, name="pilot_001", root=project)
    rows = graph_audit.draw_pilot("pilot_001", None, 0, project)
    head, units = rows[0], rows[1:]
    assert head["pilot"] == "pilot_001" and head["pilot_seed"] == 1 and head["failed_units"] == 0
    assert head["graph"]["model"] == "fake-extract" and len(units) == 4
    assert sum(len(u["triples"]) for u in units) > 0
    assert all(t["correct"] is None and t["source_name"] for u in units for t in u["triples"])
    two = graph_audit.draw_pilot("pilot_001", 2, 0, project)
    assert len(two) == 3 and two == graph_audit.draw_pilot("pilot_001", 2, 0, project)
    for u in units:
        for t in u["triples"]:
            t["correct"] = True
    s = graph_audit.score(rows)
    assert s["pilot"] == "pilot_001" and s["triple_precision"] == 1.0 and "pilot pilot_001" in graph_audit.format_score(s)
    with pytest.raises(ValueError, match="--units"):
        graph_audit.draw_pilot("pilot_001", 9, 0, project)
    with pytest.raises(FileNotFoundError):
        graph_audit.draw_pilot("pilot_009", None, 0, project)
