"""Loading an ontology file (graphrag_ko.ontology): the test ontology loads, and each kind of mistake is refused with
the place named, before any build starts."""

import copy

import pytest
import yaml

from conftest import DATA
from graphrag_ko.ontology import OntologyError, compile_pattern, expand, load

RAW = yaml.safe_load((DATA / "ontology_statutes.yaml").read_text(encoding="utf-8"))


def write(tmp_path, raw) -> str:
    path = tmp_path / "o.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return str(path)


def test_the_test_ontology_loads_with_its_hash_and_parts():
    o = load(DATA / "ontology_statutes.yaml")
    assert o.version == "test-v1" and len(o.sha256) == 64 and o.document_class == "Ordinance"
    assert set(o.classes) == {"Ordinance", "Article", "Term"}
    assert o.classes["Article"].is_span and not o.classes["Term"].is_span and o.classes["Term"].gazetteer
    assert {r.name: r.rule for r in o.relations} == {"contains": "contains", "refers_to": "mention",
                                                     "overrides": "pattern", "cites": "mention",
                                                     "defines": "pattern", "uses_term": "mention"}
    assert [a.cls for a in o.aliases] == ["Ordinance"]


def test_alias_placeholders_expand_longest_first_and_match_nothing_when_none_is_defined():
    assert expand("(?P<x>{{alias:A}})", {"A": ["ab", "abc"]}) == "(?P<x>(?:abc|ab))"
    assert compile_pattern("{{alias:A}}", {}).search("anything") is None


def mutate(path: list, value):
    raw = copy.deepcopy(RAW)
    target = raw
    for step in path[:-1]:
        target = target[step]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return raw


@pytest.mark.parametrize("path,value,message", [
    (["out_of_scope"], KeyError, "out_of_scope"),
    (["document_class"], "Law", "document_class"),
    (["classes", 0, "description"], KeyError, r"classes\[0\].description"),
    (["classes", 1, "name"], "Ordinance", "named twice"),
    (["classes", 1, "name"], "Art icle", "one word"),
    (["classes", 1, "patterns", 2], "제(?P<num__3>\\d+조", "not a regular expression"),
    (["classes", 1, "patterns", 2], "제(?P<n>\\d+)조", "no group for key field"),
    (["classes", 1, "patterns", 1], "(?P<doc__2>{{alias:Law}})\\s*제(?P<num__2>\\d+조)", "names no class"),
    (["classes", 2, "key"], "{doc} {name}", "gazetteer"),
    (["classes", 0, "key"], "{name} 법", "document class"),
    (["classes", 1, "subparts"], ["(?:제\\d+항)?"], "empty text"),
    (["classes", 1, "more"], "제\\d+조", "key field"),
    (["classes", 1, "more"], "「(?P<doc>[^」]+)」 제(?P<num>\\d+조)", "without `doc`"),
    (["classes", 1, "through"], "(?:부터)?", "empty text"),
    (["classes", 2, "through"], "부터", "needs `patterns`"),
    (["relations", 1, "targets"], "all", "only rule `pattern`"),
    (["relations", 2, "targets"], "some", "longest or all"),
    (["aliases", 0], {"class": "Ordinance", "document": "x", "short": "y"}, "`document`, `short` and `full`"),
    (["classes", 0, "sections"], ["^「(?P<name>[^」]+)」"], "takes no `sections`"),
    (["classes", 2, "colour"], "red", "unknown keys"),
    (["relations", 1, "domain"], "Paragraph", "not a class"),
    (["relations", 1, "domain"], "Term", "has no text of its own"),
    (["relations", 1, "rule"], "nearby", "rule must be one of"),
    (["relations", 0, "range"], "Term", "`contains` needs a range with `sections`"),
    (["relations", 2, "patterns"], ["제\\d+조에도 불구하고"], "group named `target`"),
    (["relations", 1, "max_targets"], 0, "max_targets"),
    (["relations", 1, "name"], "cites", "relations named twice"),
    (["aliases", 0, "pattern"], "「(?P<full>[^」]+)」", "groups `full` and `short`"),
])
def test_a_broken_ontology_is_refused_naming_the_place(tmp_path, path, value, message):
    with pytest.raises(OntologyError, match=message):
        load(write(tmp_path, mutate(path, value)))


def test_a_class_nothing_can_find_and_a_missing_file_are_refused(tmp_path):
    with pytest.raises(OntologyError, match="nothing can find it"):
        load(write(tmp_path, mutate(["classes", 2], {"name": "Actor", "description": "someone"})))
    with pytest.raises(OntologyError, match="no ontology file"):
        load(tmp_path / "missing.yaml")
