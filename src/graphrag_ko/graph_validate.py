"""Check a built graph against its ontology and its index (docs/ONTOLOGY.md section 5, index measures). No model.

    python -m graphrag_ko.graph_validate --config configs/<graph config>.yaml [--json]

Errors (exit code 1; graphrag_ko.graph_build refuses to write a graph that has any):
- `unknown_class`, `unknown_relation`: a node class or an edge relation the ontology does not have;
- `domain_range`: an edge whose source is not of the relation's domain or whose target is not of its range;
- `no_provenance`: a node or edge without source units; `unknown_units`: a provenance chunk the index does not hold;
- `dangling`: an edge whose source or target node does not exist; `duplicate_ids`: two nodes with one id.

`similar_to` (graphrag_ko.resolve) is a built-in relation, valid between two nodes of one class. With `open=True`
(extraction without a schema, `graph.extract.schema: open`) node classes and relations are not checked against the
ontology: there is none to check them against.

Warnings (reported, not refused):
- `undefined`: nodes of a span class or the document class that were mentioned but never found as a span (a law
  outside the corpus, a reference the patterns misread);
- `duplicate_candidates`: nodes of one class whose names are equal once spaces, punctuation and case are dropped
  (`장애인복지법` / `장애인 복지법`): input for entity resolution (graphrag_ko.resolve, M3);
- `orphans`: nodes with no edge; `cardinality`: a source with more targets on a relation than its `max_targets`.

Measures: counts by class and relation, `schema_conformance` (share of edges with no schema error) and
`provenance_coverage` (share of nodes and edges with provenance; must be 1.0). Each list in the report keeps its
first EXAMPLES entries and its full count.

The graph is checked against the config only after graphrag_ko.graph_store.verify passes, so a stale graph is
named as stale, not as a list of errors.
"""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict

from .ontology import Ontology

EXAMPLES = 20
ERRORS = ("unknown_class", "unknown_relation", "domain_range", "no_provenance", "unknown_units", "dangling",
          "duplicate_ids")
WARNINGS = ("undefined", "duplicate_candidates", "orphans", "cardinality")
_NOT_WORD = re.compile(r"[\W_]+")
SIMILAR = "similar_to"


def normalized(name: str) -> str:
    return _NOT_WORD.sub("", unicodedata.normalize("NFC", name)).lower()


def validate(ontology: Ontology, nodes: list[dict], edges: list[dict], chunk_ids: set[str], open: bool = False) -> dict:
    found = defaultdict(list)
    ids = Counter(n["id"] for n in nodes)
    found["duplicate_ids"] = sorted(i for i, k in ids.items() if k > 1)
    by_id = {n["id"]: n for n in nodes}
    relations = {r.name: r for r in ontology.relations}
    span_classes = {c for c, oc in ontology.classes.items() if oc.is_span} | {ontology.document_class}
    for n in nodes:
        if n["class"] not in ontology.classes and not open:
            found["unknown_class"].append(n["id"])
        if not n.get("provenance"):
            found["no_provenance"].append(n["id"])
        found["unknown_units"] += [f"{n['id']} <- {u['chunk_id']}" for u in n.get("provenance", [])
                                   if u.get("chunk_id") not in chunk_ids]
        if n["class"] in span_classes and n.get("defined") is False:
            found["undefined"].append(n["id"])
    bad_edges = set()
    targets = defaultdict(set)
    linked = set()
    for i, e in enumerate(edges):
        label = f"{e['source']} -{e['relation']}-> {e['target']}"
        missing = [end for end in ("source", "target") if e[end] not in by_id]
        if missing:
            found["dangling"].append(label)
            bad_edges.add(i)
        r = relations.get(e["relation"])
        if e["relation"] == SIMILAR:
            if not missing and by_id[e["source"]]["class"] != by_id[e["target"]]["class"]:
                found["domain_range"].append(f"{label} (similar_to joins two nodes of one class)")
                bad_edges.add(i)
        elif open:
            pass
        elif r is None:
            found["unknown_relation"].append(label)
            bad_edges.add(i)
        elif not missing and (by_id[e["source"]]["class"] != r.domain or by_id[e["target"]]["class"] != r.range):
            found["domain_range"].append(f"{label} (expects {r.domain} -> {r.range})")
            bad_edges.add(i)
        if not e.get("provenance"):
            found["no_provenance"].append(label)
        found["unknown_units"] += [f"{label} <- {u['chunk_id']}" for u in e.get("provenance", [])
                                   if u.get("chunk_id") not in chunk_ids]
        targets[(e["source"], e["relation"])].add(e["target"])
        linked.update((e["source"], e["target"]))
    for (source, relation), ts in sorted(targets.items()):
        r = relations.get(relation)
        if r and r.max_targets and len(ts) > r.max_targets:
            found["cardinality"].append(f"{source} -{relation}-> {len(ts)} targets (max {r.max_targets})")
    groups = defaultdict(list)
    for n in nodes:
        groups[(n["class"], normalized(n["name"]))].append(n["id"])
    found["duplicate_candidates"] = [" | ".join(sorted(v)) for k, v in sorted(groups.items()) if len(v) > 1]
    found["orphans"] = sorted(n["id"] for n in nodes if n["id"] not in linked)
    with_provenance = sum(1 for x in [*nodes, *edges] if x.get("provenance"))
    report = {
        "ok": not any(found[k] for k in ERRORS),
        "nodes": len(nodes), "edges": len(edges),
        "nodes_by_class": dict(sorted(Counter(n["class"] for n in nodes).items())),
        "edges_by_relation": dict(sorted(Counter(e["relation"] for e in edges).items())),
        "schema_conformance": round(1 - len(bad_edges) / len(edges), 6) if edges else None,
        "average_degree": round(2 * len(edges) / len(nodes), 4) if nodes else None,
        "provenance_coverage": round(with_provenance / (len(nodes) + len(edges)), 6) if nodes or edges else None,
        "counts": {k: len(found[k]) for k in ERRORS + WARNINGS},
        "errors": {k: found[k][:EXAMPLES] for k in ERRORS if found[k]},
        "warnings": {k: found[k][:EXAMPLES] for k in WARNINGS if found[k]},
    }
    return report


def summary(report: dict) -> dict:
    """What build.json keeps of a report: no example lists."""
    return {k: report[k] for k in ("ok", "schema_conformance", "provenance_coverage", "counts")}


def format_report(report: dict) -> str:
    lines = [f"{'OK' if report['ok'] else 'ERRORS'}: {report['nodes']} nodes, {report['edges']} edges; schema "
             f"conformance {report['schema_conformance']}, provenance coverage {report['provenance_coverage']}",
             "nodes by class: " + ", ".join(f"{k} {v}" for k, v in report["nodes_by_class"].items()),
             "edges by relation: " + ", ".join(f"{k} {v}" for k, v in report["edges_by_relation"].items())]
    for title, part in (("error", "errors"), ("warning", "warnings")):
        for kind, examples in report[part].items():
            n = report["counts"][kind]
            lines.append(f"{title} {kind} ({n}{', first ' + str(len(examples)) if n > len(examples) else ''}):")
            lines += [f"  {x}" for x in examples]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    from labkit.config import load_config
    from labkit.env import setup
    from labkit.paths import project_root

    from . import graph_store, index
    from .ontology import load

    setup()
    parser = argparse.ArgumentParser(prog="python -m graphrag_ko.graph_validate")
    parser.add_argument("--config", required=True)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    folder = index.index_folder(cfg)
    problems = graph_store.verify(folder, cfg)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    nodes, edges, _ = graph_store.load(folder)
    chunks = index.read_pages(folder / "chunks.jsonl")
    report = validate(load(graph_store.graph_settings(cfg)["ontology"], project_root()), nodes, edges,
                      {c["chunk_id"] for c in chunks})
    print(json.dumps(report, ensure_ascii=False, indent=1) if args.json else format_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
