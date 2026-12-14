"""The graph files in an index folder, and their checks against the config (docs/DESIGN.md section 4).

    <index folder>/graph/nodes.jsonl     {"id", "class", "name", "provenance": [{chunk_id, source, page}], ...}
    <index folder>/graph/edges.jsonl     {"source", "target", "relation", "provenance": [...], "evidence": [str]}
    <index folder>/graph/aliases.jsonl   {"class", "short", "full", "source", "provenance": [...]}  (every alias used)

A node id is `<class>:<key>` (graphrag_ko.ontology). One edge per (source, relation, target): its provenance lists
every unit where it was found, its `evidence` the matched texts (at most MAX_EVIDENCE). Every node and edge has at
least one provenance unit; the builder refuses to write a graph that breaks this (docs/ONTOLOGY.md section 3).

build.json holds the graph's record under `graph` (`expected_record` below): the ontology file and its hash, the
builder and its version. `verify` compares it with the config and the ontology file now, as graphrag_ko.index.verify
does for the chunks, so a graph built from an edited ontology is refused before a run.
"""

import hashlib
import json
from pathlib import Path

import networkx as nx

from labkit.paths import project_root

from . import index

GRAPH_DIR = "graph"
MAX_EVIDENCE = 5
BUILDERS = ("rules",)


def graph_settings(cfg: dict) -> dict:
    graph = cfg.get("graph")
    if not isinstance(graph, dict) or not graph.get("ontology"):
        raise ValueError("the config has no `graph: {ontology: ontology/<version>.yaml, builder: rules}` section")
    builder = graph.get("builder", "rules")
    if builder not in BUILDERS:
        raise ValueError(f"graph.builder must be one of {BUILDERS}, got {builder!r}")
    return {"ontology": graph["ontology"], "builder": builder}


def expected_record(cfg: dict, root: Path | None = None) -> dict:
    """What build.json's `graph` must say for this config and ontology file, now (counts excluded)."""
    from .graph_rules import RULES_VERSION

    root = root or project_root()
    settings = graph_settings(cfg)
    path = root / settings["ontology"]
    if not path.is_file():
        raise ValueError(f"graph.ontology: no file {settings['ontology']}")
    return {"ontology": settings["ontology"], "ontology_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "builder": settings["builder"], "rules_version": RULES_VERSION}


def verify(folder: Path, cfg: dict, root: Path | None = None) -> list[str]:
    """Why the folder's index or graph does not match this config (empty: it matches)."""
    if not (folder / "build.json").exists():
        return [f"no graph index at {folder}: run python -m graphrag_ko.graph_build --config <this config>"]
    problems = index.verify(folder, cfg, root)
    record = json.loads((folder / "build.json").read_text(encoding="utf-8")).get("graph")
    if not isinstance(record, dict):
        return problems + [f"{folder} has no graph record: it was built without one; delete it and run "
                           "python -m graphrag_ko.graph_build"]
    expected = expected_record(cfg, root)
    diffs = [f"{k} was {record.get(k)!r}, now {v!r}" for k, v in expected.items() if record.get(k) != v]
    if diffs:
        problems.append(f"the graph was built differently ({'; '.join(diffs)}): an ontology file a build used is "
                        f"frozen; write a new version and point graph.ontology at it, or delete {folder}")
    for name in ("nodes.jsonl", "edges.jsonl"):
        if not (folder / GRAPH_DIR / name).is_file():
            problems.append(f"{folder / GRAPH_DIR / name} is missing: delete {folder} and build again")
    return problems


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write(folder: Path, nodes: list[dict], edges: list[dict], aliases: list[dict]) -> Path:
    out = folder / GRAPH_DIR
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "nodes.jsonl", nodes)
    _write_jsonl(out / "edges.jsonl", edges)
    _write_jsonl(out / "aliases.jsonl", aliases)
    return out


def load(folder: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """(nodes, edges, aliases) of the graph in an index folder."""
    out = folder / GRAPH_DIR
    return (index.read_pages(out / "nodes.jsonl"), index.read_pages(out / "edges.jsonl"),
            index.read_pages(out / "aliases.jsonl") if (out / "aliases.jsonl").exists() else [])


def to_networkx(nodes: list[dict], edges: list[dict]) -> nx.MultiDiGraph:
    """Node attributes are the node records; edge key = relation, attributes = the edge record."""
    g = nx.MultiDiGraph()
    for n in nodes:
        g.add_node(n["id"], **n)
    for e in edges:
        g.add_edge(e["source"], e["target"], key=e["relation"], **e)
    return g
