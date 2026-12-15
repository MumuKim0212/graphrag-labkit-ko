"""The graph files in an index folder, and their checks against the config (docs/DESIGN.md section 4).

    <index folder>/graph/nodes.jsonl     {"id", "class", "name", "provenance": [{chunk_id, source, page}], ...}
    <index folder>/graph/edges.jsonl     {"source", "target", "relation", "provenance": [...], "evidence": [str]}
    <index folder>/graph/aliases.jsonl   {"class", "short", "full", "source", "provenance": [...]}  (every alias used)
    <index folder>/graph/merges.jsonl    {"class", "into", "merged", "rule", "evidence"}  (graphrag_ko.resolve)

A node id is `<class>:<key>` (graphrag_ko.ontology). One edge per (source, relation, target): its provenance lists
every unit where it was found, its `evidence` the matched texts (at most MAX_EVIDENCE). Every node and edge has at
least one provenance unit; the builder refuses to write a graph that breaks this (docs/ONTOLOGY.md section 3).

build.json holds the graph's record under `graph` (`expected_record` below): the ontology file and its hash, the
builder and its version, `build_id`, and every other file the graph settings name (the extraction prompt, the alias
file) with its hash.

Config (`graph_settings` refuses unknown keys and wrong shapes):

    graph:
      ontology: ontology/v1.yaml
      builder: rules | extract
      build_id: 0                    # a rebuild for build noise changes it (docs/ONTOLOGY.md section 9)
      extract: {provider, model, prompt, temperature: 0, schema: ontology | open, max_failed_units: 0}
      resolve: {aliases: ontology/aliases_v1.yaml, similar_threshold: 0.9}   # both optional `verify` compares it with the config and the ontology file now, as graphrag_ko.index.verify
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
TRIPLES = "triples.jsonl"          # graph.link.triples: the embedded edges, row i = vector i
TRIPLE_VECTORS = "triple_vectors.npy"
BUILDERS = ("rules", "extract")
SCHEMAS = ("ontology", "open")


def _keys(section: dict, allowed: set[str], where: str) -> None:
    if not isinstance(section, dict):
        raise ValueError(f"{where} must be a mapping")
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}; allowed {sorted(allowed)}")


def graph_settings(cfg: dict) -> dict:
    """The checked `graph` section, with defaults filled in."""
    graph = cfg.get("graph")
    if not isinstance(graph, dict) or not graph.get("ontology"):
        raise ValueError("the config has no `graph: {ontology: ontology/<version>.yaml, builder: rules}` section")
    _keys(graph, {"ontology", "builder", "build_id", "extract", "resolve", "link"}, "graph")
    builder = graph.get("builder", "rules")
    if builder not in BUILDERS:
        raise ValueError(f"graph.builder must be one of {BUILDERS}, got {builder!r}")
    build_id = graph.get("build_id", 0)
    if isinstance(build_id, bool) or not isinstance(build_id, int):
        raise ValueError(f"graph.build_id must be a whole number, got {build_id!r}")
    out = {"ontology": graph["ontology"], "builder": builder, "build_id": build_id}
    if builder == "extract":
        ex = graph.get("extract")
        _keys(ex, {"provider", "model", "prompt", "temperature", "schema", "max_failed_units"}, "graph.extract")
        if not ex.get("model") or not ex.get("prompt"):
            raise ValueError("graph.extract needs `model` and `prompt`")
        ex = {"provider": ex.get("provider", "gemini"), "model": ex["model"], "prompt": ex["prompt"],
              "temperature": float(ex.get("temperature", 0)), "schema": ex.get("schema", "ontology"),
              "max_failed_units": ex.get("max_failed_units", 0)}
        if ex["schema"] not in SCHEMAS:
            raise ValueError(f"graph.extract.schema must be one of {SCHEMAS}, got {ex['schema']!r}")
        if isinstance(ex["max_failed_units"], bool) or not isinstance(ex["max_failed_units"], int) \
                or ex["max_failed_units"] < 0:
            raise ValueError("graph.extract.max_failed_units must be a whole number of at least 0")
        out["extract"] = ex
    elif "extract" in graph:
        raise ValueError("graph.extract is only read by builder `extract`")
    if "resolve" in graph:
        rs = graph["resolve"] or {}
        _keys(rs, {"aliases", "similar_threshold"}, "graph.resolve")
        threshold = rs.get("similar_threshold")
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                                      or not 0 < threshold <= 1):
            raise ValueError(f"graph.resolve.similar_threshold must be in (0, 1], got {threshold!r}")
        if threshold is not None and not cfg.get("embedding"):
            raise ValueError("graph.resolve.similar_threshold embeds node names: the config needs an `embedding` section")
        out["resolve"] = {"aliases": rs.get("aliases"), "similar_threshold": threshold}
    if "link" in graph:
        lk = graph["link"] or {}
        _keys(lk, {"triples"}, "graph.link")
        if not isinstance(lk.get("triples", False), bool):
            raise ValueError("graph.link.triples must be true or false")
        if lk.get("triples") and not cfg.get("embedding"):
            raise ValueError("graph.link.triples embeds every edge: the config needs an `embedding` section")
        out["link"] = {"triples": bool(lk.get("triples"))}
    return out


def named_files(settings: dict) -> list[str]:
    """The files the graph settings name besides the ontology (prompt, alias file)."""
    return [f for f in ((settings.get("extract") or {}).get("prompt"), (settings.get("resolve") or {}).get("aliases")) if f]


def expected_record(cfg: dict, root: Path | None = None) -> dict:
    """What build.json's `graph` must say for this config and ontology file, now (counts excluded)."""
    from .graph_extract import EXTRACT_VERSION
    from .graph_rules import RULES_VERSION
    from .resolve import RESOLVE_VERSION

    root = root or project_root()
    settings = graph_settings(cfg)
    hashes = {}
    for name in [settings["ontology"], *named_files(settings)]:
        if not (root / name).is_file():
            raise ValueError(f"the graph settings name {name}, which does not exist")
        hashes[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return {"ontology": settings["ontology"], "ontology_sha256": hashes[settings["ontology"]],
            "builder": settings["builder"], "build_id": settings["build_id"],
            "versions": {"rules": RULES_VERSION, "extract": EXTRACT_VERSION, "resolve": RESOLVE_VERSION},
            "files": {k: v for k, v in hashes.items() if k != settings["ontology"]},
            **({"link": settings["link"]} if settings.get("link", {}).get("triples") else {})}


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
        problems.append(f"the graph was built differently ({'; '.join(diffs)}): an ontology, prompt or alias file a "
                        f"build used is frozen; write a new version and point the config at it, or delete {folder}")
    if record.get("link") and "link" not in expected:  # the other way round is in `diffs`
        problems.append(f"the graph was built with link {record['link']!r}, the config has none: point the config at "
                        f"the same graph section, or delete {folder} and build again")
    for name in ("nodes.jsonl", "edges.jsonl", *((TRIPLE_VECTORS, TRIPLES) if expected.get("link") else ())):
        if not (folder / GRAPH_DIR / name).is_file():
            problems.append(f"{folder / GRAPH_DIR / name} is missing: delete {folder} and build again")
    return problems


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write(folder: Path, nodes: list[dict], edges: list[dict], aliases: list[dict], merges: list[dict] = ()) -> Path:
    out = folder / GRAPH_DIR
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "nodes.jsonl", nodes)
    _write_jsonl(out / "edges.jsonl", edges)
    _write_jsonl(out / "aliases.jsonl", aliases)
    _write_jsonl(out / "merges.jsonl", list(merges))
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
