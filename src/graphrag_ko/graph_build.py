"""Build the index and the graph of a config into one keyed folder (docs/DESIGN.md sections 4-5).

    python -m graphrag_ko.graph_build --config configs/<graph config>.yaml

Config:

    graph:
      ontology: ontology/v1.yaml     # the file, not the folder, so labkit freezes it once an evaluated run used it
      builder: rules                 # graphrag_ko.graph_rules (no model); `extract` comes with M3

`graph` must be one of labkit.yaml's `index_keys` (with corpus, chunking, retrieval.tokenizer, embedding): another
ontology file or builder gets its own folder. The folder holds what graphrag_ko.index builds (chunks, tokens,
vectors) and `graph/` (graphrag_ko.graph_store); build.json is written last and records the graph under `graph`:
the ontology file, its hash and version, the builder and its version, the counts, the builder's own counts
(`stats`) and the validation summary. A folder is written once; a second build of the same key refuses.

The ontology is loaded and checked before anything else, so a broken ontology costs no embedding call. The graph
is validated (graphrag_ko.graph_validate) before build.json is written: a graph with any error (a node or edge
without provenance, a schema violation) is not written as complete, and the command names the errors.
labkit.env.setup() runs first, as for every entry point.
"""

import argparse
import json
import sys
from pathlib import Path

from labkit.paths import project_root

from . import graph_rules, graph_store, index
from .graph_validate import format_report, summary, validate
from .ontology import OntologyError, load


class GraphErrors(RuntimeError):
    pass


def build(cfg: dict, scope: str = index.SCOPE, root: Path | None = None) -> Path:
    root = root or project_root()
    settings = graph_store.graph_settings(cfg)
    ontology = load(settings["ontology"], root)
    expected = graph_store.expected_record(cfg, root)
    if expected["ontology_sha256"] != ontology.sha256:
        raise RuntimeError(f"{settings['ontology']} changed while the build started")

    def extend(folder: Path, pages: list[dict], chunks: list[dict]) -> dict:
        nodes, edges, aliases, stats = graph_rules.build(ontology, pages, chunks)
        report = validate(ontology, nodes, edges, {c["chunk_id"] for c in chunks})
        if not report["ok"]:
            raise GraphErrors(f"the graph has errors; nothing marked as built in {folder}:\n{format_report(report)}")
        graph_store.write(folder, nodes, edges, aliases)
        return {"calls": [], "record": {"graph": {**expected, "ontology_version": ontology.version,
                                                  "nodes": len(nodes), "edges": len(edges), "aliases": len(aliases),
                                                  "nodes_by_class": report["nodes_by_class"],
                                                  "edges_by_relation": report["edges_by_relation"],
                                                  "stats": stats, "validation": summary(report)}}}

    return index.build(cfg, scope, root, extend=extend)


def main(argv: list[str]) -> int:
    from labkit.config import load_config
    from labkit.env import setup

    setup()
    parser = argparse.ArgumentParser(prog="python -m graphrag_ko.graph_build")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    try:
        folder = build(cfg)
    except (GraphErrors, OntologyError, FileExistsError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    g = record["graph"]
    print(f"built {folder}: {record['chunks']} chunks; graph {g['nodes']} nodes, {g['edges']} edges, "
          f"{g['aliases']} aliases (ontology {g['ontology']} {g['ontology_version']}, builder {g['builder']})")
    print("nodes by class: " + ", ".join(f"{k} {v}" for k, v in g["nodes_by_class"].items()))
    print("edges by relation: " + ", ".join(f"{k} {v}" for k, v in g["edges_by_relation"].items()))
    counts = {k: v for k, v in g["validation"]["counts"].items() if v}
    if counts:
        print("warnings: " + ", ".join(f"{k} {v}" for k, v in counts.items())
              + " (python -m graphrag_ko.graph_validate --config ... lists them)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
