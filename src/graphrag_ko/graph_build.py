"""Build the index and the graph of a config into one keyed folder (docs/DESIGN.md sections 4-5).

    python -m graphrag_ko.graph_build --config configs/<graph config>.yaml

Config:

    graph:
      ontology: ontology/v1.yaml     # the file, not the folder, so labkit freezes it once an evaluated run used it
      builder: rules                 # graphrag_ko.graph_rules (no model) | extract (graphrag_ko.graph_extract)
      extract: {...}                 # builder extract only; resolve: {...} optional (graphrag_ko.graph_store)
      link: {triples: true}          # optional: embed every edge once, for `expansion.seed: triples` (embed_triples)

`graph` must be one of labkit.yaml's `index_keys` (with corpus, chunking, retrieval.tokenizer, embedding): another
ontology file or builder gets its own folder. The folder holds what graphrag_ko.index builds (chunks, tokens,
vectors) and `graph/` (graphrag_ko.graph_store); build.json is written last and records the graph under `graph`:
the ontology file, its hash and version, the builder and its version, the counts, the builder's own counts
(`stats`) and the validation summary. A folder is written once; a second build of the same key refuses.

Builder `extract` runs graphrag_ko.graph_extract over every chunk, then graphrag_ko.resolve (always for `extract`,
for `rules` only when the config has `graph.resolve`); the merge log is graph/merges.jsonl. build.json `calls` holds
the extraction calls (cached ones included, see graph_extract) and the name embeddings of `similar_to`. More failed
units than `graph.extract.max_failed_units` stops the build before build.json; `--workers` sets the parallel calls
(not a setting: it does not change the graph).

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

from labkit.cost import record_call

from . import graph_extract, graph_rules, graph_store, index, resolve
from .embeddings import get_embedder
from .graph_validate import format_report, summary, validate
from .ontology import OntologyError, load


class GraphErrors(RuntimeError):
    pass


def build(cfg: dict, scope: str = index.SCOPE, root: Path | None = None, workers: int = 4) -> Path:
    root = root or project_root()
    settings = graph_store.graph_settings(cfg)
    ontology = load(settings["ontology"], root)
    expected = graph_store.expected_record(cfg, root)
    if expected["ontology_sha256"] != ontology.sha256:
        raise RuntimeError(f"{settings['ontology']} changed while the build started")

    if "resolve" in settings and settings["resolve"]["aliases"]:
        groups = resolve.load_alias_file(root / settings["resolve"]["aliases"], set(ontology.classes))
    else:
        groups = []
    open_schema = settings["builder"] == "extract" and settings["extract"]["schema"] == "open"

    def extend(folder: Path, pages: list[dict], chunks: list[dict]) -> dict:
        calls: list[dict] = []
        if settings["builder"] == "rules":
            nodes, edges, aliases, stats = graph_rules.build(ontology, pages, chunks)
        else:
            maps, aliases = graph_rules.aliases(ontology, pages, chunks)
            result = graph_extract.run(cfg, ontology, settings, pages, chunks, workers, root, alias_maps=maps)
            nodes, edges, stats, calls = result["nodes"], result["edges"], result["stats"], result["calls"]
            allowed = settings["extract"]["max_failed_units"]
            if stats.get("failed_units", 0) > allowed:
                failed = [u["chunk_id"] for u in result["units"] if "error" in u]
                raise GraphErrors(f"{len(failed)} units failed (graph.extract.max_failed_units {allowed}); their calls "
                                  f"are in {graph_extract.CACHE_DIR / 'calls.jsonl'}, the rest is cached: "
                                  f"{failed[:10]}")
        merges, resolve_stats = [], None
        if settings["builder"] == "extract" or "resolve" in settings:
            threshold = (settings.get("resolve") or {}).get("similar_threshold")
            embed = None
            if threshold is not None:
                emb = index.embedding_settings(cfg)
                embedder = get_embedder(emb["provider"], emb["model"], emb["dims"])
                embed = lambda text: embedder(text, "document")  # noqa: E731
            nodes, edges, merges, replies, resolve_stats = resolve.resolve(
                nodes, edges, groups, threshold, embed, {c["chunk_id"]: i for i, c in enumerate(chunks)})
            steps: dict = {"calls": []}
            for r in replies:
                record_call(steps, node="graph.resolve.embed", model=r.model, kind="embedding",
                            input_tokens=r.input_tokens, seconds=r.seconds)
            calls += steps["calls"]
        report = validate(ontology, nodes, edges, {c["chunk_id"] for c in chunks}, open=open_schema)
        if not report["ok"]:
            raise GraphErrors(f"the graph has errors; nothing marked as built in {folder}:\n{format_report(report)}")
        graph_store.write(folder, nodes, edges, aliases, merges)
        triples = 0
        if settings.get("link", {}).get("triples"):
            triples, link_calls = embed_triples(cfg, folder, nodes, edges)
            calls += link_calls
        return {"calls": calls, "record": {"graph": {**expected, "ontology_version": ontology.version,
                                                     "nodes": len(nodes), "edges": len(edges), "aliases": len(aliases),
                                                     "merges": len(merges), "triples": triples,
                                                     "nodes_by_class": report["nodes_by_class"],
                                                     "edges_by_relation": report["edges_by_relation"],
                                                     "stats": stats, "resolve": resolve_stats,
                                                     "validation": summary(report)}}}

    return index.build(cfg, scope, root, extend=extend)


def triple_text(edge: dict, names: dict) -> str:
    return f"{names.get(edge['source'], edge['source'])} {edge['relation']} {names.get(edge['target'], edge['target'])}"


def embed_triples(cfg: dict, folder: Path, nodes: list[dict], edges: list[dict]) -> tuple[int, list[dict]]:
    """graph.link.triples: every edge but similar_to embedded once as "<source name> <relation> <target name>"
    (HippoRAG 2's query-to-triple linking, docs/DESIGN.md section 8.1 item 2), written to graph/triples.jsonl and
    graph/triple_vectors.npy (row i = line i); the calls (node `graph.link.embed`) go to build.json."""
    import numpy as np

    names = {n["id"]: n.get("name", n["id"]) for n in nodes}
    kept = [e for e in edges if e["relation"] != "similar_to"]
    rows = [{"source": e["source"], "relation": e["relation"], "target": e["target"], "text": triple_text(e, names)}
            for e in kept]
    vectors, calls = (index.embed_chunks(cfg, [{"content": r["text"]} for r in rows], node="graph.link.embed",
                                         title="triple") if rows else (np.zeros((0, 1), dtype=np.float32), []))
    out = folder / graph_store.GRAPH_DIR
    with (out / graph_store.TRIPLES).open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(out / graph_store.TRIPLE_VECTORS, np.asarray(vectors, dtype=np.float32), allow_pickle=False)
    return len(rows), calls


def main(argv: list[str]) -> int:
    from labkit.config import load_config
    from labkit.env import setup

    setup()
    parser = argparse.ArgumentParser(prog="python -m graphrag_ko.graph_build")
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=4, help="parallel extraction calls (builder extract)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    try:
        folder = build(cfg, workers=args.workers)
    except (GraphErrors, OntologyError, FileExistsError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    g = record["graph"]
    print(f"built {folder}: {record['chunks']} chunks; graph {g['nodes']} nodes, {g['edges']} edges, "
          f"{g['aliases']} aliases (ontology {g['ontology']} {g['ontology_version']}, builder {g['builder']})")
    print("nodes by class: " + ", ".join(f"{k} {v}" for k, v in g["nodes_by_class"].items()))
    print("edges by relation: " + ", ".join(f"{k} {v}" for k, v in g["edges_by_relation"].items()))
    if g["builder"] == "extract":
        st = g["stats"]
        print(f"extraction: {st.get('live_calls', 0)} calls, {st.get('cached_calls', 0)} from the cache, "
              f"{st.get('failed_units', 0)} failed; {st['relations_kept']} of {st['relations_proposed']} relations "
              f"kept, refused {st['refused']}; {g['merges']} merges (graph/merges.jsonl)")
    counts = {k: v for k, v in g["validation"]["counts"].items() if v}
    if counts:
        print("warnings: " + ", ".join(f"{k} {v}" for k, v in counts.items())
              + " (python -m graphrag_ko.graph_validate --config ... lists them)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
