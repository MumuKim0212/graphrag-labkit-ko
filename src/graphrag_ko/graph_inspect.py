"""Show the neighborhood of a unit or an entity in a built graph, as text or as a Mermaid diagram. No model.

    python -m graphrag_ko.graph_inspect --config configs/<graph config>.yaml --entity "제5조" [--hops 1] [--mermaid]
    python -m graphrag_ko.graph_inspect --config ... --unit "가람시 주차장 조례#p3#c0"

`--entity` picks nodes by id (`Article:가람시 주차장 조례 제5조`), else by exact name, else by a part of the name;
several matches are all seeds (up to MAX_SEEDS; more is refused with the list). `--unit` picks the nodes and the
edges whose provenance holds that chunk. From the seeds, every node within `--hops` edges (either direction) is
shown, up to `--max-nodes` (nearest first), with the edges among them, each with the pages it came from.

The graph is read only after graphrag_ko.graph_store.verify passes for the config.
"""

import argparse
import sys
from collections import deque

MAX_SEEDS = 10


class NotFound(ValueError):
    pass


def seeds_for_entity(nodes: list[dict], text: str) -> list[str]:
    for test in (lambda n: n["id"] == text, lambda n: n["name"] == text, lambda n: text in n["name"]):
        hits = sorted(n["id"] for n in nodes if test(n))
        if hits:
            if len(hits) > MAX_SEEDS:
                raise NotFound(f"{len(hits)} nodes match {text!r}; be more precise: " + ", ".join(hits[:MAX_SEEDS]) + ", ...")
            return hits
    raise NotFound(f"no node matches {text!r}")


def seeds_for_unit(nodes: list[dict], edges: list[dict], chunk_id: str) -> list[str]:
    found = {n["id"] for n in nodes if any(u["chunk_id"] == chunk_id for u in n["provenance"])}
    for e in edges:
        if any(u["chunk_id"] == chunk_id for u in e["provenance"]):
            found.update((e["source"], e["target"]))
    if not found:
        raise NotFound(f"no node or edge has {chunk_id!r} in its provenance")
    return sorted(found)


def neighborhood(nodes: list[dict], edges: list[dict], seeds: list[str], hops: int,
                 max_nodes: int) -> tuple[list[dict], list[dict]]:
    """Nodes within `hops` of the seeds (breadth first, seeds first), and the edges among them."""
    adjacent: dict[str, list[str]] = {}
    for e in edges:
        adjacent.setdefault(e["source"], []).append(e["target"])
        adjacent.setdefault(e["target"], []).append(e["source"])
    distance = {s: 0 for s in seeds}
    queue = deque(seeds)
    while queue and len(distance) < max_nodes:
        current = queue.popleft()
        if distance[current] >= hops:
            continue
        for other in sorted(adjacent.get(current, [])):
            if other not in distance and len(distance) < max_nodes:
                distance[other] = distance[current] + 1
                queue.append(other)
    by_id = {n["id"]: n for n in nodes}
    picked = [by_id[i] for i in sorted(distance, key=lambda i: (distance[i], i))]
    kept = [e for e in edges if e["source"] in distance and e["target"] in distance]
    return picked, kept


def _pages(units: list[dict]) -> str:
    seen = []
    for u in units:
        label = f"{u['source']} p.{u['page']}"
        if label not in seen:
            seen.append(label)
    return "; ".join(seen)


def to_text(nodes: list[dict], edges: list[dict]) -> str:
    lines = [f"{len(nodes)} nodes, {len(edges)} edges"]
    lines += [f"  {n['id']}{'' if n.get('defined', True) else '  (not defined in the corpus)'}  [{_pages(n['provenance'])}]"
              for n in nodes]
    lines += [f"  {e['source']} -{e['relation']}-> {e['target']}  [{_pages(e['provenance'])}]  {e['evidence'][0]!r}"
              for e in edges]
    return "\n".join(lines)


def _label(text: str) -> str:
    return text.replace('"', "#quot;")


def to_mermaid(nodes: list[dict], edges: list[dict]) -> str:
    ids = {n["id"]: f"n{i}" for i, n in enumerate(nodes)}
    lines = ["flowchart LR"]
    lines += [f'  {ids[n["id"]]}["{_label(n["class"])}: {_label(n["name"])}"]' for n in nodes]
    lines += [f"  {ids[e['source']]} -->|{_label(e['relation'])}| {ids[e['target']]}" for e in edges]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    from labkit.config import load_config
    from labkit.env import setup

    from . import graph_store, index

    setup()
    parser = argparse.ArgumentParser(prog="python -m graphrag_ko.graph_inspect")
    parser.add_argument("--config", required=True)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--entity", help="node id, name, or part of a name")
    which.add_argument("--unit", help="a chunk id")
    parser.add_argument("--hops", type=int, default=1)
    parser.add_argument("--max-nodes", type=int, default=40)
    parser.add_argument("--mermaid", action="store_true", help="print a Mermaid flowchart instead of text")
    args = parser.parse_args(argv)
    if args.hops < 0 or args.max_nodes < 1:
        parser.error("--hops must be 0 or more and --max-nodes at least 1")
    cfg = load_config(args.config)
    folder = index.index_folder(cfg)
    problems = graph_store.verify(folder, cfg)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    nodes, edges, _ = graph_store.load(folder)
    try:
        seeds = seeds_for_entity(nodes, args.entity) if args.entity else seeds_for_unit(nodes, edges, args.unit)
    except NotFound as e:
        print(str(e), file=sys.stderr)
        return 1
    picked, kept = neighborhood(nodes, edges, seeds, args.hops, args.max_nodes)
    print(to_mermaid(picked, kept) if args.mermaid else to_text(picked, kept))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
