"""Context expansion after hybrid search: over the graph (system `graph`) or over adjacent chunks (system
`hybrid-neighbors`, the non-graph control), with the same limits and the same trace (docs/ONTOLOGY.md section 4).

Both start from the hybrid context (graphrag_ko.system.HybridSystem: the top `retrieval.k` chunks) and add at most
`expansion.max_units` chunks after it; the hybrid context itself is never reordered or cut. So at equal `max_units`
the two systems give the answer step the same number of units, and any difference is which units were added.

Config (top-level `expansion`, not under `graph`: `graph` is an index key, and a retrieval setting must not rebuild
the graph):

    expansion:
      seed_units: 3        # the first N hybrid chunks seed the expansion (default retrieval.k)
      max_units: 3         # chunks added at most (required)
      # graph only:
      hops: 1              # edges followed from a seed (default 1)
      fan_out: 5           # edges followed from one node per hop (default 5)
      units_per_node: 1    # chunks taken from one reached node's provenance (default 1, in chunk order)
      direction: out       # out: follow edges from source to target; both: also backwards
      relations: [...]     # relations followed (default: every ontology relation except `contains` rules)
      exclude_classes: [...]  # classes never seeded or reached (default: the document class, whose provenance is
                           # a whole file)
      # hybrid-neighbors only:
      window: 1            # chunks before and after a seed chunk in its file (default 1)

Graph expansion:
1. Seeds: nodes (not of an excluded class) whose provenance holds one of the seed chunks, in seed-chunk order.
2. Hop 0: the seeds' other provenance chunks (an article that runs onto the next page is completed first).
3. Hops 1..`hops`: from each node of the frontier, its edges of the listed relations, ordered by the relations' order
   in the list and then by the other end's id, at most `fan_out` new nodes per node. similar_to edges are followed
   only when listed.
4. Units: the reached nodes in hop order, `units_per_node` chunks each, skipping chunks already in the context, until
   `max_units`. Each added unit carries `via`: the edge (or `seed`) that reached its node, and the hop.

Neighbor expansion: for each seed chunk in order, the chunks before and after it in the same file (crossing pages),
nearest first, until `max_units`; `via` names the seed chunk.

Trace, in `steps["expansion"]`: {"method", "limits", "seeds", "edges" (graph: each edge followed, with hop and
direction), "added" ([{chunk_id, source, page, via, hop}]), "fallback"}. `fallback` names why nothing was added
(no seed node, no edge, no new unit); the context is then the hybrid one, as is. No model call is made.
"""

from collections import defaultdict

from labkit.paths import project_root

from . import graph_store
from .ontology import load

GRAPH_KEYS = {"seed_units", "max_units", "hops", "fan_out", "units_per_node", "direction", "relations", "exclude_classes"}
NEIGHBOR_KEYS = {"seed_units", "max_units", "window"}
DIRECTIONS = ("out", "both")


def _whole(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"expansion.{name} must be a whole number of at least {minimum}, got {value!r}")
    return value


def expansion_settings(cfg: dict, method: str) -> dict:
    """The checked `expansion` section for `graph` or `neighbors`, defaults filled in (graph lists stay None until
    the ontology is known)."""
    raw = cfg.get("expansion")
    if not isinstance(raw, dict):
        raise ValueError(f"system needs an `expansion` section (at least max_units) for {method} expansion")
    allowed = GRAPH_KEYS if method == "graph" else NEIGHBOR_KEYS
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"expansion: unknown keys {sorted(unknown)} for {method} expansion; allowed {sorted(allowed)}")
    if "max_units" not in raw:
        raise ValueError("expansion.max_units is required: it fixes how much context the expansion may add")
    out = {"seed_units": _whole(raw.get("seed_units", cfg["retrieval"]["k"]), "seed_units", 1),
           "max_units": _whole(raw["max_units"], "max_units", 0)}
    if method == "neighbors":
        out["window"] = _whole(raw.get("window", 1), "window", 1)
        return out
    out.update(hops=_whole(raw.get("hops", 1), "hops", 0), fan_out=_whole(raw.get("fan_out", 5), "fan_out", 1),
               units_per_node=_whole(raw.get("units_per_node", 1), "units_per_node", 1),
               direction=raw.get("direction", "out"), relations=raw.get("relations"),
               exclude_classes=raw.get("exclude_classes"))
    if out["direction"] not in DIRECTIONS:
        raise ValueError(f"expansion.direction must be one of {DIRECTIONS}, got {out['direction']!r}")
    for key in ("relations", "exclude_classes"):
        if out[key] is not None and (not isinstance(out[key], list) or not all(isinstance(x, str) for x in out[key])):
            raise ValueError(f"expansion.{key} must be a list of names")
    return out


def _unit(chunk: dict) -> dict:
    return {"chunk_id": chunk["chunk_id"], "source": chunk["source"], "page": chunk["page"]}


class GraphExpander:
    """Loaded once per index folder; `expand` is read-only, so threads may share it."""

    def __init__(self, cfg: dict, folder, root=None):
        self.limits = expansion_settings(cfg, "graph")
        settings = graph_store.graph_settings(cfg)
        ontology = load(settings["ontology"], root or project_root())
        if self.limits["relations"] is None:
            self.limits["relations"] = [r.name for r in ontology.relations if r.rule != "contains"]
        if self.limits["exclude_classes"] is None:
            self.limits["exclude_classes"] = [ontology.document_class]
        known = {r.name for r in ontology.relations} | {"similar_to"}
        unknown = sorted(set(self.limits["relations"]) - known)
        if unknown:
            raise ValueError(f"expansion.relations: {unknown} are not relations of {settings['ontology']}")
        nodes, edges, _ = graph_store.load(folder)
        excluded = set(self.limits["exclude_classes"])
        self.nodes = {n["id"]: n for n in nodes if n["class"] not in excluded}
        self.by_unit = defaultdict(list)
        for n in self.nodes.values():
            for u in n["provenance"]:
                self.by_unit[u["chunk_id"]].append(n["id"])
        rank = {r: i for i, r in enumerate(self.limits["relations"])}
        self.adjacent = defaultdict(list)
        for e in edges:
            if e["relation"] not in rank or e["source"] not in self.nodes or e["target"] not in self.nodes:
                continue
            self.adjacent[e["source"]].append((rank[e["relation"]], e["target"], e, "out"))
            if self.limits["direction"] == "both":
                self.adjacent[e["target"]].append((rank[e["relation"]], e["source"], e, "in"))
        for v in self.adjacent.values():
            v.sort(key=lambda x: (x[0], x[1], x[3]))

    def expand(self, context: list[dict], chunks_by_id: dict[str, dict]) -> tuple[list[dict], dict]:
        lim = self.limits
        trace = {"method": "graph", "limits": dict(lim), "seeds": [], "edges": [], "added": [], "fallback": None}
        seed_ids = [u["chunk_id"] for u in context[: lim["seed_units"]]]
        reached: dict[str, tuple[int, dict | None]] = {}
        for cid in seed_ids:
            for nid in sorted(self.by_unit.get(cid, [])):
                if nid not in reached:
                    reached[nid] = (0, None)
                    trace["seeds"].append({"node": nid, "from_unit": cid})
        if not reached:
            trace["fallback"] = "no seed node"
            return [], trace
        frontier = list(reached)
        for hop in range(1, lim["hops"] + 1):
            nxt = []
            for nid in frontier:
                taken = 0
                for _, other, e, direction in self.adjacent.get(nid, []):
                    if taken >= lim["fan_out"]:
                        break
                    if other in reached:
                        continue
                    reached[other] = (hop, e)
                    nxt.append(other)
                    taken += 1
                    trace["edges"].append({"source": e["source"], "relation": e["relation"], "target": e["target"],
                                           "hop": hop, "direction": direction})
            frontier = nxt
        have = {u["chunk_id"] for u in context}
        added = []
        for nid, (hop, e) in sorted(reached.items(), key=lambda kv: kv[1][0]):  # stable: discovery order within a hop
            units = [u for u in self.nodes[nid]["provenance"] if u["chunk_id"] not in have]
            for u in units[: lim["units_per_node"] if hop > 0 else len(units)]:
                if len(added) >= lim["max_units"]:
                    break
                have.add(u["chunk_id"])
                via = "seed" if e is None else f"{e['source']} -{e['relation']}-> {e['target']}"
                added.append({**chunks_by_id[u["chunk_id"]], "score": None, "via": via, "hop": hop, "node": nid})
                trace["added"].append({**_unit(chunks_by_id[u["chunk_id"]]), "via": via, "hop": hop})
        if not added:
            trace["fallback"] = "no edge from the seeds" if len(reached) == len(trace["seeds"]) and lim["hops"] else "no new unit"
        return added, trace


def expand_neighbors(cfg: dict, context: list[dict], chunks: list[dict]) -> tuple[list[dict], dict]:
    lim = expansion_settings(cfg, "neighbors")
    trace = {"method": "neighbors", "limits": dict(lim), "seeds": [], "edges": [], "added": [], "fallback": None}
    position = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    have = {u["chunk_id"] for u in context}
    added = []
    for u in context[: lim["seed_units"]]:
        i = position[u["chunk_id"]]
        trace["seeds"].append({"node": None, "from_unit": u["chunk_id"]})
        for distance in range(1, lim["window"] + 1):
            for j in (i - distance, i + distance):
                if len(added) >= lim["max_units"] or not 0 <= j < len(chunks):
                    continue
                c = chunks[j]
                if c["source"] != u["source"] or c["chunk_id"] in have:
                    continue
                have.add(c["chunk_id"])
                via = f"next to {u['chunk_id']}"
                added.append({**c, "score": None, "via": via, "hop": distance})
                trace["added"].append({**_unit(c), "via": via, "hop": distance})
    if not added:
        trace["fallback"] = "no new unit"
    return added, trace
