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
      seed_rest: true      # add the seeds' own other chunks (default true: hop 0 below). false: they are never added, so
                           # every slot goes to a node an edge reaches; where seeds are long (articles of many chunks)
                           # and max_units is small, hop 0 otherwise takes the slots before any edge is followed
      direction: out       # out: follow edges from source to target; both: also backwards
      relations: [...]     # relations followed (default: every ontology relation except `contains` rules)
      exclude_classes: [...]  # classes never seeded or reached (default: the document class, whose provenance is
                           # a whole file)
      seed: units          # units: from the hybrid chunks (below); triples: from the question's nearest triples
      seed_triples: 5      # seed triples only: how many triples seed (default 5)
      rank: bfs            # bfs (below) or ppr (personalized PageRank, card E)
      damping: 0.5         # ppr only: the chance of following an edge at each step (HippoRAG 2's value)
      passage_weight: 0.05 # ppr only: a seed chunk's share of the reset, against 1 for a seed entity
      # hybrid-neighbors only:
      window: 1            # chunks before and after a seed chunk in its file (default 1)

Nodes marked `"defined": false` (graphrag_ko.graph_rules: an article or a law that is cited but not in the corpus) take
no part in an expansion, as seed, as reached node or in PPR. They have no text of their own: their provenance is every
chunk that cites them, so they would join articles only because both cite the same outside law.

Graph expansion:
1. Seeds (`seed: units`, the default; no model call): nodes (not of an excluded class) whose provenance holds one of
   the seed chunks, in seed-chunk order. `seed: triples` (HippoRAG 2's query-to-triple linking, docs/DESIGN.md
   section 8.1 item 2; needs a graph built with `graph.link.triples: true`): the question is embedded (one call,
   node `retrieve.link.embed`, besides hybrid search's own), scored against graph/triple_vectors.npy, and the ends of
   the best `seed_triples` triples (not of an excluded class) are the seeds, best triple first; the trace lists each
   seed's triple and score.
2. Hop 0: the seeds' other provenance chunks (an article that runs onto the next page is completed first), unless
   `seed_rest: false`.
3. Hops 1..`hops`: from each node of the frontier, its edges of the listed relations, ordered by the relations' order
   in the list and then by the other end's id, at most `fan_out` new nodes per node. similar_to edges are followed
   only when listed.
4. Units: the reached nodes in hop order, `units_per_node` chunks each, skipping chunks already in the context, until
   `max_units`. Each added unit carries `via`: the edge (or `seed`) that reached its node, and the hop.

PPR ranking (`rank: ppr`, after HippoRAG 2; docs/DESIGN.md section 8.1 item 3): one graph of the entity nodes (not
of an excluded class) and a node per chunk; the listed relations join entities, and each entity is joined to the
chunks of its provenance; every edge is walked both ways (weight 1; a listed `similar_to` edge weighs its score).
The reset puts weight on the seed entities (each the normalized hybrid score of its best seed chunk) and on the seed
chunks themselves (normalized score × `passage_weight`). Power iteration (numpy, at most 100 rounds, tolerance 1e-10)
gives each chunk a score; the chunks not in the context are added best first, ties in corpus order, until
`max_units`, with `via: ppr` and `ppr` (the score); with `seed_rest: false` the seed entities' chunks are skipped. `hops`, `fan_out`, `units_per_node` and `direction` do not apply
are ignored with `ppr` (and
`damping`, `passage_weight` with `bfs`, `seed_triples` with `seed: units`): a variant on an adopted card inherits its
keys and cannot remove them. Ignored keys are listed in the trace's `limits.ignored`. HippoRAG 2 tuned damping and passage_weight on English Wikipedia: check them on dev.

Neighbor expansion: for each seed chunk in order, the chunks before and after it in the same file (crossing pages),
nearest first, until `max_units`; `via` names the seed chunk.

Trace, in `steps["expansion"]`: {"method", "limits", "seeds", "edges" (graph: each edge followed, with hop and
direction), "added" ([{chunk_id, source, page, via, hop}]), "fallback"}. `fallback` names why nothing was added
(no seed node, no edge, no new unit); the context is then the hybrid one, as is. No model call is made.
"""

import math
from collections import defaultdict

import numpy as np

from labkit.paths import project_root

from . import graph_store
from .ontology import load

GRAPH_KEYS = {"seed_units", "max_units", "hops", "fan_out", "units_per_node", "direction", "relations", "exclude_classes",
              "rank", "damping", "passage_weight", "seed", "seed_triples", "seed_rest"}
SEEDS = ("units", "triples")
BFS_ONLY = {"hops", "fan_out", "units_per_node", "direction"}
PPR_ONLY = {"damping", "passage_weight"}
RANKS = ("bfs", "ppr")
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
    out["seed"] = raw.get("seed", "units")
    if out["seed"] not in SEEDS:
        raise ValueError(f"expansion.seed must be one of {SEEDS}, got {out['seed']!r}")
    if out["seed"] == "triples":
        out["seed_triples"] = _whole(raw.get("seed_triples", 5), "seed_triples", 1)
    out["seed_rest"] = raw.get("seed_rest", True)
    if not isinstance(out["seed_rest"], bool):
        raise ValueError(f"expansion.seed_rest must be true or false, got {out['seed_rest']!r}")
    out["rank"] = raw.get("rank", "bfs")
    if out["rank"] not in RANKS:
        raise ValueError(f"expansion.rank must be one of {RANKS}, got {out['rank']!r}")
    # a variant on top of an adopted card inherits that card's keys and cannot remove them: the other mode's keys are
    # ignored, and listed in the trace's limits, rather than refused
    ignored = sorted(set(raw) & ((BFS_ONLY if out["rank"] == "ppr" else PPR_ONLY)
                                 | ({"seed_triples"} if out["seed"] == "units" else set())))
    if ignored:
        out["ignored"] = ignored
    if out["rank"] == "ppr":
        for key, default in (("damping", 0.5), ("passage_weight", 0.05)):
            value = raw.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or not (0 < value < 1 if key == "damping" else value >= 0):
                raise ValueError(f"expansion.{key} must be {'in (0, 1)' if key == 'damping' else 'at least 0'}, "
                                 f"got {value!r}")
            out[key] = float(value)
    out.update(hops=_whole(raw.get("hops", 1), "hops", 0), fan_out=_whole(raw.get("fan_out", 5), "fan_out", 1),
               units_per_node=_whole(raw.get("units_per_node", 1), "units_per_node", 1),
               direction=raw.get("direction", "out"), relations=raw.get("relations"),
               exclude_classes=raw.get("exclude_classes"))
    if out["direction"] not in DIRECTIONS:
        raise ValueError(f"expansion.direction must be one of {DIRECTIONS}, got {out['direction']!r}")
    if out["rank"] == "ppr":
        for key in BFS_ONLY:
            del out[key]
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
        self.nodes = {n["id"]: n for n in nodes if n["class"] not in excluded and n.get("defined", True)}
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
            if self.limits.get("direction") == "both":
                self.adjacent[e["target"]].append((rank[e["relation"]], e["source"], e, "in"))
        for v in self.adjacent.values():
            v.sort(key=lambda x: (x[0], x[1], x[3]))
        if self.limits["rank"] == "ppr":
            self._ppr_graph(edges, rank)
        if self.limits["seed"] == "triples":
            if not (settings.get("link") or {}).get("triples"):
                raise ValueError("expansion.seed triples needs a graph built with `graph.link: {triples: true}`")
            from .embeddings import get_embedder
            from .index import embedding_settings, read_pages

            self.triples = read_pages(folder / graph_store.GRAPH_DIR / graph_store.TRIPLES)
            self.triple_vectors = np.load(folder / graph_store.GRAPH_DIR / graph_store.TRIPLE_VECTORS, allow_pickle=False)
            if len(self.triple_vectors) != len(self.triples):
                raise ValueError(f"{folder}: triple vectors and triples.jsonl differ in length: build the graph again")
            emb = embedding_settings(cfg)
            self.embed = get_embedder(emb["provider"], emb["model"], emb["dims"])

    def _seeds(self, context: list[dict], question: str | None, steps: dict | None, trace: dict) -> dict[str, float]:
        """{node: reset weight in (0, 1]}, in seed order; the trace's `seeds` is filled."""
        seeds: dict[str, float] = {}
        if self.limits["seed"] == "units":
            chunks = context[: self.limits["seed_units"]]
            top = max((u.get("score") or 0.0 for u in chunks), default=0.0)
            for u in chunks:
                weight = (u.get("score") or 0.0) / top if top > 0 else 1.0
                for nid in sorted(self.by_unit.get(u["chunk_id"], [])):
                    if nid not in seeds:
                        trace["seeds"].append({"node": nid, "from_unit": u["chunk_id"]})
                    seeds[nid] = max(seeds.get(nid, 0.0), weight)
            return seeds
        from labkit.cost import record_call

        reply = self.embed(question, "query")
        record_call(steps if steps is not None else {"calls": []}, node="retrieve.link.embed", model=reply.model,
                    kind="embedding", input_tokens=reply.input_tokens, seconds=reply.seconds)
        if not len(self.triples):
            return seeds
        scores = self.triple_vectors @ np.asarray(reply.vector, dtype=np.float32)
        order = np.argsort(-scores, kind="stable")
        top = max(float(scores[order[0]]), 0.0)
        taken = 0
        for i in order:
            if taken >= self.limits["seed_triples"]:
                break
            t = self.triples[int(i)]
            ends = [n for n in (t["source"], t["target"]) if n in self.nodes]
            if not ends:
                continue
            taken += 1
            weight = max(float(scores[i]), 0.0) / top if top > 0 else 1.0
            for nid in ends:
                if nid not in seeds:
                    trace["seeds"].append({"node": nid, "from_triple": t["text"], "score": round(float(scores[i]), 4)})
                seeds[nid] = max(seeds.get(nid, 0.0), weight)
        return seeds

    def _ppr_graph(self, edges: list[dict], rank: dict) -> None:
        names = sorted(self.nodes)
        units = sorted({u["chunk_id"] for n in self.nodes.values() for u in n["provenance"]})
        self.ppr_index = {x: i for i, x in enumerate(names + [f"unit:{c}" for c in units])}
        self.ppr_units = units  # position len(names) + i is units[i]
        self.ppr_first_unit = len(names)
        src, dst, weight = [], [], []

        def join(a: str, b: str, w: float) -> None:
            i, j = self.ppr_index[a], self.ppr_index[b]
            src.extend((i, j))
            dst.extend((j, i))
            weight.extend((w, w))

        for e in edges:
            if e["relation"] in rank and e["source"] in self.nodes and e["target"] in self.nodes:
                join(e["source"], e["target"], float(e.get("score", 1.0)) if e["relation"] == "similar_to" else 1.0)
        for nid in names:
            for u in self.nodes[nid]["provenance"]:
                join(nid, f"unit:{u['chunk_id']}", 1.0)
        self.ppr_src, self.ppr_dst = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)
        w = np.asarray(weight, dtype=np.float64)
        out_weight = np.bincount(self.ppr_src, weights=w, minlength=len(self.ppr_index)) if len(w) else \
            np.zeros(len(self.ppr_index))
        self.ppr_share = w / out_weight[self.ppr_src] if len(w) else w
        self.ppr_dangling = out_weight == 0

    def _pagerank(self, reset: np.ndarray) -> np.ndarray:
        d, p = self.limits["damping"], reset.copy()
        for _ in range(100):
            walked = np.bincount(self.ppr_dst, weights=p[self.ppr_src] * self.ppr_share, minlength=len(p))
            nxt = (1 - d) * reset + d * (walked + p[self.ppr_dangling].sum() * reset)
            if np.abs(nxt - p).sum() < 1e-10:
                return nxt
            p = nxt
        return p

    def _taken(self, context: list[dict], seeds) -> set[str]:
        """Chunks the expansion may not add: the context, and with `seed_rest: false` the seeds' own chunks."""
        have = {u["chunk_id"] for u in context}
        if not self.limits["seed_rest"]:
            have |= {u["chunk_id"] for nid in seeds for u in self.nodes[nid]["provenance"]}
        return have

    def _expand_ppr(self, context: list[dict], chunks_by_id: dict[str, dict], trace: dict, question: str | None,
                    steps: dict | None) -> list[dict]:
        lim = self.limits
        nodes = self._seeds(context, question, steps, trace)
        if not nodes:
            trace["fallback"] = "no seed node"
            return []
        reset = np.zeros(len(self.ppr_index))
        for nid, w in nodes.items():
            reset[self.ppr_index[nid]] = max(w, 1e-6)  # a seed with a score at or below 0 still seeds
        seeds = context[: lim["seed_units"]]
        top = max((u.get("score") or 0.0 for u in seeds), default=0.0)
        weight = {u["chunk_id"]: (u.get("score") or 0.0) / top if top > 0 else 1.0 for u in seeds}
        for u in seeds:
            i = self.ppr_index.get(f"unit:{u['chunk_id']}")
            if i is not None:
                reset[i] += weight[u["chunk_id"]] * lim["passage_weight"]
        scores = self._pagerank(reset / reset.sum())[self.ppr_first_unit:]
        have = self._taken(context, nodes)
        position = {cid: i for i, cid in enumerate(chunks_by_id)}  # corpus order: the dict is built from chunks.jsonl
        order = sorted((i for i in range(len(self.ppr_units)) if scores[i] > 0 and self.ppr_units[i] not in have),
                       key=lambda i: (-round(float(scores[i]), 12), position[self.ppr_units[i]]))
        added = []
        for i in order[: lim["max_units"]]:
            c = chunks_by_id[self.ppr_units[i]]
            score = round(float(scores[i]), 6)
            added.append({**c, "score": None, "via": "ppr", "hop": None, "ppr": score})
            trace["added"].append({**_unit(c), "via": "ppr", "hop": None, "ppr": score})
        if not added:
            trace["fallback"] = "no new unit"
        return added

    def expand(self, context: list[dict], chunks_by_id: dict[str, dict], question: str | None = None,
               steps: dict | None = None) -> tuple[list[dict], dict]:
        """`question` and `steps` are read only with `seed: triples` (the embedding call is recorded in steps)."""
        lim = self.limits
        trace = {"method": "graph", "limits": dict(lim), "seeds": [], "edges": [], "added": [], "fallback": None}
        if lim["seed"] == "triples" and question is None:
            raise ValueError("expansion.seed triples needs the question")
        if lim["rank"] == "ppr":
            return self._expand_ppr(context, chunks_by_id, trace, question, steps), trace
        reached: dict[str, tuple[int, dict | None]] = {nid: (0, None)
                                                      for nid in self._seeds(context, question, steps, trace)}
        if not reached:
            trace["fallback"] = "no seed node"
            return [], trace
        have = self._taken(context, reached)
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
