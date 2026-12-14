"""Entity resolution: merge nodes that name one entity, by rules that are certain, and log every merge
(docs/ONTOLOGY.md section 3; docs/DESIGN.md section 8.1, item 1).

Merges, in this order, each within one class:
1. `alias_file`: groups from the alias file (`graph.resolve.aliases`), the first name of a group is kept:

       version: aliases-v1
       same:
         - {class: Ordinance, names: [가람시 주차장 조례, 주차장조례, 주차장 조례]}

   Like an ontology, a used alias file is frozen (a fix is a new file); the build records its hash.
2. `normalized`: names equal once spaces, punctuation and case are dropped (graphrag_ko.graph_validate.normalized).
   The name with the most provenance units is kept (ties: the shorter, then the first in sort order).

Short names a document defines (`(이하 "주차장조례"라 한다)`) are resolved earlier, when keys are made
(graphrag_ko.graph_rules, graphrag_ko.graph_extract), because they hold only in that document.

A merged node's provenance joins the kept node's. Edges are rewritten to the kept ids; one that now joins a node to
itself is dropped and counted (`self_loops_dropped`); two that became the same are joined. Each merge is one record
in graph/merges.jsonl: {"class", "into", "merged", "rule", "evidence"}.

Not merged: names that are only similar. With `graph.resolve.similar_threshold`, every node name is embedded once
(the config's `embedding`, recorded as calls of node `graph.resolve.embed`) and each pair of one class whose cosine
is at least the threshold gets a `similar_to` edge with its `score` (HippoRAG 2 keeps such synonym edges instead of
merging). `similar_to` is a built-in relation: graphrag_ko.graph_validate accepts it between two nodes of one class.
Its provenance is the first unit of each of the two nodes.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .graph_store import MAX_EVIDENCE
from .graph_validate import SIMILAR, normalized

RESOLVE_VERSION = 1


def load_alias_file(path: Path, classes: set[str]) -> list[dict]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) - {"version", "same"} or not isinstance(raw.get("same"), list):
        raise ValueError(f"{path}: needs `version` and a list `same` of {{class, names}}")
    groups = []
    for i, g in enumerate(raw["same"]):
        if not isinstance(g, dict) or set(g) != {"class", "names"}:
            raise ValueError(f"{path}: same[{i}] needs exactly `class` and `names`")
        names = g["names"]
        if g["class"] not in classes:
            raise ValueError(f"{path}: same[{i}].class {g['class']!r} is not a class of the ontology")
        if not isinstance(names, list) or len(names) < 2 or not all(isinstance(n, str) and n.strip() for n in names):
            raise ValueError(f"{path}: same[{i}].names must list at least two names")
        groups.append({"class": g["class"], "names": [" ".join(n.split()) for n in names]})
    return groups


class _Merger:
    def __init__(self, nodes: list[dict]):
        self.nodes = {n["id"]: {**n, "provenance": list(n["provenance"])} for n in nodes}
        self.into: dict[str, str] = {}
        self.merges: list[dict] = []

    def find(self, nid: str) -> str:
        while nid in self.into:
            nid = self.into[nid]
        return nid

    def merge(self, keep: str, other: str, rule: str, evidence: str) -> None:
        keep, other = self.find(keep), self.find(other)
        if keep == other:
            return
        a, b = self.nodes[keep], self.nodes.pop(other)
        seen = {u["chunk_id"] for u in a["provenance"]}
        a["provenance"] += [u for u in b["provenance"] if u["chunk_id"] not in seen]
        if "defined" in a or "defined" in b:
            a["defined"] = bool(a.get("defined")) or bool(b.get("defined"))
        self.into[other] = keep
        self.merges.append({"class": a["class"], "into": keep, "merged": other, "rule": rule, "evidence": evidence})


def resolve(nodes: list[dict], edges: list[dict], groups: list[dict] = (), similar_threshold: float | None = None,
            embed=None, chunk_order: dict[str, int] | None = None) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    """(nodes, edges, merges, embedding replies, stats). `embed(text)` -> labkit_ko-style Embedding, for similar_to."""
    m = _Merger(nodes)
    for g in groups:
        keep = f"{g['class']}:{g['names'][0]}"
        present = [f"{g['class']}:{n}" for n in g["names"] if f"{g['class']}:{n}" in m.nodes]
        if not present:
            continue
        if keep not in m.nodes:  # the canonical name was never found: the first present node takes it
            first = m.nodes.pop(present[0])
            m.nodes[keep] = {**first, "id": keep, "name": g["names"][0]}
            m.into[present[0]] = keep
            m.merges.append({"class": g["class"], "into": keep, "merged": present[0], "rule": "alias_file",
                             "evidence": " = ".join(g["names"])})
        for nid in present:
            m.merge(keep, nid, "alias_file", " = ".join(g["names"]))
    by_norm = defaultdict(list)
    for nid, n in m.nodes.items():
        by_norm[(n["class"], normalized(n["name"]))].append(nid)
    for (_, norm), ids in sorted(by_norm.items()):
        if len(ids) < 2 or not norm:
            continue
        keep = sorted(ids, key=lambda i: (-len(m.nodes[i]["provenance"]), len(m.nodes[i]["name"]), i))[0]
        for nid in sorted(ids):
            if nid != keep:
                m.merge(keep, nid, "normalized", f"{m.nodes[keep]['name']} ~ {nid.split(':', 1)[1]}")
    order = chunk_order or {}
    for n in m.nodes.values():
        n["provenance"].sort(key=lambda u: (order.get(u["chunk_id"], 0), u["chunk_id"]))

    stats = defaultdict(int)
    joined: dict[tuple, dict] = {}
    for e in edges:
        s, t = m.find(e["source"]), m.find(e["target"])
        if s == t:
            stats["self_loops_dropped"] += 1
            continue
        key = (s, e["relation"], t)
        if key not in joined:
            joined[key] = {**e, "source": s, "target": t, "provenance": list(e["provenance"]), "evidence": list(e["evidence"])}
            continue
        j = joined[key]
        stats["edges_joined"] += 1
        seen = {u["chunk_id"] for u in j["provenance"]}
        j["provenance"] += [u for u in e["provenance"] if u["chunk_id"] not in seen]
        j["evidence"] += [x for x in e["evidence"] if x not in j["evidence"]][: MAX_EVIDENCE - len(j["evidence"])]

    replies = []
    if similar_threshold is not None:
        by_class = defaultdict(list)
        for nid in sorted(m.nodes):
            by_class[m.nodes[nid]["class"]].append(nid)
        for cls, ids in by_class.items():
            if len(ids) < 2:
                continue
            got = [embed(m.nodes[i]["name"]) for i in ids]
            replies += got
            vectors = np.asarray([r.vector for r in got], dtype=np.float32)
            scores = vectors @ vectors.T
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    if scores[a, b] >= similar_threshold:
                        na, nb = m.nodes[ids[a]], m.nodes[ids[b]]
                        joined[(ids[a], SIMILAR, ids[b])] = {
                            "source": ids[a], "target": ids[b], "relation": SIMILAR, "score": round(float(scores[a, b]), 4),
                            "provenance": [na["provenance"][0], nb["provenance"][0]],
                            "evidence": [f"{na['name']} ~ {nb['name']}"]}
                        stats["similar_edges"] += 1
    stats["merges"] = len(m.merges)
    out_edges = []
    for k in sorted(joined):
        e = joined[k]
        e["provenance"].sort(key=lambda u: (order.get(u["chunk_id"], 0), u["chunk_id"]))
        out_edges.append(e)
    return [m.nodes[i] for i in sorted(m.nodes)], out_edges, m.merges, replies, dict(stats)
