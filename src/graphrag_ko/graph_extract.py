"""LLM extraction of entities and relations per chunk, constrained by the ontology, cached, every call costed
(docs/ONTOLOGY.md section 3, cards B and C). The builder `extract` of graphrag_ko.graph_build.

    python -m graphrag_ko.graph_extract --config configs/<graph config>.yaml --pilot 100 --seed 1 --name pilot_001

Config: `graph.extract: {provider, model, prompt, temperature, schema, max_failed_units}` (graphrag_ko.graph_store).

Prompt file (graphrag_ko.promptfile): with `schema: ontology` its placeholders are exactly {ontology} and {text};
with `schema: open` (card B, no ontology in the prompt) exactly {text}. Either may also hold {unit}: the sections the chunk lies in
(graphrag_ko.graph_rules.unit_labels, `형법 제229조`), or its document where no section covers it. Without it a chunk that
is not the first of its section does not say which section it belongs to, so the model cannot name a relation's
source. {ontology} may stand in the system or the user text, {unit} and {text} in the user text only. {ontology} is `render_ontology`: the
classes, the relations with domain and range, and what is out of scope, from the ontology file. The reply is one JSON
object (`reply_schema`; the Gemini adapter enforces it, with the class and relation names as enums under `ontology`):

    {"entities": [{"name": str, "class": str}],
     "relations": [{"source": str, "relation": str, "target": str, "evidence": str}]}

What is kept from a reply is checked in code, whatever the adapter enforced; each refusal is counted by reason:
- `unparsable` (the reply is not that object; the whole reply), `empty_name`, `unknown_class`, `ambiguous_name`
  (one name given two classes in one reply: the first is kept);
- `unknown_relation`, `unknown_endpoint` (source or target is not an entity of the same reply), `domain_range`,
  `self_loop`, `evidence_not_in_text` (the evidence quote, spaces ignored, is not in the chunk: it would be a claim
  without a source unit).
Under `schema: open` the class and relation checks are skipped; the rest hold.

Keys: an entity's name is matched in full against its class's patterns (with the chunk's document and the short
names that document defines, graphrag_ko.graph_rules); a match gives the class's key (`제5조` in 주차장 조례 becomes
`가람시 주차장 조례 제5조`, the id the rules builder gives), any other name is its own key (spaces collapsed). A name that
ends in the class's `subparts` (`제5조제2항`) is first cut to the name without them, so a paragraph is its article; what
then links a node to itself is refused as `self_loop`. Under `schema: open` a name stays as the model wrote it.
Every node and edge gets the chunk as provenance; graphrag_ko.resolve merges afterwards.

Cache: out/cache/extract/<hh>/<hash>.json, the hash of the whole request: the messages as sent (so the prompt file,
the ontology rendering and the chunk text), provider, model, temperature, schema mode and `graph.build_id`. A cached
reply is reused with its call record. build.json `calls` lists every call whose reply the graph uses, cached or not,
plus this build's failed calls, so `cost.index_build_usd` is what extracting this graph cost; the record counts
`live_calls` and `cached_calls` apart. Every live call is also appended to out/cache/extract/calls.jsonl, the ledger
of what was paid (a pilot's calls, a failed build's calls).

A call the adapter refuses (UnusableReply: billed, no usable text) is recorded and not cached; a transient API error
is retried by the adapter. More failed units than `max_failed_units` (default 0) stops the build before build.json is
written; a rerun pays only for the failed units, the rest come from the cache.

The pilot (`--pilot N`) extracts from N chunks drawn with `--seed` from the chunks the index would hold and writes
out/pilot/<name>/ (never overwritten): summary.json (calls, tokens, cost from configs/pricing.yaml, accepted and
refused counts, schema conformance), units.jsonl (per chunk: its text, the kept entities and relations, the refusals:
the sheet for a hand check of precision) and calls.jsonl. Its replies go to the cache, so the full build does not pay
for them twice. labkit.env.setup() runs first.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from labkit.paths import project_root

from . import promptfile
from .graph_rules import _flat, document_key, key_of
from .graph_store import MAX_EVIDENCE
from .ontology import Ontology, compile_pattern
from .providers import get_provider, register_json_prompt
from .qagen import UnusableReply, call

EXTRACT_VERSION = 1
NODE = "graph.extract"
CACHE_DIR = Path("out") / "cache" / "extract"
PILOT_DIR = Path("out") / "pilot"
FIELDS = {"ontology": ("ontology", "text"), "open": ("text",)}
_SPACE = re.compile(r"\s+")


def render_ontology(o: Ontology) -> str:
    lines = ["Classes:"]
    lines += [f"- {c.name}: {c.description}" for c in o.classes.values()]
    lines.append("Relations (source class -> target class):")
    lines += [f"- {r.name} ({r.domain} -> {r.range}): {r.description}" for r in o.relations if r.rule != "contains"]
    lines.append("Out of scope (do not extract):")
    lines += [f"- {x}" for x in o.out_of_scope]
    return "\n".join(lines)


def reply_schema(o: Ontology, mode: str) -> dict:
    cls = {"type": "string"}
    rel = {"type": "string"}
    if mode == "ontology":
        cls = {"type": "string", "enum": sorted(o.classes)}
        rel = {"type": "string", "enum": sorted(r.name for r in o.relations if r.rule != "contains")}
    entity = {"type": "object", "properties": {"name": {"type": "string"}, "class": cls}, "required": ["name", "class"]}
    relation = {"type": "object", "properties": {"source": {"type": "string"}, "relation": rel,
                                                 "target": {"type": "string"}, "evidence": {"type": "string"}},
                "required": ["source", "relation", "target", "evidence"]}
    return {"type": "object", "properties": {"entities": {"type": "array", "items": entity},
                                             "relations": {"type": "array", "items": relation}},
            "required": ["entities", "relations"]}


def _no_space(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).split())


def canonical_key(o: Ontology, cls: str, name: str, doc_key: str, shorts: dict, flat_aliases: dict) -> str:
    oc = o.classes.get(cls)
    if oc and oc.subparts:
        tail = "|".join(f"(?:{compile_pattern(p, shorts).pattern})" for p in oc.subparts)
        name = re.sub(rf"(?:\s*(?:{tail}))+$", "", name) or name
    for p in (oc.patterns if oc else []):
        m = compile_pattern(p, shorts).fullmatch(name)
        if m:
            key = key_of(o, cls, m, doc_key, flat_aliases)
            if key:
                return key
    return flat_aliases.get(name, name)


def parse(text: str, chunk: dict, o: Ontology, mode: str, shorts: dict, flat_aliases: dict) -> tuple[list, list, Counter, dict]:
    """(nodes, edges, refusals by reason, counts proposed) from one reply for one chunk."""
    refused, proposed = Counter(), Counter()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, dict) or not isinstance(value.get("entities"), list) \
            or not isinstance(value.get("relations"), list):
        refused["unparsable"] += 1
        return [], [], refused, proposed
    unit = {"chunk_id": chunk["chunk_id"], "source": chunk["source"], "page": chunk["page"]}
    doc_key = document_key(chunk["source"])
    names: dict[str, str] = {}
    nodes = {}
    for e in value["entities"]:
        proposed["entities"] += 1
        name = _flat(str(e.get("name", ""))) if isinstance(e, dict) else ""
        cls = _flat(str(e.get("class", ""))) if isinstance(e, dict) else ""
        if not name or not cls:
            refused["empty_name"] += 1
            continue
        if mode == "ontology" and cls not in o.classes:
            refused["unknown_class"] += 1
            continue
        key = canonical_key(o, cls, name, doc_key, shorts, flat_aliases) if mode == "ontology" else flat_aliases.get(name, name)
        nid = f"{cls}:{key}"
        if name in names and names[name] != nid:
            refused["ambiguous_name"] += 1
            continue
        names[name] = nid
        nodes[nid] = {"id": nid, "class": cls, "name": nid.split(":", 1)[1], "provenance": [unit]}
    relations = {r.name: r for r in o.relations}
    content = _no_space(chunk["content"])
    edges = []
    for r in value["relations"]:
        proposed["relations"] += 1
        if not isinstance(r, dict):
            refused["unparsable"] += 1
            continue
        rel = _flat(str(r.get("relation", "")))
        source, target = names.get(_flat(str(r.get("source", "")))), names.get(_flat(str(r.get("target", ""))))
        evidence = _flat(str(r.get("evidence", "")))
        spec = relations.get(rel)
        if mode == "ontology" and (spec is None or spec.rule == "contains"):
            refused["unknown_relation"] += 1
        elif source is None or target is None:
            refused["unknown_endpoint"] += 1
        elif mode == "ontology" and (nodes[source]["class"] != spec.domain or nodes[target]["class"] != spec.range):
            refused["domain_range"] += 1
        elif source == target:
            refused["self_loop"] += 1
        elif not evidence or _no_space(evidence) not in content:
            refused["evidence_not_in_text"] += 1
        else:
            edges.append({"source": source, "target": target, "relation": rel, "provenance": [unit],
                          "evidence": [evidence]})
    return list(nodes.values()), edges, refused, proposed


class Extractor:
    def __init__(self, cfg: dict, ontology: Ontology, settings: dict, root: Path | None = None):
        self.root = root or project_root()
        self.o, self.settings = ontology, settings
        ex = settings["extract"]
        self.mode = ex["schema"]
        text = (self.root / ex["prompt"]).read_text(encoding="utf-8")
        self.needs_unit = "{unit}" in text.split("-->", 1)[-1]  # the header comment is not sent
        self.unit_labels: dict[str, str] = {}
        self.system, self.user = promptfile.load(self.root / ex["prompt"],
                                                 FIELDS[self.mode] + (("unit",) if self.needs_unit else ()))
        per_chunk = sorted(set(promptfile.PLACEHOLDER.findall(self.system)) & {"text", "unit"})
        if per_chunk:
            raise ValueError(f"{ex['prompt']}: {per_chunk} belong in the user text: the system text is one for every chunk")
        self.rendered = render_ontology(ontology)
        self.system = promptfile.fill(self.system, {"ontology": self.rendered})
        register_json_prompt(self.system, reply_schema(ontology, self.mode))
        self.complete = get_provider(ex["provider"], ex["model"])
        self.cache = self.root / CACHE_DIR
        self._ledger = threading.Lock()

    def messages(self, chunk: dict) -> list[dict]:
        values = {"text": chunk["content"], **({"ontology": self.rendered} if self.mode == "ontology" else {}),
                  **({"unit": self.unit_labels[chunk["chunk_id"]]} if self.needs_unit else {})}
        return [{"role": "system", "content": self.system}, {"role": "user", "content": promptfile.fill(self.user, values)}]

    def cache_key(self, messages: list[dict]) -> str:
        ex = self.settings["extract"]
        blob = json.dumps({"messages": messages, "provider": ex["provider"], "model": ex["model"],
                           "temperature": ex["temperature"], "schema": self.mode,
                           "build_id": self.settings["build_id"], "version": EXTRACT_VERSION},
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def one(self, chunk: dict) -> dict:
        """{"text" | "error", "calls": [records], "cached": bool} for one chunk."""
        messages = self.messages(chunk)
        key = self.cache_key(messages)
        path = self.cache / key[:2] / f"{key}.json"
        if path.is_file():
            hit = json.loads(path.read_text(encoding="utf-8"))
            return {"text": hit["text"], "calls": [hit["call"]], "cached": True}
        steps: dict = {"calls": []}
        try:
            text = call(self.complete, messages, NODE, steps, self.settings["extract"]["temperature"])
            out = {"text": text, "calls": steps["calls"], "cached": False}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"text": text, "call": steps["calls"][0], "chunk_id": chunk["chunk_id"]},
                                      ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except UnusableReply as e:
            out = {"error": f"UnusableReply: {e}", "calls": steps["calls"], "cached": False}
        with self._ledger:
            self.cache.mkdir(parents=True, exist_ok=True)
            with (self.cache / "calls.jsonl").open("a", encoding="utf-8", newline="\n") as f:
                for c in steps["calls"]:
                    f.write(json.dumps({**c, "chunk_id": chunk["chunk_id"], "cache_key": key,
                                        "error": out.get("error")}, ensure_ascii=False) + "\n")
        return out


def run(cfg: dict, ontology: Ontology, settings: dict, pages: list[dict], chunks: list[dict], workers: int = 4,
        root: Path | None = None, alias_maps: dict | None = None, all_chunks: list[dict] | None = None) -> dict:
    """Extract from `chunks`: {"nodes", "edges", "units" (per chunk), "calls", "stats"}. `all_chunks`: every chunk of
    `pages`, when `chunks` is a sample of them (the pilot): placing a chunk in its section needs its neighbors."""
    from .graph_rules import aliases as find_aliases, unit_labels

    extractor = Extractor(cfg, ontology, settings, root)
    if extractor.needs_unit:
        extractor.unit_labels = unit_labels(ontology, pages, all_chunks or chunks)
    maps = alias_maps if alias_maps is not None else find_aliases(ontology, pages, chunks)[0]
    with ThreadPoolExecutor(max(1, workers)) as pool:
        replies = list(pool.map(extractor.one, chunks))
    nodes: dict[str, dict] = {}
    edges: dict[tuple, dict] = {}
    refused, proposed, units, calls = Counter(), Counter(), [], []
    stats = Counter()
    for chunk, reply in zip(chunks, replies):
        calls += reply["calls"]
        stats["cached_calls" if reply["cached"] else "live_calls"] += len(reply["calls"])
        if "error" in reply:
            stats["failed_units"] += 1
            units.append({"chunk_id": chunk["chunk_id"], "error": reply["error"]})
            continue
        per_doc = maps.get(chunk["source"], {})
        shorts = {c: list(per) for c, per in per_doc.items()}
        flat_aliases = {s: f for per in per_doc.values() for s, f in per.items()}
        ns, es, r, p = parse(reply["text"], chunk, ontology, extractor.mode, shorts, flat_aliases)
        refused.update(r)
        proposed.update(p)
        units.append({"chunk_id": chunk["chunk_id"], "source": chunk["source"], "page": chunk["page"],
                      **({"unit": extractor.unit_labels[chunk["chunk_id"]]} if extractor.needs_unit else {}),
                      "content": chunk["content"], "entities": [n["id"] for n in ns],
                      "relations": [f"{e['source']} -{e['relation']}-> {e['target']} | {e['evidence'][0]}" for e in es],
                      "triples": [{"source": e["source"], "relation": e["relation"], "target": e["target"],
                                   "evidence": e["evidence"][:1]} for e in es],
                      "refused": dict(r)})
        for n in ns:
            kept = nodes.setdefault(n["id"], {**n, "provenance": []})
            if n["provenance"][0] not in kept["provenance"]:
                kept["provenance"].append(n["provenance"][0])
        for e in es:
            kept = edges.setdefault((e["source"], e["relation"], e["target"]), {**e, "provenance": [], "evidence": []})
            if e["provenance"][0] not in kept["provenance"]:
                kept["provenance"].append(e["provenance"][0])
            if e["evidence"][0] not in kept["evidence"] and len(kept["evidence"]) < MAX_EVIDENCE:
                kept["evidence"].append(e["evidence"][0])
    accepted = sum(len(u.get("relations", [])) for u in units)
    stats.update({"units": len(chunks), "entities_proposed": proposed["entities"],
                  "relations_proposed": proposed["relations"], "relations_kept": accepted})
    out_stats = {**dict(stats), "refused": dict(sorted(refused.items())),
                 "relation_conformance": round(accepted / proposed["relations"], 6) if proposed["relations"] else None}
    return {"nodes": [nodes[k] for k in sorted(nodes)], "edges": [edges[k] for k in sorted(edges)], "units": units,
            "calls": calls, "stats": out_stats}


def pilot(cfg: dict, n: int, seed: int, name: str, workers: int = 4, pricing: str | None = None,
          root: Path | None = None) -> Path:
    from labkit.cost import load_prices, totals
    from labkit.paths import check_experiment_name

    from . import graph_store, index
    from .chunking import chunk_stats
    from .graph_rules import aliases as find_aliases
    from .ontology import load

    root = root or project_root()
    check_experiment_name(name)
    out = root / PILOT_DIR / name
    if out.exists():
        raise FileExistsError(f"{out} exists; a pilot is never overwritten: choose another --name")
    settings = graph_store.graph_settings(cfg)
    if settings["builder"] != "extract":
        raise ValueError("a pilot is for graph.builder `extract`")
    ontology = load(settings["ontology"], root)
    model = settings["extract"]["model"]
    pricing_path = root / (pricing or "configs/pricing.yaml")
    prices = load_prices(pricing_path) if pricing_path.exists() else {}
    if settings["extract"]["provider"] != "fake" and model not in prices:
        raise ValueError(f"no price for {model!r} in {pricing_path}: add it before any call is made")
    pages, _ = index.kept_pages(cfg, root)
    chunks, _ = chunk_stats(pages, cfg["chunking"]["max_chars"])
    if not 1 <= n <= len(chunks):
        raise ValueError(f"--pilot must be 1..{len(chunks)} (the chunks), got {n}")
    picked = sorted(random.Random(seed).sample(range(len(chunks)), n))
    maps = find_aliases(ontology, pages, chunks)[0]  # short names are defined anywhere in a document, not only in the sample
    result = run(cfg, ontology, settings, pages, [chunks[i] for i in picked], workers, root, alias_maps=maps,
                 all_chunks=chunks)
    out.mkdir(parents=True)
    for file, rows in (("units.jsonl", result["units"]), ("calls.jsonl", result["calls"])):
        with (out / file).open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"name": name, "config": cfg.get("config_file"), "seed": seed, "units": n, "of_chunks": len(chunks),
               "model": model, "schema": settings["extract"]["schema"], "ontology": settings["ontology"],
               "ontology_sha256": ontology.sha256, "prompt": settings["extract"]["prompt"], **result["stats"],
               "nodes": len(result["nodes"]), "edges": len(result["edges"]),
               "cost": totals(result["calls"], prices) if model in prices else None}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main(argv: list[str]) -> int:
    from labkit.config import load_config
    from labkit.env import setup

    setup()
    parser = argparse.ArgumentParser(prog="python -m graphrag_ko.graph_extract")
    parser.add_argument("--config", required=True)
    parser.add_argument("--pilot", type=int, required=True, help="number of chunks to extract from")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--name", required=True, help="out/pilot/<name>/")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pricing", default=None, help="default: configs/pricing.yaml")
    args = parser.parse_args(argv)
    out = pilot(load_config(args.config), args.pilot, args.seed, args.name, args.workers, args.pricing)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    cost = s["cost"]
    print(f"pilot {out}: {s['units']} of {s['of_chunks']} chunks, {s.get('live_calls', 0)} calls "
          f"({s.get('cached_calls', 0)} from the cache), {s.get('failed_units', 0)} failed; "
          f"{s['relations_kept']} of {s['relations_proposed']} relations kept, refused {s['refused']}; "
          f"cost {'n/a' if cost is None else round(cost['usd'], 4)} USD")
    print(f"hand-check: python -m graphrag_ko.graph_audit draw --pilot {args.name} --seed {args.seed} "
          f"--out golden/graph_audit_{args.name}.jsonl, label it, then `graph_audit score`")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
