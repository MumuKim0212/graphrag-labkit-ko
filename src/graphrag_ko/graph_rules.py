"""A graph from the ontology's patterns, with no model: containment, cross-references, defined terms and short names
(docs/ONTOLOGY.md card A). Everything domain-specific is in the ontology file (graphrag_ko.ontology); this code knows
spans, mentions and relations, not laws or articles.

Text: each source file is one document, its pages joined in page order (a span such as an article may run onto the
next page). Patterns run on the page text with its line breaks (section headers are anchored with `^`). Every match
is mapped back to the chunk it starts in: chunks are the page's text with whitespace changed only
(graphrag_ko.chunking), so the n-th non-space character of a page lies in exactly one chunk. A different chunker that
drops or adds characters is refused (the counts differ) instead of placing matches in the wrong chunk.

Per document, in two passes:
1. Aliases (`aliases` of the ontology): short name -> full name, valid in that document. Gazetteer names: the keys of
   every match of a `gazetteer: true` class, over all documents.
2. a. Spans: the document (the document class, named by the file name without its extension), and per span class
      every header match; a span runs to the next header of its class or the end of the document.
   b. Mentions: every pattern match of every class. Matches of one class that overlap keep the longest; a match that
      overlaps a header of its own class is that header, not a mention. Then gazetteer names as plain text, dropped
      where they overlap any pattern mention (`장애인` inside `「장애인복지법」`).
      A class with `more` splits a kept match into its items (a list after one document name); one with `through` adds
      the spans between the two ends of a range.
   c. Relations: `contains` from each span to the innermost span of the domain class around its header; `pattern`
      where a relation regex matches and its `target` group covers a mention of the range class (the longest one, or
      each with `targets: all`);
      `mention` for every other mention of the range class. The source is the innermost span of the domain class
      around the match. A node is never linked to itself.

Keys: the class's `key` template filled from the match's groups (`x__2` fills `x`), whitespace collapsed, a short name
replaced by its full name, `{doc}` the document's own key when the match has no `doc` group. A match whose template
needs a group that did not take part is skipped and counted (`incomplete`).

Nodes: span and document nodes have the chunks their span overlaps as provenance; other nodes the chunks of their
pattern mentions (not their gazetteer uses, which are edges). A node of a span class or the document class that was
only mentioned, never found as a span (a law outside the corpus, an article that was not extracted), gets
`"defined": false`; graphrag_ko.graph_validate lists them. Edges carry the chunk of the target mention (of the child's
header for `contains`) and the matched text as `evidence`.

Output is sorted (nodes by id, edges by source, relation, target; provenance in chunk order), so two builds from the
same inputs write the same files.
"""

import bisect
import re
from collections import defaultdict
from dataclasses import dataclass

from .graph_store import MAX_EVIDENCE
from .ontology import Ontology, compile_pattern, group_field

RULES_VERSION = 1
EVIDENCE_CHARS = 200
_EXTENSION = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,4}$")
_SPACE = re.compile(r"\s+")


def document_key(file: str) -> str:
    """The file name without an extension (`.pdf`, `.txt`); a dotted name such as `규칙 2026.1.1` keeps its dots."""
    name = file.replace("\\", "/").rsplit("/", 1)[-1]
    return _EXTENSION.sub("", name).strip()


def _flat(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


class ChunkMap:
    """Where a character of a page lies: (file, page, offset) -> the chunk record."""

    def __init__(self, pages: list[dict], chunks: list[dict]):
        self.order = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        by_page = defaultdict(list)
        for c in chunks:
            by_page[(c["source"], c["page"])].append(c)
        self.pages = {}
        for page in pages:
            text = page["text"]
            prefix = [0]
            for ch in text:
                prefix.append(prefix[-1] + (not ch.isspace()))
            mine = by_page.get((page["file"], page["page"]), [])
            ends, total = [], 0
            for c in mine:
                total += sum(1 for ch in c["content"] if not ch.isspace())
                ends.append(total)
            if mine and total != prefix[-1]:
                raise ValueError(f"{page['file']} p.{page['page']}: the chunks hold {total} non-space characters, the "
                                 f"page {prefix[-1]}; graph_rules needs a chunker that changes whitespace only")
            self.pages[(page["file"], page["page"])] = (prefix, ends, mine)

    def at(self, file: str, page: int, offset: int) -> dict | None:
        prefix, ends, mine = self.pages[(file, page)]
        if not mine:
            return None
        n = prefix[min(offset, len(prefix) - 1)]
        return mine[min(bisect.bisect_right(ends, n), len(mine) - 1)]


@dataclass
class Document:
    file: str
    key: str
    text: str
    starts: list[int]  # offset of each page in `text`
    pages: list[int]   # page numbers, same order

    def locate(self, pos: int) -> tuple[int, int]:
        i = bisect.bisect_right(self.starts, pos) - 1
        return self.pages[i], pos - self.starts[i]


def documents(pages: list[dict]) -> list[Document]:
    by_file = defaultdict(list)
    for p in pages:
        by_file[p["file"]].append(p)
    out = []
    for file in sorted(by_file):
        ps = sorted(by_file[file], key=lambda p: p["page"])
        starts, text = [], ""
        for p in ps:
            if starts:
                text += "\n"
            starts.append(len(text))
            text += p["text"]
        out.append(Document(file=file, key=document_key(file), text=text, starts=starts, pages=[p["page"] for p in ps]))
    return out


@dataclass
class Span:
    cls: str
    key: str
    start: int
    end: int
    header_end: int
    header: str


@dataclass
class Mention:
    cls: str
    key: str
    start: int
    end: int
    text: str
    gazetteer: bool = False
    doc: str = ""  # the key of the document the mention names
    match: re.Match | None = None


class _Builder:
    def __init__(self, ontology: Ontology, pages: list[dict], chunks: list[dict]):
        self.o = ontology
        self.chunks = ChunkMap(pages, chunks)
        self.ids = [c["chunk_id"] for c in chunks]
        self.meta = {c["chunk_id"]: (c["source"], c["page"]) for c in chunks}
        self.docs = documents(pages)
        self.mention_units: dict[str, dict[str, dict]] = defaultdict(dict)
        self.nodes: dict[str, dict] = {}
        self.node_units: dict[str, dict[str, dict]] = defaultdict(dict)
        self.spans_found: set[str] = set()
        self.edges: dict[tuple, dict] = {}
        self.aliases: list[dict] = []
        self.stats = defaultdict(int)

    # --- helpers ------------------------------------------------------------------------------------------------
    def unit(self, doc: Document, pos: int) -> dict | None:
        page, offset = doc.locate(pos)
        chunk = self.chunks.at(doc.file, page, offset)
        return None if chunk is None else {"chunk_id": chunk["chunk_id"], "source": chunk["source"], "page": chunk["page"]}

    def span_units(self, doc: Document, start: int, end: int) -> list[dict]:
        text = doc.text[start:end]
        last = start + len(text.rstrip()) - 1
        first = start + (len(text) - len(text.lstrip()))
        if last < first:
            return []
        units = {}
        for page_i, page_start in enumerate(doc.starts):
            page_end = doc.starts[page_i + 1] - 1 if page_i + 1 < len(doc.starts) else len(doc.text)
            lo, hi = max(first, page_start), min(last, page_end - 1)
            if lo > hi:
                continue
            a, b = self.unit(doc, lo), self.unit(doc, hi)
            if a is None:
                continue
            for cid in self.ids[self.chunks.order[a["chunk_id"]]: self.chunks.order[b["chunk_id"]] + 1]:
                units[cid] = {"chunk_id": cid, "source": self.meta[cid][0], "page": self.meta[cid][1]}
        return list(units.values())

    def key(self, cls: str, match: re.Match, doc: Document, alias_map: dict[str, str]) -> str | None:
        key = key_of(self.o, cls, match, doc.key, alias_map)
        if key is None:
            self.stats["incomplete"] += 1
        return key

    def node(self, cls: str, key: str) -> str:
        nid = f"{cls}:{key}"
        if nid not in self.nodes:
            self.nodes[nid] = {"id": nid, "class": cls, "name": key}
        return nid

    def add_units(self, nid: str, units: list[dict]) -> None:
        for u in units:
            self.node_units[nid][u["chunk_id"]] = u

    def edge(self, source: str, relation: str, target: str, unit: dict | None, evidence: str) -> None:
        if source == target or unit is None:
            self.stats["self_edges" if source == target else "unplaced_edges"] += 1
            return
        e = self.edges.setdefault((source, relation, target), {"source": source, "target": target, "relation": relation,
                                                               "provenance": {}, "evidence": []})
        e["provenance"][unit["chunk_id"]] = unit
        evidence = _flat(evidence)[:EVIDENCE_CHARS]
        if evidence not in e["evidence"] and len(e["evidence"]) < MAX_EVIDENCE:
            e["evidence"].append(evidence)

    # --- pass 1 -------------------------------------------------------------------------------------------------
    def alias_maps(self) -> dict[str, dict[str, dict[str, str]]]:
        """{doc file: {class: {short: full}}}, and the alias records."""
        maps = {}
        for doc in self.docs:
            per_class: dict[str, dict[str, str]] = defaultdict(dict)
            for alias in (a for a in self.o.aliases if a.pattern):
                for m in compile_pattern(alias.pattern).finditer(doc.text):
                    short, full = _flat(m.group("short")), _flat(m.group("full"))
                    if not short or not full or short == full:
                        continue
                    unit = self.unit(doc, m.start())
                    known = per_class[alias.cls].get(short)
                    if known and known != full:
                        self.stats["alias_conflicts"] += 1
                        continue
                    per_class[alias.cls][short] = full
                    if unit and not known:
                        self.aliases.append({"class": alias.cls, "short": short, "full": full, "source": doc.file,
                                             "provenance": [unit], "evidence": _flat(m.group(0))[:EVIDENCE_CHARS]})
            for alias in (a for a in self.o.aliases if a.document == doc.key):
                per_class[alias.cls].setdefault(alias.short, alias.full)
            maps[doc.file] = per_class
        unknown = {a.document for a in self.o.aliases if a.document} - {d.key for d in self.docs}
        if unknown:
            raise ValueError(f"aliases name documents the corpus does not have: {sorted(unknown)}")
        return maps

    def gazetteer_names(self, maps) -> dict[str, set[str]]:
        names = defaultdict(set)
        for doc in self.docs:
            flat_aliases = {s: f for per in maps[doc.file].values() for s, f in per.items()}
            shorts = {c: list(per) for c, per in maps[doc.file].items()}
            for cls in (c for c in self.o.classes.values() if c.gazetteer):
                for p in cls.patterns:
                    for m in compile_pattern(p, shorts).finditer(doc.text):
                        key = self.key(cls.name, m, doc, flat_aliases)
                        if key:
                            names[cls.name].add(key)
        return names

    # --- pass 2 -------------------------------------------------------------------------------------------------
    def spans(self, doc: Document, shorts, flat_aliases) -> list[Span]:
        out = [Span(self.o.document_class, doc.key, 0, len(doc.text), 0, "")]
        for cls in (c for c in self.o.classes.values() if c.is_span):
            headers = {}
            for p in cls.sections:
                for m in compile_pattern(p, shorts, multiline=True).finditer(doc.text):
                    key = self.key(cls.name, m, doc, flat_aliases)
                    if key and m.start() not in headers:
                        headers[m.start()] = (m.end(), key, m.group(0))
            starts = sorted(headers)
            for i, s in enumerate(starts):
                end = starts[i + 1] if i + 1 < len(starts) else len(doc.text)
                out.append(Span(cls.name, headers[s][1], s, end, headers[s][0], headers[s][2]))
        return out

    def items(self, cls, m: Mention, text: str, flat_aliases) -> list[Mention]:
        """The items of a list that one match covers (`more`); the first keeps the match's own key."""
        first = max(m.match.end(g) for g in m.match.groupdict() if group_field(g) in cls.key_fields())
        out = [Mention(m.cls, m.key, m.start, first, text[m.start:first], doc=m.doc)]
        for x in compile_pattern(cls.more).finditer(text, first, m.end):
            key = key_of(self.o, cls.name, x, m.doc, flat_aliases)
            if key:
                out.append(Mention(m.cls, key, x.start(), x.end(), x.group(0), doc=m.doc))
        return out

    def between(self, cls, found: list[Mention], text: str, order: dict) -> list[Mention]:
        """The spans between the two ends of each range (`through`), as mentions that cover the whole range."""
        out, through = [], compile_pattern(cls.through)
        mine = sorted((m for m in found if m.cls == cls.name), key=lambda m: m.start)
        for a, b in zip(mine, mine[1:]):
            places = order.get((cls.name, b.doc), {})
            if a.doc == b.doc and a.key in places and b.key in places and through.fullmatch(text, a.end, b.start):
                keys = list(places)[places[a.key] + 1: places[b.key]]
                out += [Mention(cls.name, k, a.start, b.end, text[a.start:b.end], doc=a.doc) for k in keys]
        return out

    def mentions(self, doc: Document, spans: list[Span], shorts, flat_aliases, gazetteer, order) -> list[Mention]:
        """Overlaps are checked against coverage masks of the document (one byte per character), not pairwise."""
        found: list[Mention] = []
        any_mention = bytearray(len(doc.text))
        for cls in self.o.classes.values():
            headers = bytearray(len(doc.text))
            for s in spans:
                if s.cls == cls.name:
                    headers[s.start:s.header_end] = b"\x01" * (s.header_end - s.start)
            candidates = []
            for p in cls.patterns:
                for m in compile_pattern(p, shorts).finditer(doc.text):
                    if m.end() == m.start() or any(headers[m.start():m.end()]):
                        continue
                    key = self.key(cls.name, m, doc, flat_aliases)
                    if key:
                        candidates.append(Mention(cls.name, key, m.start(), m.end(), m.group(0),
                                                  doc=named_document(m, doc.key, flat_aliases), match=m))
            kept = bytearray(len(doc.text))
            for c in sorted(candidates, key=lambda c: (-(c.end - c.start), c.start)):
                if not any(kept[c.start:c.end]):
                    kept[c.start:c.end] = b"\x01" * (c.end - c.start)
                    any_mention[c.start:c.end] = b"\x01" * (c.end - c.start)
                    found += self.items(cls, c, doc.text, flat_aliases) if cls.more else [c]
            if cls.through:
                found += self.between(cls, found, doc.text, order)
        for cls_name, names in gazetteer.items():
            if not names:
                continue
            regex = re.compile("|".join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n))))
            for m in regex.finditer(doc.text):  # finditer never overlaps itself, longest name first
                if not any(any_mention[m.start():m.end()]):
                    any_mention[m.start():m.end()] = b"\x01" * (m.end() - m.start())  # nor under another gazetteer
                    found.append(Mention(cls_name, m.group(0), m.start(), m.end(), m.group(0), gazetteer=True))
        return sorted(found, key=lambda m: (m.start, m.end, m.cls))

    @staticmethod
    def around(spans: list[Span], cls: str, pos: int, exclude: Span | None = None) -> Span | None:
        inside = [s for s in spans if s.cls == cls and s.start <= pos < s.end and s is not exclude]
        return max(inside, key=lambda s: (s.start, -(s.end - s.start)), default=None)

    def document(self, doc: Document, maps, gazetteer, spans: list[Span], order) -> None:
        shorts = {c: list(per) for c, per in maps[doc.file].items()}
        flat_aliases = {s: f for per in maps[doc.file].values() for s, f in per.items()}
        span_node = {}
        for s in spans:
            nid = self.node(s.cls, s.key)
            span_node[id(s)] = nid
            self.spans_found.add(nid)
            self.add_units(nid, self.span_units(doc, s.start, s.end))
            self.stats["spans"] += 1
        mentions = self.mentions(doc, spans, shorts, flat_aliases, gazetteer, order)
        self.stats["mentions"] += len(mentions)
        for m in mentions:
            nid = self.node(m.cls, m.key)
            unit = self.unit(doc, m.start)
            if unit is None:
                self.stats["unplaced_mentions"] += 1
            elif not m.gazetteer:
                self.mention_units[nid][unit["chunk_id"]] = unit

        used: set[tuple] = set()
        for r in (r for r in self.o.relations if r.rule == "contains"):
            for child in (s for s in spans if s.cls == r.range):
                parent = self.around(spans, r.domain, child.start, exclude=child)
                if parent:
                    self.edge(span_node[id(parent)], r.name, span_node[id(child)], self.unit(doc, child.start), child.header)
        for r in (r for r in self.o.relations if r.rule == "pattern"):
            for p in r.patterns:
                for m in compile_pattern(p, shorts).finditer(doc.text):
                    ts, te = m.span("target")
                    inside = [x for x in mentions if x.cls == r.range and ts <= x.start and x.end <= te]
                    source = self.around(spans, r.domain, m.start())
                    if not inside or source is None:
                        self.stats["pattern_matches_without_target"] += 1
                        continue
                    if r.targets == "longest":
                        inside = [max(inside, key=lambda x: (x.end - x.start, -x.start))]
                    for target in inside:
                        used.add((r.domain, r.range, target.start, target.end))
                        self.edge(span_node[id(source)], r.name, self.node(target.cls, target.key),
                                  self.unit(doc, target.start), m.group(0))
        for r in (r for r in self.o.relations if r.rule == "mention"):
            for m in (x for x in mentions if x.cls == r.range and (r.domain, r.range, x.start, x.end) not in used):
                source = self.around(spans, r.domain, m.start)
                if source:
                    self.edge(span_node[id(source)], r.name, self.node(m.cls, m.key), self.unit(doc, m.start), m.text)

    def build(self) -> tuple[list[dict], list[dict], list[dict], dict]:
        maps = self.alias_maps()
        gazetteer = self.gazetteer_names(maps)
        spans, order = {}, defaultdict(dict)
        for doc in self.docs:
            shorts = {c: list(per) for c, per in maps[doc.file].items()}
            spans[doc.file] = self.spans(doc, shorts, {s: f for per in maps[doc.file].values() for s, f in per.items()})
            for s in spans[doc.file][1:]:  # [0] is the document
                order[(s.cls, doc.key)].setdefault(s.key, len(order[(s.cls, doc.key)]))
        for doc in self.docs:
            self.document(doc, maps, gazetteer, spans[doc.file], order)
        span_classes = {n for n, c in self.o.classes.items() if c.is_span} | {self.o.document_class}
        order = self.chunks.order
        nodes = []
        for nid in sorted(self.nodes):
            node = dict(self.nodes[nid])
            units = self.node_units[nid] if nid in self.spans_found else self.mention_units[nid]
            node["provenance"] = sorted(units.values(), key=lambda u: order[u["chunk_id"]])
            if node["class"] in span_classes:
                node["defined"] = nid in self.spans_found
            nodes.append(node)
        edges = []
        for k in sorted(self.edges):
            e = dict(self.edges[k])
            e["provenance"] = sorted(e["provenance"].values(), key=lambda u: order[u["chunk_id"]])
            edges.append(e)
        aliases = sorted(self.aliases, key=lambda a: (a["source"], a["class"], a["short"]))
        return nodes, edges, aliases, dict(self.stats)


def named_document(match: re.Match, doc_key: str, alias_map: dict[str, str]) -> str:
    """The document a match names in a `doc` group, else the one it stands in."""
    for group, value in match.groupdict().items():
        if value is not None and group_field(group) == "doc":
            return alias_map.get(_flat(value), _flat(value))
    return doc_key


def key_of(ontology: Ontology, cls: str, match: re.Match, doc_key: str, alias_map: dict[str, str]) -> str | None:
    """The class's key template filled from a match (None: a field it needs did not take part)."""
    fields: dict[str, str] = {}
    for group, value in match.groupdict().items():
        if value is not None and group_field(group) not in fields:
            value = _flat(value)
            fields[group_field(group)] = alias_map.get(value, value)
    fields.setdefault("doc", doc_key)
    try:
        return _flat(ontology.classes[cls].key.format(**fields))
    except KeyError:
        return None


def aliases(ontology: Ontology, pages: list[dict], chunks: list[dict]) -> tuple[dict, list[dict]]:
    """({document file: {class: {short: full}}}, the alias records): the aliases pass alone, for other builders."""
    builder = _Builder(ontology, pages, chunks)
    maps = builder.alias_maps()
    return maps, builder.aliases


def unit_labels(ontology: Ontology, pages: list[dict], chunks: list[dict]) -> dict[str, str]:
    """{chunk_id: the spans the chunk lies in} (`형법 제229조`; several are joined with `, ` in text order), or the
    document's key where no span covers it: what a reader of the chunk alone cannot see."""
    builder = _Builder(ontology, pages, chunks)
    maps = builder.alias_maps()
    labels: dict[str, list[str]] = defaultdict(list)
    for doc in builder.docs:
        shorts = {c: list(per) for c, per in maps[doc.file].items()}
        flat_aliases = {s: f for per in maps[doc.file].values() for s, f in per.items()}
        for s in builder.spans(doc, shorts, flat_aliases)[1:]:  # [0] is the document
            for u in builder.span_units(doc, s.start, s.end):
                if s.key not in labels[u["chunk_id"]]:
                    labels[u["chunk_id"]].append(s.key)
    return {c["chunk_id"]: ", ".join(labels[c["chunk_id"]]) or document_key(c["source"]) for c in chunks}


def build(ontology: Ontology, pages: list[dict], chunks: list[dict]) -> tuple[list[dict], list[dict], list[dict], dict]:
    """(nodes, edges, aliases, stats) for these pages and their chunks."""
    return _Builder(ontology, pages, chunks).build()
