"""Load and check an ontology file (`ontology/<version>.yaml`, docs/ONTOLOGY.md section 2). No model, no corpus.

The domain lives in this file, not in code: graphrag_ko.graph_rules reads only what is below. Shape:

    version: v1
    description: what the ontology is for
    out_of_scope: [what it deliberately does not model, ...]
    document_class: Law            # every source file is a node of this class, named by its file name (no extension)
    classes:
      - name: Law
        description: ...
        patterns: ['「(?P<name>[^」]+)」']            # mentions in the text
      - name: Article
        description: ...
        sections: ['^제(?P<num>\\d+조(?:의\\d+)?)\\(']   # headers: each opens a span of this class (MULTILINE)
        patterns: ['(?:「(?P<doc__1>[^」]+)」\\s*)?제(?P<num>\\d+조(?:의\\d+)?)']
        key: '{doc} 제{num}'
        subparts: ['제\\d+[항호]']                     # 제3조제2항 in a model's reply is 제3조
      - name: Term
        description: ...
        patterns: ['"(?P<name>[^"]+)"(?:이)?란']
        gazetteer: true                               # later plain occurrences of a found name are mentions too
    relations:
      - {name: contains, domain: Law, range: Article, description: ..., rule: contains}
      - {name: refers_to, domain: Article, range: Article, description: ...}           # rule: mention (default)
      - {name: defines, domain: Article, range: Term, description: ..., patterns: ['(?P<target>"[^"]+"(?:이)?란)']}
    aliases:
      - {class: Law, pattern: '「(?P<full>[^」]+)」\\s*\\(이하\\s*"(?P<short>[^"]+)"(?:이)?라\\s*한다\\)'}

Classes:
- `name` (a word: letters, digits, `_`), `description` (required), `patterns` (mention regexes), `sections` (header
  regexes; a class with sections is a *span class*), `key` (default `{name}`), `gazetteer` (default false; needs
  key `{name}`), `subparts` (regexes, default none).
- `subparts` name the parts inside one node of the class (paragraphs of an article) that the ontology does not model.
  A model's name that ends in them is the node without them (graphrag_ko.graph_extract, schema `ontology`); mention
  patterns do not need it, since they end before the part.
- `key` is a template over the regex groups. A group named `x__1`, `x__2` fills `x` (Python allows a group name
  once per regex, so alternatives use suffixes). `{doc}` is the key of the document the match is in, unless the
  match has a `doc` group; every other field must be a group of every pattern and section of the class.
- A node id is `<class>:<key>`. The document class's key must be `{name}`, so a mention of a document and the
  document itself are one node.
- `{{alias:Class}}` in any pattern stands for the short names defined for `Class` (by `aliases`) in the same document,
  longest first (it matches nothing where none is defined).

Relations: `name`, `domain`, `range` (class names), `description`, and how it is recognized (`rule`):
- `contains`: a span of `range` lies inside a span of `domain` (the document is the outermost span);
- `mention` (default without `patterns`): a mention of `range` inside a span of `domain`;
- `pattern` (default with `patterns`): a regex with a group `target` matches inside a span of `domain` and the
  group covers a mention of `range`. A mention used by a pattern relation is not also counted by a `mention`
  relation with the same domain and range (a definition is not also a use).
- `max_targets` (optional): at most this many targets per source node; graphrag_ko.graph_validate reports more.

Aliases: `class` and `pattern` with groups `full` and `short`; the short name stands for the full one in the
document where it is defined (`(이하 "주차장조례"라 한다)`). Group values everywhere pass through this map.

`load()` refuses a file that breaks any of this, naming the place; it never guesses.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

NAME = re.compile(r"^\w+$")
FIELD = re.compile(r"\{(\w+)\}")
ALIAS_REF = re.compile(r"\{\{alias:(\w+)\}\}")
RULES = ("contains", "mention", "pattern")


class OntologyError(ValueError):
    pass


@dataclass
class OntClass:
    name: str
    description: str
    patterns: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    key: str = "{name}"
    gazetteer: bool = False
    subparts: list[str] = field(default_factory=list)

    @property
    def is_span(self) -> bool:
        return bool(self.sections)

    def key_fields(self) -> list[str]:
        return FIELD.findall(self.key)


@dataclass
class Relation:
    name: str
    domain: str
    range: str
    description: str
    rule: str
    patterns: list[str] = field(default_factory=list)
    max_targets: int | None = None


@dataclass
class Alias:
    cls: str
    pattern: str


@dataclass
class Ontology:
    path: str
    sha256: str
    version: str
    description: str
    out_of_scope: list[str]
    document_class: str
    classes: dict[str, OntClass]
    relations: list[Relation]
    aliases: list[Alias]

    def relation(self, name: str) -> Relation | None:
        return next((r for r in self.relations if r.name == name), None)


def group_field(group: str) -> str:
    """`doc__2` -> `doc`: alternatives of one field in one regex."""
    return group.split("__", 1)[0]


def expand(pattern: str, aliases: dict[str, list[str]]) -> str:
    """The regex with each `{{alias:Class}}` replaced by the short names of that class (longest first)."""
    def one(m: re.Match) -> str:
        names = sorted(aliases.get(m.group(1), []), key=lambda n: (-len(n), n))
        return "(?:" + "|".join(re.escape(n) for n in names) + ")" if names else "(?!)"
    return ALIAS_REF.sub(one, pattern)


def compile_pattern(pattern: str, aliases: dict[str, list[str]] | None = None, multiline: bool = False) -> re.Pattern:
    return re.compile(expand(pattern, aliases or {}), re.MULTILINE if multiline else 0)


def _text(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OntologyError(f"{where} must be non-empty text")
    return value.strip()


def _texts(value, where: str, required: bool = False) -> list[str]:
    if value is None and not required:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value) or (required and not value):
        raise OntologyError(f"{where} must be a {'non-empty ' if required else ''}list of non-empty texts")
    return list(value)


def _check_regex(pattern: str, where: str, classes: set[str]) -> re.Pattern:
    for ref in ALIAS_REF.findall(pattern):
        if ref not in classes:
            raise OntologyError(f"{where}: {{{{alias:{ref}}}}} names no class")
    try:
        return compile_pattern(pattern)
    except re.error as e:
        raise OntologyError(f"{where}: not a regular expression ({e}): {pattern!r}") from None


def _fields(regex: re.Pattern) -> set[str]:
    return {group_field(g) for g in regex.groupindex}


def _name(value, where: str) -> str:
    value = _text(value, where)
    if not NAME.match(value):
        raise OntologyError(f"{where} must be one word (letters, digits, _), got {value!r}")
    return value


def _load_class(raw, i: int, class_names: set[str]) -> OntClass:
    where = f"classes[{i}]"
    if not isinstance(raw, dict):
        raise OntologyError(f"{where} must be a mapping")
    unknown = set(raw) - {"name", "description", "patterns", "sections", "key", "gazetteer", "subparts"}
    if unknown:
        raise OntologyError(f"{where}: unknown keys {sorted(unknown)}")
    c = OntClass(name=_name(raw.get("name"), f"{where}.name"), description=_text(raw.get("description"), f"{where}.description"),
                 patterns=_texts(raw.get("patterns"), f"{where}.patterns"), sections=_texts(raw.get("sections"), f"{where}.sections"),
                 key=_text(raw.get("key", "{name}"), f"{where}.key"), gazetteer=raw.get("gazetteer", False),
                 subparts=_texts(raw.get("subparts"), f"{where}.subparts"))
    if not isinstance(c.gazetteer, bool):
        raise OntologyError(f"{where}.gazetteer must be true or false")
    if c.gazetteer and (c.key != "{name}" or not c.patterns):
        raise OntologyError(f"{where} ({c.name}): a gazetteer class needs `patterns` and key '{{name}}' (its names are "
                            "looked up as plain text)")
    if not c.patterns and not c.sections:
        raise OntologyError(f"{where} ({c.name}): give `patterns`, `sections` or both, or nothing can find it")
    for j, p in enumerate(c.subparts):
        if _check_regex(p, f"{where}.subparts[{j}]", class_names).fullmatch(""):
            raise OntologyError(f"{where}.subparts[{j}] matches an empty text: {p!r}")
    needed = set(c.key_fields()) - {"doc"}
    if not c.key_fields():
        raise OntologyError(f"{where}.key {c.key!r} uses no {{field}}")
    for kind in ("patterns", "sections"):
        for j, p in enumerate(getattr(c, kind)):
            missing = needed - _fields(_check_regex(p, f"{where}.{kind}[{j}]", class_names))
            if missing:
                raise OntologyError(f"{where}.{kind}[{j}] has no group for key field(s) {sorted(missing)} of {c.key!r}")
    return c


def _load_relation(raw, i: int, classes: dict[str, OntClass], document_class: str) -> Relation:
    where = f"relations[{i}]"
    if not isinstance(raw, dict):
        raise OntologyError(f"{where} must be a mapping")
    unknown = set(raw) - {"name", "domain", "range", "description", "rule", "patterns", "max_targets"}
    if unknown:
        raise OntologyError(f"{where}: unknown keys {sorted(unknown)}")
    patterns = _texts(raw.get("patterns"), f"{where}.patterns")
    r = Relation(name=_name(raw.get("name"), f"{where}.name"), domain=_text(raw.get("domain"), f"{where}.domain"),
                 range=_text(raw.get("range"), f"{where}.range"),
                 description=_text(raw.get("description"), f"{where}.description"),
                 rule=raw.get("rule", "pattern" if patterns else "mention"), patterns=patterns,
                 max_targets=raw.get("max_targets"))
    for end in ("domain", "range"):
        if getattr(r, end) not in classes:
            raise OntologyError(f"{where} ({r.name}).{end} {getattr(r, end)!r} is not a class")
    if r.rule not in RULES:
        raise OntologyError(f"{where} ({r.name}).rule must be one of {RULES}, got {r.rule!r}")
    if (r.rule == "pattern") != bool(patterns):
        raise OntologyError(f"{where} ({r.name}): rule `pattern` needs `patterns`, and only it may have them")
    spans = {n for n, c in classes.items() if c.is_span} | {document_class}
    if r.domain not in spans:
        raise OntologyError(f"{where} ({r.name}).domain {r.domain!r} has no text of its own: it must be the document "
                            f"class or a class with `sections` ({sorted(spans)})")
    if r.rule == "contains" and not classes[r.range].is_span:
        raise OntologyError(f"{where} ({r.name}): `contains` needs a range with `sections`, {r.range!r} has none")
    if r.rule != "contains" and not (classes[r.range].patterns or classes[r.range].gazetteer):
        raise OntologyError(f"{where} ({r.name}): range {r.range!r} has no `patterns`, so it is never mentioned")
    for j, p in enumerate(patterns):
        if "target" not in _check_regex(p, f"{where}.patterns[{j}]", set(classes)).groupindex:
            raise OntologyError(f"{where}.patterns[{j}] needs a group named `target`")
    if r.max_targets is not None and (isinstance(r.max_targets, bool) or not isinstance(r.max_targets, int)
                                      or r.max_targets < 1):
        raise OntologyError(f"{where} ({r.name}).max_targets must be a whole number of at least 1")
    return r


def load(path: str | Path, root: Path | None = None) -> Ontology:
    """The checked ontology at `path` (relative to `root` when given)."""
    full = (Path(root) / path) if root else Path(path)
    if not full.is_file():
        raise OntologyError(f"no ontology file at {full}")
    data = full.read_bytes()
    raw = yaml.safe_load(data.decode("utf-8"))
    if not isinstance(raw, dict):
        raise OntologyError(f"{full}: the file must hold a mapping")
    unknown = set(raw) - {"version", "description", "out_of_scope", "document_class", "classes", "relations", "aliases"}
    if unknown:
        raise OntologyError(f"{full}: unknown keys {sorted(unknown)}")
    raw_classes = raw.get("classes")
    if not isinstance(raw_classes, list) or not raw_classes:
        raise OntologyError(f"{full}: `classes` must be a non-empty list")
    names = [c.get("name") if isinstance(c, dict) else None for c in raw_classes]
    duplicated = sorted({n for n in names if isinstance(n, str) and names.count(n) > 1})
    if duplicated:
        raise OntologyError(f"{full}: classes named twice: {duplicated}")
    class_names = {n for n in names if isinstance(n, str)}
    classes = {c.name: c for c in (_load_class(rc, i, class_names) for i, rc in enumerate(raw_classes))}
    document_class = _text(raw.get("document_class"), "document_class")
    if document_class not in classes:
        raise OntologyError(f"document_class {document_class!r} is not a class")
    if classes[document_class].key != "{name}":
        raise OntologyError(f"the document class {document_class!r} must have key '{{name}}' (a document is named by "
                            "its file name, and its mentions must give the same key)")
    if classes[document_class].is_span:
        raise OntologyError(f"the document class {document_class!r} takes no `sections`: the whole file is its span")
    raw_relations = raw.get("relations") or []
    if not isinstance(raw_relations, list):
        raise OntologyError("`relations` must be a list")
    relations = [_load_relation(rr, i, classes, document_class) for i, rr in enumerate(raw_relations)]
    rel_names = [r.name for r in relations]
    if len(set(rel_names)) != len(rel_names):
        raise OntologyError(f"relations named twice: {sorted({n for n in rel_names if rel_names.count(n) > 1})}")
    aliases = []
    for i, ra in enumerate(raw.get("aliases") or []):
        if not isinstance(ra, dict) or set(ra) != {"class", "pattern"}:
            raise OntologyError(f"aliases[{i}] must be a mapping with exactly `class` and `pattern`")
        if ra["class"] not in classes:
            raise OntologyError(f"aliases[{i}].class {ra['class']!r} is not a class")
        groups = _check_regex(_text(ra["pattern"], f"aliases[{i}].pattern"), f"aliases[{i}].pattern", set(classes)).groupindex
        if not {"full", "short"} <= set(groups):
            raise OntologyError(f"aliases[{i}].pattern needs groups `full` and `short`")
        aliases.append(Alias(cls=ra["class"], pattern=ra["pattern"]))
    return Ontology(path=str(path).replace("\\", "/"), sha256=hashlib.sha256(data).hexdigest(),
                    version=_text(raw.get("version"), "version"), description=_text(raw.get("description"), "description"),
                    out_of_scope=_texts(raw.get("out_of_scope"), "out_of_scope", required=True),
                    document_class=document_class, classes=classes, relations=relations, aliases=aliases)
