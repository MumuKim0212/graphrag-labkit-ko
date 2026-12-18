"""The baseline system for labkit: BM25 and dense retrieval fused by RRF over page-bounded chunks, tokenized with
kiwi, and a one-call answer step (`hybrid`). Copied from rag-labkit-ko's `kiwi-bm25` (src/labkit_ko/system.py, commit
49240fd); changed here: registered as `hybrid`, and `retrieval.method` has no default (the config states it: `hybrid`
for the baseline, `bm25` for a lexical-only control).

Two more systems build on this class (graphrag_ko.graph_retrieve): `graph` adds chunks reached over the graph from the
hybrid context's chunks, `hybrid-neighbors` (the non-graph control) adds the chunks next to them. Both keep the hybrid
context as it is and add at most `expansion.max_units` chunks after it, with the trace in `steps["expansion"]`; the
answer step is the same. `graph` reads the index folder graphrag_ko.graph_build wrote and is not ready while the graph
is stale (graphrag_ko.graph_store.verify).

`decompose` (the strongest non-graph alternative, step 7; docs/ONTOLOGY.md section 1): one model call splits the
question into sub-questions, each is searched like the question itself, and the lists are merged. Config:

    decompose: {provider, model, prompt, temperature: 0, max_queries: 3, k_per_query: 3, max_units: 6}

The prompt file has exactly the placeholder {question}; the reply is {"queries": [str]}. Every search, the question's
own and each sub-question's, keeps its top `k_per_query` chunks (at most `retrieval.pool`). The context is the
question's chunks first, then the sub-questions' lists taken in turn (round robin), without repeats, up to
`max_units` in all (set it to `retrieval.k` + `expansion.max_units` to compare with `graph` at equal size). Each
search is listed in `searches`; `steps["first_context"]` holds the question's own chunks (labkit's `first_` measures),
`steps["decompose"]` the queries and a `fallback` when the reply was unusable (the context is then the question's
own). The call is recorded under node `decompose`, so a `--retrieval-only` run of this system is not LLM-free.

`closed_book` (the control without retrieval, docs/ONTOLOGY.md section 1): one call with a prompt whose only
placeholder is {question} and the answer reply schema; no context, no citations (source numbers the model gives are
listed in `steps["invalid_sources"]`). It has no `retrieve`, so labkit refuses a `--retrieval-only` run of it.

What labkit receives per question (labkit.systems):
- `context`: the top `retrieval.k` chunks, each {chunk_id, source, page, content, score} from the index folder:
  exactly what the answer model reads. A chunk that shares no token with the question (BM25 score 0) is never
  returned, so a question the corpus has no words for gets an empty context instead of the first chunks of the
  first file;
- `steps["pool"]`: the top `retrieval.pool` chunks before the cut to k (same rule), so `pool_page_hit` shows what a
  reranker could still fix;
- `steps["index_key"]`: the key recorded in the loaded folder's build.json; labkit fails the question if the
  config's differs;
- `steps["calls"]`: the answer call (node `answer`), recorded even when its reply is refused (it was billed).
`ready()` loads the index and checks it against the config and its inputs (graphrag_ko.index.verify), and checks the
answer prompt file when it exists: a stale index or a broken prompt stops the batch before the first question.
Ties keep corpus order (a stable sort), so two runs return the same list. Only scope `default` exists.

Retrieval method (`retrieval.method`, required):
- `bm25`: the ranking above.
- `hybrid`: BM25 and dense retrieval fused by reciprocal rank fusion (graphrag_ko.fusion.rrf_pure, `retrieval.rrf_k`,
  default 60; `retrieval.dense_weight`, default 1, multiplies the dense list's share, 1 / (rank + rrf_k), while BM25's
  stays 1: plain RRF unless set; a value above 1 lets a chunk only dense found outrank chunks both lists found;
  setting it with `bm25` is an error, since it would do nothing). The question is embedded once (config `embedding: {provider, model, dims}`, role `query`,
  graphrag_ko.embeddings), recorded in `steps["calls"]` (node `retrieve.embed`, kind `embedding`), and scored against
  the index's vectors.npy by dot product (the vectors have unit length). Each list keeps its top `retrieval.pool`
  (BM25 still drops score-0 chunks; dense keeps its top `pool`, ties in corpus order); the fused list is cut to
  `pool` for `steps["pool"]` and to `k` for the context, with the fused score as `score`. `steps["lists"]` keeps both
  input lists' chunk ids in rank order, to see which list found a chunk. A question no chunk shares a token with
  still gets a dense context.

Answer step (`run`), one model call:
- config `answer: {provider: gemini, model: ..., prompt: prompts/answer_v1.md, temperature: 0}`; the prompt file
  follows graphrag_ko.promptfile, with placeholders {question} and {context};
- the context is the k chunks numbered [1]..[k], each with its file and page;
- `answer.source_labels: {file: corpus/page_map.tsv, format: "제{label}"}` (optional) shows the section's own name
  instead of `p.<page>`, in the passages the model reads and in the source list after the answer. Set it when a page is
  a section whose number is not its page number (an article of a law: page 69 of 선원법 is 제56조): the model otherwise
  writes the page as the article number. The file is tab-separated, one row per page: file, page, label, then any
  other columns; lines starting with # are skipped. `format` is optional (default `{label}`). `ready()` refuses the
  batch when a page of the index has no label. `citations` keep the page, so the measures do not change;
- the reply is one JSON object {"answerable": bool, "answer": str, "sources": [int]} (the Gemini adapter asks for
  that schema). `answerable: false` -> status `abstained` with no citations; else `answered`, and each source number
  is mapped in code to its chunk's {chunk_id, source, page}. A number outside 1..k is dropped and listed in
  `steps["invalid_sources"]`; the model never writes a file name or page itself;
- `answer` is the model's text followed by the source list (`출처: [1] 파일 p.3`), what a user would see;
  `steps["answer_text"]` keeps the model's text alone, so a comparison can tell a changed answer from a
  changed source list (graphrag_ko.pairs);
- no context (no chunk shares a token with the question): `abstained` without a model call;
- a reply that is not that object: status `error` with the call kept in `steps`, so labkit reports it as a failed
  question (rerun retries it) and its cost shows as wasted.
"""

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from labkit.cost import record_call
from labkit.paths import project_root
from labkit.systems import register_system

from . import promptfile
from .embeddings import get_embedder
from .fusion import rrf_pure
from .graph_retrieve import GraphExpander, expand_neighbors, expansion_settings
from .graph_store import verify as verify_graph
from .index import SCOPE, check_scope, embedding_settings, index_folder, load, load_vectors, verify
from .providers import get_provider, register_json_prompt
from .qagen import UnusableReply, call
from .tokenizers import get_tokenizer

ANSWER_FIELDS = ("question", "context")
ANSWER_SCHEMA = {"type": "object",
                 "properties": {"answerable": {"type": "boolean"}, "answer": {"type": "string"},
                                "sources": {"type": "array", "items": {"type": "integer"}}},
                 "required": ["answerable", "answer", "sources"]}
NO_CONTEXT = "제공된 문서에서 관련 내용을 찾지 못했습니다."
SOURCES_PREFIX = "\n\n출처: "  # what run() puts between the model's text and the source list
METHODS = ("bm25", "hybrid")
DEFAULT_RRF_K = 60


class StaleIndex(RuntimeError):
    pass


def label_settings(cfg: dict) -> dict | None:
    """The config's `answer.source_labels`, checked, or None when it is not set."""
    value = (cfg.get("answer") or {}).get("source_labels")
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {"file", "format"} or not isinstance(value.get("file"), str):
        raise ValueError(f"answer.source_labels must be {{file: <tsv>, format: <text with {{label}}>}}, got {value!r}")
    form = value.get("format", "{label}")
    if not isinstance(form, str) or form.count("{label}") != 1:
        raise ValueError(f"answer.source_labels.format must hold {{label}} exactly once, got {form!r}")
    return {"file": value["file"], "format": form}


def load_labels(path: Path, form: str) -> dict[tuple[str, int], str]:
    """{(file, page): the text shown instead of `p.<page>`}."""
    labels: dict[tuple[str, int], str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) < 3 or not cells[0] or not cells[1].isdecimal() or not cells[2]:
            raise ValueError(f"{path.name} line {n}: expected file, page number and label separated by tabs")
        key = (cells[0], int(cells[1]))
        if key in labels:
            raise ValueError(f"{path.name} line {n}: {key[0]} page {key[1]} has a label already")
        labels[key] = form.replace("{label}", cells[2])
    return labels


def place(unit: dict, labels: dict | None = None) -> str:
    """Where a chunk comes from, as the model and the user read it: `file p.3`, or the section's own name."""
    return f"{unit['source']} {labels[unit['source'], unit['page']] if labels else 'p.' + str(unit['page'])}"


def format_context(units: list[dict], labels: dict | None = None) -> str:
    return "\n\n".join(f"[{i}] {place(u, labels)}\n{u['content']}" for i, u in enumerate(units, 1))


def parse_answer(text: str) -> tuple[bool, str, list[int]]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError(f"answer reply is not JSON: {text[:200]!r}") from None
    if not isinstance(value, dict):
        raise ValueError(f"answer reply is not a JSON object: {text[:200]!r}")
    answerable, answer, sources = value.get("answerable"), value.get("answer"), value.get("sources")
    if not isinstance(answerable, bool):
        raise ValueError(f"answer reply has no boolean `answerable`: {text[:200]!r}")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"answer reply has no `answer` text: {text[:200]!r}")
    if not isinstance(sources, list) or not all(isinstance(n, int) and not isinstance(n, bool) for n in sources):
        raise ValueError(f"answer reply `sources` is not a list of whole numbers: {text[:200]!r}")
    return answerable, answer.strip(), sources


def cite(units: list[dict], sources: list[int]) -> tuple[list[dict], list[int], list[int]]:
    """(citations, the source numbers used, the numbers outside 1..k); a chunk cited twice is listed once."""
    citations, used, invalid, seen = [], [], [], set()
    for n in sources:
        if not 1 <= n <= len(units):
            invalid.append(n)
            continue
        u = units[n - 1]
        if u["chunk_id"] not in seen:
            seen.add(u["chunk_id"])
            used.append(n)
            citations.append({"chunk_id": u["chunk_id"], "source": u["source"], "page": u["page"]})
    return citations, used, invalid


class HybridSystem:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.k = cfg["retrieval"]["k"]
        self.pool_k = max(cfg["retrieval"].get("pool", self.k), self.k)
        self.tokenize = get_tokenizer(cfg["retrieval"]["tokenizer"])
        self.method = cfg["retrieval"].get("method")
        if self.method not in METHODS:
            raise ValueError(f"retrieval.method must be one of {METHODS}, got {self.method!r}")
        self.embed = None
        if self.method == "hybrid":
            emb = embedding_settings(cfg)
            if not emb:
                raise ValueError("retrieval.method hybrid needs an `embedding: {provider, model, dims}` section")
            self.embed = get_embedder(emb["provider"], emb["model"], emb["dims"])
            self.rrf_k = cfg["retrieval"].get("rrf_k", DEFAULT_RRF_K)
        dense_weight = cfg["retrieval"].get("dense_weight")
        if dense_weight is not None and self.method != "hybrid":
            raise ValueError(f"retrieval.dense_weight only applies to method hybrid, not {self.method!r}")
        if dense_weight is not None and (isinstance(dense_weight, bool) or not isinstance(dense_weight, (int, float))
                                         or not math.isfinite(dense_weight) or dense_weight <= 0):
            raise ValueError(f"retrieval.dense_weight must be a finite number above 0, got {dense_weight!r}")
        self.dense_weight = float(dense_weight) if dense_weight is not None else 1.0
        self._label_settings = label_settings(cfg)  # refuse a bad section before the batch
        self._labels: dict[tuple[str, int], str] | None = None
        self._scopes: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self._prompt: tuple[str, str] | None = None
        self._complete = None

    def _scope(self, scope: str):
        check_scope(scope)
        with self._lock:  # labkit runs questions on several threads; load and check each scope once
            if scope not in self._scopes:
                folder = index_folder(self.cfg, scope)
                problems = verify(folder, self.cfg)
                if problems:
                    raise StaleIndex("; ".join(problems))
                chunks, tokens, record = load(folder)
                vectors = load_vectors(folder, len(chunks)) if self.method == "hybrid" else None
                self._scopes[scope] = (chunks, BM25Okapi(tokens), record["index_key"], vectors)
            return self._scopes[scope]

    def _source_labels(self) -> dict[tuple[str, int], str] | None:
        """The labels of `answer.source_labels`, checked against the index: every indexed page has one."""
        if self._label_settings is None:
            return None
        chunks = self._scope(SCOPE)[0]
        with self._lock:
            if self._labels is None:
                name = self._label_settings["file"]
                labels = load_labels(project_root() / name, self._label_settings["format"])
                missing = sorted({(c["source"], c["page"]) for c in chunks} - set(labels))
                if missing:
                    raise ValueError(f"{name} has no label for {len(missing)} indexed page(s), first: "
                                     f"{missing[0][0]} page {missing[0][1]}")
                self._labels = labels
            return self._labels

    def _answer_setup(self):
        with self._lock:
            if self._prompt is None:
                answer = self.cfg.get("answer") or {}
                if not answer.get("model") or not answer.get("prompt"):
                    raise ValueError("answer.model and answer.prompt must be set in the config for an answer run")
                system, user = promptfile.load(project_root() / answer["prompt"], ANSWER_FIELDS)
                register_json_prompt(system, ANSWER_SCHEMA)
                self._complete = get_provider(answer.get("provider", "gemini"), answer["model"])
                self._prompt = (system, user)
            return self._prompt, self._complete

    def ready(self) -> tuple[bool, str]:
        """Loads and checks the index and warms the tokenizer before the batch, so the first questions' latency is
        the search, not the start-up (else labkit's p90 latency reports the model load). Checks the answer prompt
        when its file exists (a retrieval-only run does not need it)."""
        try:
            self._scope(SCOPE)
        except StaleIndex as e:
            return False, str(e)
        prompt = (self.cfg.get("answer") or {}).get("prompt")
        if prompt and (project_root() / prompt).is_file():
            try:
                promptfile.load(project_root() / prompt, ANSWER_FIELDS)
            except ValueError as e:
                return False, str(e)
        try:
            self._source_labels()
        except (OSError, ValueError) as e:
            return False, f"answer.source_labels: {e}"
        self.tokenize(["warm up"])
        return True, ""

    def _bm25(self, question: str, chunks: list[dict], bm25: BM25Okapi) -> list[tuple[int, float]]:
        scores = bm25.get_scores(self.tokenize([question])[0])
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])  # stable: ties keep corpus order
        return [(i, float(scores[i])) for i in order[: self.pool_k] if scores[i] > 0]

    def _dense(self, question: str, vectors: np.ndarray, steps: dict) -> list[tuple[int, float]]:
        reply = self.embed(question, "query")
        record_call(steps, node="retrieve.embed", model=reply.model, kind="embedding",
                    input_tokens=reply.input_tokens, seconds=reply.seconds)
        scores = vectors @ np.asarray(reply.vector, dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[: self.pool_k]  # stable: ties keep corpus order
        return [(int(i), float(scores[i])) for i in order]

    def _ranked(self, question: str, scope: str, steps: dict) -> tuple[list[dict], str]:
        chunks, bm25, key, vectors = self._scope(scope)
        lexical = self._bm25(question, chunks, bm25)
        if self.method == "bm25":
            return [{**chunks[i], "score": s} for i, s in lexical], key
        dense = self._dense(question, vectors, steps)
        ids = [[chunks[i]["chunk_id"] for i, _ in lexical], [chunks[i]["chunk_id"] for i, _ in dense]]
        steps["lists"] = {"bm25": ids[0], "dense": ids[1]}
        fused_ids, fused_scores = rrf_pure(ids, [[s for _, s in lexical], [s for _, s in dense]], self.rrf_k,
                                           self.pool_k, weights=[1.0, self.dense_weight])
        by_id = {c["chunk_id"]: c for c in chunks}
        return [{**by_id[i], "score": float(s)} for i, s in zip(fused_ids, fused_scores)], key

    def retrieve(self, question: str, scope: str, steps: dict | None = None) -> list[dict]:
        own = steps if steps is not None else {"calls": []}
        pool, key = self._ranked(question, scope, own)
        if steps is not None:
            steps["pool"] = pool
            steps["index_key"] = key
        return pool[: self.k]

    def run(self, question: str, scope: str) -> dict:
        steps: dict = {"calls": []}
        start = time.perf_counter()
        context = self.retrieve(question, scope, steps)
        searches = steps.pop("searches", None) or [{"query": question, "chunk_ids": [u["chunk_id"] for u in context],
                                                    "seconds": time.perf_counter() - start}]
        base = {"context": context, "searches": searches, "n_searches": len(searches), "steps": steps}
        if not context:
            return {**base, "status": "abstained", "answer": NO_CONTEXT, "citations": []}
        labels = self._source_labels()
        (system, user), complete = self._answer_setup()
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": promptfile.fill(user, {"question": question.strip(),
                                                                         "context": format_context(context, labels)})}]
        try:
            text = call(complete, messages, "answer", steps, float((self.cfg.get("answer") or {}).get("temperature", 0)))
            answerable, answer, sources = parse_answer(text)
        except (UnusableReply, ValueError) as e:
            return {**base, "status": "error", "error": f"{type(e).__name__}: {e}"}
        steps["answer_text"] = answer
        if not answerable:
            return {**base, "status": "abstained", "answer": answer, "citations": []}
        citations, used, invalid = cite(context, sources)
        if invalid:
            steps["invalid_sources"] = invalid
        listing = "; ".join(f"[{n}] {place(context[n - 1], labels)}" for n in used)
        return {**base, "status": "answered", "answer": answer + (f"{SOURCES_PREFIX}{listing}" if listing else ""),
                "citations": citations}


@register_system("hybrid")
def make_hybrid(cfg: dict) -> HybridSystem:
    return HybridSystem(cfg)


class _Expanding(HybridSystem):
    def expand(self, context: list[dict], scope: str, question: str, steps: dict) -> tuple[list[dict], dict]:
        raise NotImplementedError

    def retrieve(self, question: str, scope: str, steps: dict | None = None) -> list[dict]:
        own = steps if steps is not None else {"calls": []}
        context = super().retrieve(question, scope, own)
        added, trace = self.expand(context, scope, question, own)
        if steps is not None:
            steps["expansion"] = trace
        return context + added


class GraphSystem(_Expanding):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        expansion_settings(cfg, "graph")  # refuse a bad section before the batch
        self._expanders: dict[str, GraphExpander] = {}

    def ready(self) -> tuple[bool, str]:
        problems = verify_graph(index_folder(self.cfg, SCOPE), self.cfg)
        if problems:
            return False, "; ".join(problems)
        ok, why = super().ready()
        if ok:
            self._expander(SCOPE)
        return ok, why

    def _expander(self, scope: str) -> GraphExpander:
        chunks = self._scope(scope)[0]
        with self._lock:
            if scope not in self._expanders:
                self._expanders[scope] = GraphExpander(self.cfg, index_folder(self.cfg, scope))
                self._chunks_by_id = {c["chunk_id"]: c for c in chunks}
            return self._expanders[scope]

    def expand(self, context, scope, question, steps):
        return self._expander(scope).expand(context, self._chunks_by_id, question, steps)


class NeighborSystem(_Expanding):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        expansion_settings(cfg, "neighbors")

    def expand(self, context, scope, question, steps):
        return expand_neighbors(self.cfg, context, self._scope(scope)[0])


@register_system("graph")
def make_graph(cfg: dict) -> GraphSystem:
    return GraphSystem(cfg)


@register_system("hybrid-neighbors")
def make_hybrid_neighbors(cfg: dict) -> NeighborSystem:
    return NeighborSystem(cfg)


DECOMPOSE_FIELDS = ("question",)
DECOMPOSE_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                    "required": ["queries"]}


def _whole(value, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be a whole number of at least {minimum}, got {value!r}")
    return value


class DecomposeSystem(HybridSystem):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        d = cfg.get("decompose")
        if not isinstance(d, dict) or not d.get("model") or not d.get("prompt") or "max_units" not in d:
            raise ValueError("system decompose needs `decompose: {model, prompt, max_units}` (provider, temperature, "
                             "max_queries, k_per_query optional)")
        unknown = set(d) - {"provider", "model", "prompt", "temperature", "max_queries", "k_per_query", "max_units"}
        if unknown:
            raise ValueError(f"decompose: unknown keys {sorted(unknown)}")
        self.d = {"provider": d.get("provider", "gemini"), "model": d["model"], "prompt": d["prompt"],
                  "temperature": float(d.get("temperature", 0)),
                  "max_queries": _whole(d.get("max_queries", 3), "decompose.max_queries"),
                  "k_per_query": _whole(d.get("k_per_query", self.k), "decompose.k_per_query"),
                  "max_units": _whole(d["max_units"], "decompose.max_units")}
        if self.d["k_per_query"] > self.pool_k:
            raise ValueError(f"decompose.k_per_query ({self.d['k_per_query']}) is more than retrieval.pool "
                             f"({self.pool_k}): each search keeps at most `pool` chunks")
        self._decomposer = None

    def _setup(self):
        with self._lock:
            if self._decomposer is None:
                system, user = promptfile.load(project_root() / self.d["prompt"], DECOMPOSE_FIELDS)
                register_json_prompt(system, DECOMPOSE_SCHEMA)
                self._decomposer = (system, user, get_provider(self.d["provider"], self.d["model"]))
            return self._decomposer

    def ready(self) -> tuple[bool, str]:
        try:
            promptfile.load(project_root() / self.d["prompt"], DECOMPOSE_FIELDS)
        except (OSError, ValueError) as e:
            return False, f"decompose.prompt: {e}"
        return super().ready()

    def _queries(self, question: str, steps: dict) -> tuple[list[str], str | None]:
        system, user, complete = self._setup()
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": promptfile.fill(user, {"question": question.strip()})}]
        try:
            value = json.loads(call(complete, messages, "decompose", steps, self.d["temperature"]))
        except (UnusableReply, json.JSONDecodeError) as e:
            return [], f"{type(e).__name__}: {e}"
        raw = value.get("queries") if isinstance(value, dict) else None
        if not isinstance(raw, list):
            return [], "the reply has no list `queries`"
        queries = []
        for q in raw:
            q = " ".join(str(q).split())
            if q and q != question.strip() and q not in queries:
                queries.append(q)
        return queries[: self.d["max_queries"]], None if queries else "no sub-question"

    def retrieve(self, question: str, scope: str, steps: dict | None = None) -> list[dict]:
        own = steps if steps is not None else {"calls": []}
        start = time.perf_counter()
        pool, key = self._ranked(question, scope, own)  # the same list length as each sub-question's
        own["pool"], own["index_key"] = pool, key
        first = pool[: self.d["k_per_query"]]
        searches = [{"query": question, "chunk_ids": [u["chunk_id"] for u in first],
                     "seconds": time.perf_counter() - start}]
        queries, fallback = self._queries(question, own)
        lists = []
        for q in queries:
            start = time.perf_counter()
            found = self._ranked(q, scope, {"calls": own["calls"]})[0][: self.d["k_per_query"]]  # keep `lists`
            lists.append(found)
            searches.append({"query": q, "chunk_ids": [u["chunk_id"] for u in found],
                             "seconds": time.perf_counter() - start})
        context = list(first[: self.d["max_units"]])
        seen = {u["chunk_id"] for u in context}
        for rank in range(self.d["k_per_query"]):
            for found in lists:
                if rank < len(found) and found[rank]["chunk_id"] not in seen and len(context) < self.d["max_units"]:
                    seen.add(found[rank]["chunk_id"])
                    context.append(found[rank])
        if steps is not None:
            steps["first_context"] = first
            steps["decompose"] = {"queries": queries, "fallback": fallback}
            steps["searches"] = searches
        return context


class ClosedBookSystem:
    """No retrieval: the answer model alone (see the module docstring)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        answer = cfg.get("answer") or {}
        if not answer.get("model") or not answer.get("prompt"):
            raise ValueError("closed_book needs answer.model and answer.prompt (a prompt with only {question})")
        self._lock = threading.Lock()
        self._setup_done = None

    def ready(self) -> tuple[bool, str]:
        try:
            promptfile.load(project_root() / self.cfg["answer"]["prompt"], DECOMPOSE_FIELDS)
        except (OSError, ValueError) as e:
            return False, f"answer.prompt: {e}"
        return True, ""

    def _setup(self):
        with self._lock:
            if self._setup_done is None:
                answer = self.cfg["answer"]
                system, user = promptfile.load(project_root() / answer["prompt"], DECOMPOSE_FIELDS)
                register_json_prompt(system, ANSWER_SCHEMA)
                self._setup_done = (system, user, get_provider(answer.get("provider", "gemini"), answer["model"]))
            return self._setup_done

    def run(self, question: str, scope: str) -> dict:
        system, user, complete = self._setup()
        steps: dict = {"calls": []}
        base = {"context": [], "searches": [], "n_searches": 0, "steps": steps, "citations": []}
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": promptfile.fill(user, {"question": question.strip()})}]
        try:
            text = call(complete, messages, "answer", steps, float(self.cfg["answer"].get("temperature", 0)))
            answerable, answer, sources = parse_answer(text)
        except (UnusableReply, ValueError) as e:
            return {**base, "status": "error", "error": f"{type(e).__name__}: {e}"}
        steps["answer_text"] = answer
        if sources:
            steps["invalid_sources"] = sources
        return {**base, "status": "answered" if answerable else "abstained", "answer": answer}


@register_system("decompose")
def make_decompose(cfg: dict) -> DecomposeSystem:
    return DecomposeSystem(cfg)


@register_system("closed_book")
def make_closed_book(cfg: dict) -> ClosedBookSystem:
    return ClosedBookSystem(cfg)
