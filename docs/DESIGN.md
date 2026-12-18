# Design: a GraphRAG + ontology reference system and project template

Set 2026-12-14 from the owner's goal: a template tool like `rag-labkit-ko`, for GraphRAG with an ontology on Korean
documents. Read this when developing the template's own code. A project made from the template follows `CLAUDE.md`,
`docs/WORKFLOW.md` and `docs/ONTOLOGY.md`.

## 1. What is delivered

1. A working reference system built to labkit's contract (`labkit.systems`): graph construction from an ontology,
   graph retrieval, a hybrid baseline, the answer step, a judge.
2. A project template: blank `report/`, `experiments/`, `golden/`, `results/`, placeholder configs; a task fills them.
3. Tests that need no network: a synthetic Korean corpus with cross-references, fake models.
4. A README with the numbers of one trial run (Korean statutes, run in the separate repository `graphrag-labkit-law`; this
   template holds no trial data, plan or results).

Not in scope: a general pipeline framework, an ontology editor UI, a Neo4j or RDF server, several model providers.

Why no OWL, RDF or reasoner: the graph has one job, finding articles linked to a retrieved one. A YAML schema and an
in-memory graph cover that, and the rule-based ontology (two classes, explicit references) leaves little to infer. Plain
files also fit labkit: each version is hashed and frozen, and every node and edge keeps its source chunks. Reconsider if
a project needs class hierarchies, consistency checks or data exchange with other ontologies.

## 2. Principle

Domain knowledge lives in files, not in code: the ontology (classes, relations, and the patterns that recognize them),
the prompts, the alias dictionary, the config. A new domain changes those files and the corpus loader, not the graph code.

## 3. Modules (`src/graphrag_ko/`)

| Module | Role | Source |
|---|---|---|
| `providers`, `promptfile` | Gemini adapters, fake provider, retries | copied from `labkit_ko` |
| `qagen` (+ `autorag_prompts.json`), `drafting`, `qafilter` | golden-set drafts; `providers`, `judge` and `system` import `qagen` | copied from `labkit_ko` (AutoRAG license) |
| `pagefilter` | leaves out non-content pages; `index` imports it | copied from `labkit_ko` |
| `pdfparse`, `glyphmaps` | PDF to `pages.jsonl` | copied from `labkit_ko` |
| `embeddings`, `tokenizers`, `fusion`, `chunking`, `index` | hybrid retrieval and a keyed index folder | copied from `labkit_ko`, adapted |
| `judge` | grades 0..max_score | copied from `labkit_ko` |
| `system` | registered systems: `hybrid` (baseline), `hybrid-neighbors` (non-graph control), `graph`, `closed_book` (no retrieval), `decompose` (question decomposition / iterative retrieval, the step-7 competitor) | new, on `labkit_ko.system` |
| `ontology` | load and check an ontology file | new |
| `graph_rules` | rule-based graph from the ontology's patterns (no LLM) | new |
| `graph_extract` | LLM extraction constrained by the ontology; cache; costed calls | new |
| `resolve` | entity resolution: alias rules first, merge log | new |
| `graph_store` | graph files in the index folder, the build record, `verify` against config and ontology | new (M2) |
| `graph_build` (CLI) | corpus + ontology + config → index, graph files and `build.json`, in one keyed folder | new |
| `graph_validate` (CLI) | schema violations, nodes without provenance, duplicate candidates | new |
| `graph_inspect` (CLI) | neighborhood of a unit or entity, export as Mermaid | new |
| `graph_retrieve` | seeds from hybrid search, bounded expansion, units with provenance, trace | new |
| `measures` | all-targets recall, citation recall over all targets, expansion noise, graph trace measures | new |
| `graph_audit` (CLI) | draw a seeded sample, score triple precision and recall, merge accuracy and similar_to precision against hand labels | new (M5) |
| `eval_by_type` (CLI) | paired difference with a 95% interval per question type (`set`), for grades or any metrics column | new (M5), on `labkit.eval.paired` |
| `ontology_induce` (CLI) | an LLM proposes an ontology from a corpus sample; a person reviews it into a new version (card D) | **not built**: see section 9 |
| PPR mode of `graph_retrieve` | personalized PageRank ranking, `expansion.rank: ppr` (card E) | new (M5) |
| triple seeds of `graph_retrieve` | query-to-triple linking, `expansion.seed: triples` on a graph built with `graph.link.triples` | new (M5) |
| `demo` (CLI) | the quick start without a key: a project over the synthetic statutes, four systems compared | new (M5) |

Community summaries (card F in `docs/ONTOLOGY.md`) are not built: they serve corpus-wide summary questions, and a
task without such questions cannot show their value.

Commands follow `rag-labkit-ko`: `python -m graphrag_ko.graph_build --config …`, `.graph_validate`, `.graph_inspect`.
Copied code is recorded in the README with its origin (MIT); code taken from AutoRAG keeps `third_party/` and its license.

## 4. File formats (first version)

- Corpus: `corpus/pages.jsonl`, one `{"file", "page", "text"}` per line (labkit's format). A loader per source writes it.
- Ontology: `ontology/<version>.yaml`; the full format is the docstring of `src/graphrag_ko/ontology.py`, an example
  `tests/data/ontology_statutes.yaml`.
  - `version`, `description`, `out_of_scope: [text]`, `document_class` (each source file is a node of it)
  - `classes: [{name, description, patterns: [regex], sections: [regex], key, gazetteer, subparts: [regex], more, through}]`:
    `patterns` find mentions, `more` and `through` read the lists and ranges inside one, `subparts` fold a paragraph into its article,
    `sections` find headers that open a span (an article); `key` names the node from the regex groups (`{doc} 제{num}`)
  - `relations: [{name, domain, range, description, rule, patterns: [regex with group target], targets, max_targets}]`, `rule`
    one of `contains` (span inside span), `mention` (a mention inside a span), `pattern`
  - `aliases: [{class, pattern with groups full, short}]`, or a fixed one `{class, document, short, full}`: how a short name is
    defined in the text; `{{alias:Class}}` in a pattern stands for the short names defined in the same document
- Graph: `out/index/<key>/<scope>/graph/nodes.jsonl`, `edges.jsonl`, `aliases.jsonl`, `merges.jsonl` (and
  `triples.jsonl` with `triple_vectors.npy` when `graph.link.triples` is set); every node and edge has
  `provenance: [{chunk_id, source, page}]`. The index (chunks, vectors) and the graph share one folder, keyed by
  `index_keys` including `graph`; `build.json` holds the graph's record under `graph`.
- Retrieval settings of `graph` and `hybrid-neighbors` live in a top-level `expansion` section (seed_units, max_units,
  hops, fan_out, units_per_node, seed_rest, direction, relations, exclude_classes, seed, seed_triples, rank, damping,
  passage_weight; window): not under `graph`, which is an index
  key, so tuning the expansion never rebuilds the graph. Both systems keep the hybrid context and add at most
  `expansion.max_units` chunks after it; the trace is `steps["expansion"]` (graphrag_ko.graph_retrieve).
- Graph audit set: `golden/graph_audit_v<N>.jsonl` (never under `golden.files`), drawn and scored by
  graphrag_ko.graph_audit: a header row, units with their triples (`correct`, `missed`), merge and similar_to pairs
  (`same`).

## 5. Build order

Each stage ends with tests on the synthetic corpus passing, with no network.

| Stage | Content | Done when |
|---|---|---|
| M1 | copy the baseline modules; `hybrid` system; synthetic corpus and fake provider | `pytest` passes; `labkit run --limit 1` works on the synthetic corpus |
| M2 | `ontology`, `graph_rules`, `graph_build`, `graph_validate`, `graph_inspect` | a graph is built and validated with no LLM |
| M3 | `graph_extract` with cache and cost records, `resolve` | build works with the fake provider; schema violations are rejected and counted |
| M4 | `graph_retrieve`, `graph` system, `hybrid-neighbors`, `measures` | retrieval-only runs compare the three systems |
| M5 | blank templates, example configs and ontology, README | a fresh copy runs the quick start |
| M6 | trial run in `graphrag-labkit-law`, real models, the eight steps | numbers in the README (done 2026-12-17) |

`labkit_ko` behavior is the reference for M1: same result contract, same stable chunk IDs, stale index refused.

## 6. Schedule (proposed, deadline 2026-12-30)

All stages were done by 2026-12-17. The plan was: M1-M2 by 12/18, M3-M4 by 12/22, M5 by 12/23, M6 12/23-29, final report
12/30. The trial needs the owner's review of the golden set and step approvals. If time runs short, drop `ontology_induce` and PPR (cards D, E) and card F before
anything else; tests are not cut.

## 7. Evaluation

labkit stays the only harness. No second evaluation template: two sources of numbers would not be comparable.

| Need | labkit | The template adds |
|---|---|---|
| run, grade, cost, latency, frozen inputs, one test run | yes | - |
| retrieval and citation measures | yes; `page_hit` is true when any one target is present | `measures` (registered with `register_measure`) |
| results per question type | `by_set` means, if the golden `set` field holds the type | `eval_by_type` for paired intervals |
| graph quality (triples, merges) | no | `graph_audit` |
| build noise (same config, different graph) | no; a rebuild under one index key is reused | a `graph.build_id` config key, in `index_keys` and in the extraction cache key; the rebuild is a card |
| a control without retrieval | a changed config needs a card | `closed_book`, run as an answer-step card |

## 8. What the research asks of the design (`notes/01-research-graphrag-ontology.md`)

- Entity resolution is the most reported failure; MS GraphRAG and LightRAG match names as strings. It is its own stage,
  rules first, every merge logged and audited.
- Indexing cost is the common objection: cache, pilot before a full build, cost per build recorded.
- An LLM judge can overstate GraphRAG: reference-based and retrieval measures are reported beside the judge.
- Gains are expected on multi-hop questions, unclear on simple facts and summaries: report per type.
- Iterative retrieval and decomposition are the strongest alternative: `decompose`.
- labkit needs a whole-number `page`: a loader that meets ids like `227조의2` assigns sequence numbers and keeps a map.

Depth: the research read abstracts and search summaries, not the papers. Before M3 and M4, read LightRAG,
HippoRAG 2 and "When to use Graphs in RAG" (arXiv 2506.05690) in full and record what changes in this design.

### 8.1 What the three papers change (read 2026-12-14)

Read from the arXiv HTML: LightRAG 2410.05779v3 (its prompts are images, not read), HippoRAG 2 2502.14802v2 (in full),
2506.05690v3 (sections 1-3 and appendices C-J in full; the results in section 4 only through a summary of the page,
so numbers from it are marked as unchecked below).

What they show:
- LightRAG merges "identical entities" without saying how; entities are keyed by name alone. It is judged only by
  pairwise LLM win rates on LLM-written questions with no gold answers, with the judge in the generator's model family.
  It has no hybrid baseline and no retrieval measure. Its claims do not transfer to a reference-based evaluation.
- HippoRAG 2 (recall@5, MuSiQue / 2Wiki / HotpotQA): linking the query to triples (embedded) beats linking query
  entities to nodes by 12.5 points. Passage nodes in the PageRank add about 6 points, the LLM triple filter 0.7.
  Settings:
  - seeds: phrase nodes weighted by their triple scores; every passage weighted by its dense score × 0.05;
  - PageRank damping 0.5;
  - synonym edges where name embeddings have cosine above 0.8 (an edge, not a merge);
  - it falls back to dense retrieval when no triple survives.

  It beats a strong dense retriever clearly on multi-hop (2Wiki recall@5 90.4 vs 76.5), barely on simple QA. LightRAG,
  GraphRAG and RAPTOR average below the dense retriever. Indexing used about 12M tokens for 11.7k passages.
- 2506.05690: plain RAG wins fact retrieval and graphs win complex reasoning (unchecked numbers). Query context ranges
  from about 1k tokens (RAG, HippoRAG 2) to 100k (LightRAG) and 330k (GraphRAG global), unchecked. Checked:
  - indexing one 56k-token book took 90k-650k tokens;
  - as the corpus grew from 56k to 1.1M tokens, RAG's complex-reasoning accuracy fell from 58.6 to 43.2 while
    HippoRAG 2 stayed flat.

  Graph quality is reported as node and edge counts, average degree and clustering.

What changes here:
1. `resolve` (M3) merges only on rules that are certain: defined short names, an alias file, normalized equal names.
   Names that are only similar get a `similar_to` edge with the score (HippoRAG 2), never a merge. Their threshold
   is a config key and they are audited like merges.
2. `graph_retrieve` (M4) keeps its seeds from hybrid search (the chunks found give the seed entities through their
   provenance; no model call). Linking the query to triples by embedding is a second seed mode, the one the
   ablation favors; it embeds each edge once at build time (costed). With no seed the system returns the hybrid
   result as is, and the trace says so.
3. The PPR mode (card E) puts chunk nodes in the graph (an entity's provenance is its link to its chunks). It seeds
   them with the hybrid score × `expansion.passage_weight` (default 0.05) and uses `expansion.damping` (default
   0.5); built as `expansion.rank: ppr` (under `expansion`, not `graph`: a ranking setting must not change the index
   key). Both are defaults to check on dev, not values carried over: they were tuned on English Wikipedia.
4. Extraction budget: a pilot estimate of about 6-12 times the corpus tokens (2506.05690 Table 10) is the prior
   until the pilot measures it. Measures add context tokens per question beside quality, and `graph_validate` adds
   average degree.
5. A gain measured on a small corpus may not hold on the full one (2506.05690 G.5): the trial's dev questions run
   on the full corpus, and the pilot is only for extraction cost and precision.
6. No change to the evaluation design: reference-based judging, retrieval measures and per-type reports are what
   LightRAG's evaluation lacks.

### 8.2 What the trial showed (2026-12-17)

Korean statutes, 63 laws; numbers in the README, causes in the trial's `report/EVALUATION.md`.

- Room first: on general questions only 2 of 96 test questions (7 of 98 on dev) had a missing article one link away from a
  retrieved one. Count this before a graph card; it needs no model call.
- At equal context size the graph's chunks replace the last hybrid ones; on general questions that cost more than it gained.
- Added from the trial: `expansion.seed_rest`, nodes outside the corpus kept out of expansion, `answer.source_labels`,
  `subparts`, `more`, `through`, `targets`, fixed short names, `eval_by_type --without-correct`, and the ontology and the
  section name sent to the extraction model.

## 9. Open

- **Links are chosen without the question.** Expansion follows a node's edges by the relations' order and then by the other
  end's id, up to `fan_out`. In the trial (`fan_out: 1`) 6 penalty questions had the needed article one link away from a
  retrieved one, and none was fetched: those articles have 4 to 12 links. Ranking a node's edges by the question (the
  embedding of the reached chunk or of the triple) is not built.
- A document may cite another one by a short name it never defines (a Korean decree writes `법 제N조` for its parent
  act). Such a mention is left unlinked or, when the pattern has no `doc` group for it, keyed to the citing document
  itself: a wrong edge that no check reports. Fix it in the ontology with a fixed short name for that document
  (`aliases: {class, document, short, full}`) and `{{alias:Class}}` in the pattern's `doc` group. Finding these names
  automatically is not built.
- `ontology_induce` (card D) is not built. The ontology format is made for the rule builder: a relation's domain must
  be the document class or a class with `sections`, and its range needs `patterns` (or `gazetteer`). An ontology an
  LLM proposes has neither, and the `extract` builder checks the same file, so it needs those too. Before card D, the
  format needs an extract-only mode (domain and range any class, no patterns) with its own checks; that is a format
  change for the owner to decide.

- The trial repository is public as [graphrag-labkit-law](https://github.com/MumuKim0212/graphrag-labkit-law) (owner,
  2026-12-19). It holds no KoBLEX file, golden set or statute text.
