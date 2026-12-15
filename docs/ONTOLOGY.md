<!--
GUIDE: Project layer for the graph and ontology work. It adds to, and never replaces, docs/WORKFLOW.md and the step
files in docs/steps/ (those stay as labkit ships them; deviations are listed in docs/WORKFLOW.md "Project
deviations" and report/PROCESS.md §0). Read it before any task that touches the ontology, the graph index, graph
retrieval, or a graph card.
Keep guide comment in place after editing.
-->

# Ontology and graph layer

A project made from this template asks whether an ontology-guided knowledge graph improves retrieval and answers over
a plain hybrid RAG baseline, on which question types, and at what cost. The eight steps stay the procedure. This file
fixes what is specific to graphs and ontologies.

## 1. Order of work (do not reorder)

1. These rules are for a task run (a project made from this template). The template's own graph code is developed and
   tested beforehand on the synthetic corpus (`docs/DESIGN.md`). In a task run: steps 1-5 with a graph-free baseline
   (hybrid retrieval, system `hybrid`). A closed-book control is also run (system `closed_book`,
   `configs/examples/closed-book.yaml`); it is a changed config, so labkit asks for a card (an answer-step change, no
   LLM-free gate: section 5 says `Gates passed? n/a`). No graph card before step 5.
2. A graph card exists only if step 5 found a bucket it targets (section 6). If the buckets are empty or small, the
   headroom gate stops the card; record that as the result.
3. Ladder of cards, one change each, each built on the last adopted config:
   0 non-graph controls first: larger context units and neighbor expansion without any graph (a bigger or neighboring
     context can look like a graph gain, so a graph card is compared with this control too) ·
   A structural graph without LLM (containment, cross-references, definition aliases, from the ontology's rules) ·
   B LLM extraction without a schema · C B with ontology constraints (ontology v1, hand designed) ·
   D ontology induced by an LLM (v2) against v1 (the template has no tool for it: `docs/DESIGN.md` section 9) ·
   E personalized PageRank retrieval (`expansion.rank: ppr`) · F community summaries (optional; the template does not
   build them).
   In the template: 0 is system `hybrid-neighbors`, A builder `rules`, B builder `extract` with `schema: open`, C
   builder `extract` with `schema: ontology`; one example config each in `configs/examples/` (its README).
4. Step 7 is not skipped by default: iterative retrieval or question decomposition is the strongest alternative to a
   graph, and a graph gain is only attributable to the graph when compared with it. A skip needs a recorded reason.
   In the template it is system `decompose` (`configs/examples/decompose.yaml`); give it the graph card's context
   size (`decompose.max_units` = `retrieval.k` + `expansion.max_units`).

## 2. Ontology lifecycle

- One file per version under `ontology/` (`ontology/v1.yaml`, `v2.yaml`, ...). Name the file, not the folder, in the
  config (`graph.ontology: ontology/v1.yaml`): labkit hashes files named in a config and freezes them once an
  evaluated experiment used them; it does not hash folders. Never edit a used version; copy to a new one and say in
  `ontology/CHANGELOG.md` what changed and why.
- Design inputs allowed: the corpus text and dev questions. Not allowed: test questions, test results, or any
  statistic computed on the test split.
- An ontology file states: classes, relations with domain and range, allowed cardinality if any, how each class is
  recognized (rule or prompt), and what is out of scope. Keep it small (about 10 classes, 10 relations at first);
  a larger ontology is a later version, not a first draft.
- Hand-designed (v1) and LLM-induced (v2) ontologies are compared as two cards, not mixed in one.

## 3. Graph index

- Everything that changes the graph belongs in `index_keys` (labkit.yaml) and therefore in the config: corpus, chunking,
  extraction model, extraction prompt file, ontology file, entity-resolution method and thresholds, alias dictionary file.
  The system reports the key it used in `steps["index_key"]` and implements `ready()`.
- Name prompt files and the alias dictionary individually in the config so labkit freezes them.
- Every extraction call goes through `labkit.cost.record_call` and into the index's `build.json` `calls` (so
  `index_build_usd` is true), failed calls included.
- Cache extraction by a hash of the whole request: source text, prompt, ontology, model and `graph.build_id`. A cache
  key that misses one of them silently reuses old triples.
- Run a pilot (100-200 source units) before the full build: number of calls, tokens, cost, schema conformance, and a
  hand-checked sample of triples. Put the estimate in the card's section 4 and the budget in `docs/WORKFLOW.md`.
- Every node and edge keeps provenance: the source units (`chunk_id`, `source`, `page`) it came from. A node without
  provenance cannot be shown to the answer step and must not exist.
- Entity resolution is its own stage with its own record. Rules first (explicit definitions of short names, particle
  stripping, the same defined term), model-based merging only after that and only if a card says so. Log every merge.

## 4. Retrieval contract (what labkit needs from a graph system)

- `retrieve()` returns units `{chunk_id, source, page (int), content}` made from the source text of the nodes and
  edges that were reached, never raw triples as the only content. The answer step receives the units.
- Record the candidates before the cut to `k` as `steps["pool"]`, as in step 2, so the pool metrics work.
- Record a graph trace in `steps`: seed nodes, edges followed (type, direction, hop), units added by expansion and by
  which edge, expansion limits. Step 5 triage depends on it.
- Any model call inside retrieval (query entity linking, query rewriting) is recorded with `record_call`; `--retrieval-only`
  is not LLM-free then, and the card's budget says so.
- Expansion has explicit limits (hops, fan-out, total units) as config keys, so context size is comparable and the
  cost cap (context chars) can be checked.

## 5. Measures (LLM-free, computed from logged runs)

Put the question type in each golden item's `set` (for example `hop1`, `hop2`, `hop3`, `unanswerable`), so labkit's
`by_set` reports each type; `split` stays `dev` / `test`.

The template registers these in `graphrag_ko.measures` (measures `all_targets` and `expansion`, already listed in
`labkit.yaml`); a new one goes there with `@register_measure`:

- all-targets recall: share of the golden `targets` present in the context (labkit's `page_hit` is true when any one
  target is present, so it overstates multi-hop success); also `all_targets_hit` per question, and `evid_full`.
- every retrieval measure is read per question type (`set`, above): labkit's `by_set` gives the means, and
  `python -m graphrag_ko.eval_by_type --a <A> --b <B> --metric <column or correctness>` the paired difference with its
  95% interval per type (section 8).
- graph trace measures: share of gold units reached only through expansion, units added by expansion that are not
  gold (noise), expansion cost in context chars.
- index measures (computed from the graph, not from questions, so they may be computed once on the corpus):
  schema conformance rate, provenance coverage (must be 100%), duplicate-entity rate on a labeled sample, edge count
  by type, orphan nodes.
- triple precision and merge accuracy come from the hand-checked audit set (section 9).

## 6. Additions to step 5 triage (buckets)

Keep the labkit buckets and add, for answers that are not fully correct:

| Bucket | How to tell |
|---|---|
| Hop missed | Some but not all golden targets are in the context (`gold` less than the number of targets) |
| Link not followed | A missing target is reachable from a present one by an explicit edge (cross-reference, delegation) but was not retrieved |
| Expansion noise | Context grew by expansion and the extra units are not gold; the answer was wrong or hedged |
| Extraction or merge error | The graph trace shows a wrong triple, or two different entities merged, behind the wrong answer |
| Ontology gap | The needed type or relation does not exist in the ontology version used |
| Parametric answer | The closed-book control answered correctly; the question does not show retrieval value |

A graph card names which bucket and question IDs it targets in section 1 of the card.

## 7. Card addendum (graph and ontology cards)

Sections 1-4 of the card must additionally state, as lines starting with `- ` (labkit reads only those):

- the ontology file and version, extraction model and prompt file, entity-resolution method (or "none");
- expansion limits and the cap on context size;
- the index-build budget (pilot-based estimate) and the per-question cost cap;
- the comparison it needs to be attributable: against which non-graph configuration it is compared and, for a
  graph-plus-ontology card, against the same graph without the ontology.

Do not edit `experiments/_TEMPLATE.md` for this: labkit checks the card's sections for placeholders.

## 8. Reporting rules

- Always report by question type (1, 2, 3 hops; answerable and unanswerable), with counts and the 95% interval; one
  average over all questions is not a conclusion.
- Report cost beside quality: index-build USD, answer USD per question, p90 latency, context size.
- Report negative results and failure cases with question IDs. A graph that did not help under these conditions is a
  result.
- State limits: number of questions, one domain, LLM prior knowledge of the domain (closed-book control), judge bias.

## 9. Gaps in the generic steps that this project covers

The eight steps measure systems that are rerun, not artifacts that are built by a model. These additions close that.

**Build noise (extends step 3).** Rebuilding a graph with an unchanged config can give a different graph, and then a
difference between two cards may be build variance, not the change. Therefore:
- Treat a built graph as a fixed artifact: build once per index key, keep the extraction cache (section 3), and run
  every comparison on that artifact. A second build for the noise measurement changes `graph.build_id` (part of
  `index_keys` and of the cache key), so it reuses neither the index nor the cache.
- Measure build variance once, on the pilot subset: extract twice with the baseline-of-the-graph config and report the
  share of triples and entities that differ, and, if the full graph is affordable to rebuild, the change in the
  proxy metric on dev. Record it in `report/PROCESS.md` §3 as noise (c) next to the rerun noise. A graph card's gain
  must exceed the larger of the two.
- Extraction runs with temperature 0 and a pinned model id; record the id in the config.

**Graph audit set (extends step 1).** A small, hand-checked file for judging the graph itself, separate from the golden
set and never used to tune on test:
- `golden/graph_audit_v1.jsonl` is NOT listed under `golden.files` in `labkit.yaml`, so labkit ignores it. It holds
  (a) a random sample of source units drawn with a recorded seed, each with the built graph's triples for a person
  to mark correct or not and the triples the graph missed, and (b) merges and `similar_to` pairs from entity
  resolution, labeled same / different.
- `python -m graphrag_ko.graph_audit draw --config <graph config> --seed N --out golden/graph_audit_v1.jsonl` writes it
  with every label null (it refuses a file under `golden.files` and an existing file); `... score --audit <file>`
  gives triple precision (per relation too), triple recall, merge accuracy and similar_to precision. A label left
  null is unlabeled, never false. A second graph (another builder or ontology) gets its own drawn file.
- Before the full build, `draw --pilot <name>` draws the same kind of file from an extraction pilot
  (`python -m graphrag_ko.graph_extract --config ... --pilot N --seed S --name <name>`), so the pilot's precision is
  hand-checked before the build is paid for.
- Draw samples from the corpus, never from the questions. Record the seed and the reviewer in `golden/review_log.md`.
- Freeze it like a golden file: a fix is a new file.

**Ontology and extraction track (between step 5 and the first graph card).** labkit's step state cannot hold it, so it is
recorded as `report/PROCESS.md` §6.0 (a subsection added before the experiment table) with these exit conditions, in
order: step 5 names a graph-addressable bucket; ontology v1 written from corpus and dev questions only; extraction
pilot done (calls, tokens, cost, schema conformance, hand-checked precision on the pilot's units: `graph_audit draw
--pilot <name>`, labeled, then `score`); the full-build budget
written into the first graph card's section 4 and into `docs/WORKFLOW.md`; owner agrees to the budget. Only then is
the first graph card claimed.

**Index builds are batch LLM runs.** The rule "no batch LLM run without a card" applies to graph construction: the
card's sections 1-4 (with the build budget) exist before the first extraction call beyond the pilot. The pilot
itself is limited to the number of units set in the card.

**Artifacts.** The built graph and the extraction cache live under `out/` (git ignored). Commit only what is needed to
rebuild them: code, prompts, ontology, alias file, configs, and the per-index `build.json` figures in `results/`.
