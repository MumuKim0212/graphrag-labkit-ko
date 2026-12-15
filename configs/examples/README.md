<!--
GUIDE: Example variant configs, one per system or graph option of the template. Not read by labkit (it reads
configs/*.yaml only). Keep guide comment in place after editing.
-->

# configs/examples

A variant config for each system and graph option. To use one: `labkit new-card <slug>` (the card first, sections
1-4 written before results), copy the example to the config the card names (`configs/<NNN>-<slug>.yaml`), set
`name` and `card`, and change only what the card says. Each lists only the keys it changes from `baseline.yaml`.

| File | System | What changes | Index |
|---|---|---|---|
| `graph-rules.yaml` | `graph` | rule-based graph (no model), bounded expansion after the hybrid context | new folder (key `graph`) |
| `graph-extract.yaml` | `graph` | LLM extraction constrained by the ontology, then entity resolution | new folder; extraction calls are costed, pilot first |
| `graph-ppr.yaml` | `graph` | personalized PageRank ranks the added chunks (card E) | same folder as its graph |
| `graph-triples.yaml` | `graph` | seeds from the question's nearest triples (HippoRAG 2 linking) | new folder (`graph.link`) |
| `neighbors.yaml` | `hybrid-neighbors` | adjacent chunks: the non-graph control at equal size | baseline folder |
| `decompose.yaml` | `decompose` | sub-questions searched and merged: the strongest non-graph alternative | baseline folder |
| `closed-book.yaml` | `closed_book` | no retrieval: an answer-step card (section 5 `n/a`) | none |

Graph configs need an ontology file (`ontology/v1.yaml`, docs/ONTOLOGY.md) and a build before the run:
`python -m graphrag_ko.graph_build --config configs/<NNN>-<slug>.yaml`. Compare at equal context size: keep
`expansion.max_units` the same across graph, neighbors and (as `max_units` - `retrieval.k`) decompose.
