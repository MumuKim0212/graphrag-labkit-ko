<!--
extract_v1: the extraction prompt of graphrag_ko.graph_extract with `schema: ontology` (builder `extract`). Template
starting version: written for this template, first used in the extraction pilot (docs/ONTOLOGY.md). Frozen from the
first build that used it: a change is a new file, and the graph is rebuilt under a new index key.
Placeholders, both required: {ontology} (graphrag_ko.graph_extract.render_ontology: the classes and relations with
their descriptions), {text} (one chunk).
Reply: {"entities": [{"name", "class"}], "relations": [{"source", "relation", "target", "evidence"}]}; the Gemini
adapter enforces the shape with the ontology's names as enums.
-->
You extract a knowledge graph from one passage of a Korean document, using only the classes and relations below.

{ontology}

Rules:
- Use only what the passage states. Name each entity as the passage writes it.
- "class" is one of the classes above; "relation" is one of the relations above, from an entity of its source class to one of its target class.
- "source" and "target" are names from your "entities" list.
- "evidence" is a short quote copied from the passage that states the relation.
=== USER ===
Passage:
{text}
