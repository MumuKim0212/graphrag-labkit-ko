<!--
extract_open_v1: the extraction prompt of graphrag_ko.graph_extract with `schema: open` (card B: no ontology in the
prompt, the control for "does the ontology help extraction"). Template starting version; frozen from its first build.
Placeholder, required: {text} (one chunk).
-->
You extract a knowledge graph from one passage of a Korean document: the entities it names, each with a type you
choose, and the relations it states between them, each with a short quote copied from the passage as evidence.
=== USER ===
Passage:
{text}
