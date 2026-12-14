<!--
extract_v1 (test copy): the extraction prompt of graphrag_ko.graph_extract with `schema: ontology`. Used by the tests
only; a project writes its own in prompts/.
Placeholders, both required: {ontology} (graphrag_ko.graph_extract.render_ontology), {text} (one chunk).
Reply: {"entities": [{"name", "class"}], "relations": [{"source", "relation", "target", "evidence"}]}.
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
