"""graphrag_ko: a GraphRAG + ontology reference system for Korean documents, built to rag-labkit's contract
(docs/DESIGN.md).

Copied from rag-labkit-ko (src/labkit_ko, commit 49240fd, MIT; origin in README.md): providers, promptfile, qagen
(+ autorag_prompts.json), drafting, qafilter, pagefilter, pdfparse, glyphmaps, embeddings, tokenizers, fusion,
chunking, index, judge, pairs, system. Docstrings that cite SPIKE.md, report/PROCESS.md, cards or dated runs refer to
that repository's records, kept as the reason for a rule. Code from AutoRAG keeps third_party/autorag/ and its license.

Registered for labkit: the system `hybrid` (system), the judge `rubric-v1` (judge).
"""
