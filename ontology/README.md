# ontology/

One file per ontology version: `v1.yaml`, `v2.yaml`, ... The rules are in `docs/ONTOLOGY.md` section 2.

- Name the file (not this folder) in the config so labkit freezes it after an evaluated run.
- Never edit a version that a run used. Copy it to the next version and record the change and reason in `CHANGELOG.md`.
- Design from the corpus text and dev questions only; never from test questions or test results.

Format: the docstring of `src/graphrag_ko/ontology.py`; an example is `tests/data/ontology_statutes.yaml` (the test
corpus's). Build and check a graph with `python -m graphrag_ko.graph_build`, `.graph_validate`, `.graph_inspect`.

No ontology exists yet. `CHANGELOG.md` starts with v1 when it is designed (after step 1, before the first graph card).
