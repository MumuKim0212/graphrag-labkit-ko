"""Per-question measures for graph work, registered with labkit (docs/ONTOLOGY.md section 5). No model.

List them in labkit.yaml with this module:

    modules: [graphrag_ko.system, graphrag_ko.judge, graphrag_ko.measures]
    measures: [retrieval, citation, status, all_targets, expansion]

`all_targets` (items with targets): labkit's `page_hit` is 1 when any one target page is in the context, which
overstates a multi-hop question that needs all of them.
- `target_recall`: the share of the item's target pages that some context unit is on;
- `all_targets_hit`: 1 when every target page is;
- `n_targets`.

`expansion` (runs whose `steps` has `expansion`, graphrag_ko.graph_retrieve; graph and hybrid-neighbors alike):
- `expansion_units`, `expansion_chars`: what the expansion added (its cost in context);
- `expansion_fallback`: 1 when it added nothing, for any reason in the trace;
- for items with targets, `targets_via_expansion`: target pages present only because of added units;
- `expansion_noise`: the share of added units on no target page (None when nothing was added).
Read them per question type (`set`, labkit's `by_set`), as every retrieval measure here.
"""

from labkit.eval.metrics import is_gold, target_pages
from labkit.measures import register_measure


def _present(targets: set, units: list[dict]) -> set:
    return {t for t in targets if any(is_gold(u, {t}) for u in units)}


@register_measure("all_targets")
def all_targets(item: dict, run: dict, project: dict) -> dict:
    targets = target_pages(item)
    if not targets:
        return {}
    present = _present(targets, run.get("context") or [])
    return {"target_recall": len(present) / len(targets), "all_targets_hit": int(present == targets),
            "n_targets": len(targets)}


@register_measure("expansion")
def expansion(item: dict, run: dict, project: dict) -> dict:
    steps = run.get("steps")
    trace = steps.get("expansion") if isinstance(steps, dict) else None
    if not isinstance(trace, dict):
        return {}
    added_ids = {a["chunk_id"] for a in trace.get("added") or []}
    context = run.get("context") or []
    added = [u for u in context if u["chunk_id"] in added_ids]
    base = [u for u in context if u["chunk_id"] not in added_ids]
    row = {"expansion_units": len(added), "expansion_chars": sum(len(u["content"]) for u in added),
           "expansion_fallback": int(not added)}
    targets = target_pages(item)
    if targets:
        row["targets_via_expansion"] = len(_present(targets, context) - _present(targets, base))
        row["expansion_noise"] = (sum(1 for u in added if not is_gold(u, targets)) / len(added)) if added else None
    return row
