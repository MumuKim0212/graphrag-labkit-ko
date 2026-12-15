"""The graph audit set (docs/ONTOLOGY.md, "Graph audit set"): a seeded sample of a built graph for a person to label,
and the scores from those labels. No model.

    python -m graphrag_ko.graph_audit draw --config configs/graph.yaml --units 20 --pairs 20 --seed 0 \
        --out golden/graph_audit_v1.jsonl
    python -m graphrag_ko.graph_audit draw --pilot pilot1 --seed 0 --out golden/graph_audit_pilot1.jsonl
    python -m graphrag_ko.graph_audit score --audit golden/graph_audit_v1.jsonl [--json]

`--pilot <name>` draws from an extraction pilot (graphrag_ko.graph_extract --pilot, out/pilot/<name>/) instead of a
built graph, so the precision the ontology track asks for before the full build (docs/ONTOLOGY.md) is checked on the
pilot's own units, before the build is paid for. The pilot's units were already drawn with its seed: all of them are
taken unless `--units` asks for fewer (drawn with `--seed`); failed units are left out and counted in the header. A
pilot has no merges or similar_to pairs (it does not resolve), and its header names the pilot, model and prompt.

`draw` refuses a graph that is not current for the config (graphrag_ko.graph_store.verify), an output file that
exists (a labeled file is frozen: a fix is a new file) and one listed under `golden.files` in labkit.yaml (labkit
would read it as questions). It writes JSONL, one object per line:
- first a header {"kind": "audit", "graph": the build record's ontology, hashes, builder and build id, "config",
  "seed", "units", "pairs"};
- `--units` chunks of the index drawn with the seed (chunks of the corpus, never questions), in corpus order:
  {"kind": "unit", "chunk_id", "source", "page", "content", "triples": [{"source", "relation", "target",
  "source_name", "target_name", "evidence", "correct": null}], "missed": []}, with every edge whose provenance holds
  the chunk (`similar_to` edges are pairs, below);
- up to `--pairs` merges from graph/merges.jsonl, {"kind": "merge", "class", "into", "merged", "rule", "evidence",
  "same": null}, and up to `--pairs` `similar_to` edges, {"kind": "similar", "class", "a", "b", "score",
  "same": null}, each drawn with the seed.
The reviewer sets each `correct` and `same` to true or false and adds to `missed` the triples the chunk states and
the graph lacks ({"source", "relation", "target"} in the ontology's names, or a sentence). Record the seed and the
reviewer in golden/review_log.md.

`score` reads the labeled file only: triple precision (correct / labeled, overall and per relation), triple recall
over the units whose triples are all labeled (correct / (correct + missed)), merge accuracy and similar_to precision
(same / labeled). A field still null is counted as unlabeled, never as false.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import graph_store, index
from .graph_validate import SIMILAR

HEADER_KEYS = ("ontology", "ontology_sha256", "builder", "build_id", "versions", "files")


def _golden_files(root: Path) -> set[Path]:
    from labkit.paths import golden_dir
    from labkit.project import load_project

    return {(golden_dir(root) / name).resolve() for name in load_project(root)["golden"]["files"]}


def _names(nodes: list[dict]) -> dict:
    return {n["id"]: n.get("name", n["id"]) for n in nodes}


def draw(cfg: dict, units: int, pairs: int, seed: int, root: Path | None = None) -> list[dict]:
    """The rows of an audit file for the current graph of `cfg` (see the module docstring)."""
    if units < 0 or pairs < 0:
        raise ValueError("--units and --pairs must be 0 or more")
    folder = index.index_folder(cfg, index.SCOPE, root)
    problems = graph_store.verify(folder, cfg, root)
    if problems:
        raise ValueError("the graph is not current for this config: " + "; ".join(problems))
    chunks, _, build = index.load(folder)
    if units > len(chunks):
        raise ValueError(f"--units {units} is more than the {len(chunks)} chunks of the index")
    nodes, edges, _ = graph_store.load(folder)
    merges_path = folder / graph_store.GRAPH_DIR / "merges.jsonl"
    merges = index.read_pages(merges_path) if merges_path.exists() else []
    record = build["graph"]
    names, by_id = _names(nodes), {n["id"]: n for n in nodes}
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(chunks)), units))
    rows = [{"kind": "audit", "graph": {k: record.get(k) for k in HEADER_KEYS}, "config": cfg.get("name"),
             "seed": seed, "units": units, "pairs": pairs}]
    triples: dict[str, list[dict]] = {}
    for e in edges:
        if e["relation"] == SIMILAR:
            continue
        for u in e["provenance"]:
            triples.setdefault(u["chunk_id"], []).append(
                {"source": e["source"], "relation": e["relation"], "target": e["target"],
                 "source_name": names.get(e["source"]), "target_name": names.get(e["target"]),
                 "evidence": e.get("evidence") or [], "correct": None})
    for i in picked:
        c = chunks[i]
        rows.append({"kind": "unit", "chunk_id": c["chunk_id"], "source": c["source"], "page": c["page"],
                     "content": c["content"], "triples": triples.get(c["chunk_id"], []), "missed": []})
    for m in sorted(rng.sample(merges, min(pairs, len(merges))), key=lambda m: (m["class"], m["into"], m["merged"])):
        rows.append({"kind": "merge", "class": m["class"], "into": m["into"], "merged": m["merged"],
                     "rule": m["rule"], "evidence": m.get("evidence"), "same": None})
    similar = [e for e in edges if e["relation"] == SIMILAR]
    for e in sorted(rng.sample(similar, min(pairs, len(similar))), key=lambda e: (e["source"], e["target"])):
        rows.append({"kind": "similar", "class": by_id[e["source"]]["class"], "a": e["source"], "b": e["target"],
                     "a_name": names[e["source"]], "b_name": names[e["target"]], "score": e.get("score"),
                     "same": None})
    return rows


def draw_pilot(name: str, units: int | None, seed: int, root: Path) -> list[dict]:
    """The rows of an audit file for an extraction pilot (see the module docstring)."""
    from labkit.paths import check_experiment_name

    from .graph_extract import PILOT_DIR

    check_experiment_name(name)
    folder = root / PILOT_DIR / name
    if not (folder / "summary.json").exists():
        raise FileNotFoundError(f"no pilot at {folder}: run python -m graphrag_ko.graph_extract --pilot ... --name {name}")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = index.read_pages(folder / "units.jsonl")
    done = [u for u in rows if "error" not in u]
    if any("triples" not in u for u in done):
        raise ValueError(f"{folder}/units.jsonl has no `triples`: it was written by an older graph_extract; run the "
                         "pilot again under a new name (the cache makes the calls free)")
    if units is not None:
        if not 0 <= units <= len(done):
            raise ValueError(f"--units must be 0..{len(done)} (the pilot's units that did not fail), got {units}")
        done = sorted(random.Random(seed).sample(done, units), key=lambda u: rows.index(u))
    graph = {k: summary.get(k) for k in ("ontology", "ontology_sha256", "prompt", "model", "schema")}
    out = [{"kind": "audit", "pilot": name, "graph": graph, "config": summary.get("config"),
            "seed": seed, "pilot_seed": summary.get("seed"), "units": len(done), "pairs": 0,
            "failed_units": len(rows) - len([u for u in rows if "error" not in u])}]
    for u in done:
        out.append({"kind": "unit", "chunk_id": u["chunk_id"], "source": u["source"], "page": u["page"],
                    "content": u["content"],
                    "triples": [{"source": t["source"], "relation": t["relation"], "target": t["target"],
                                 "source_name": t["source"].split(":", 1)[-1],
                                 "target_name": t["target"].split(":", 1)[-1],
                                 "evidence": t.get("evidence") or [], "correct": None} for t in u["triples"]],
                    "missed": []})
    return out


def _label(value, where: str):
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{where}: a label is true, false or null, got {value!r}")
    return value


def _rate(good: int, labeled: int) -> float | None:
    return good / labeled if labeled else None


def score(rows: list[dict]) -> dict:
    """Scores from a labeled audit file (see the module docstring)."""
    if not rows or rows[0].get("kind") != "audit":
        raise ValueError("an audit file starts with its header row (kind `audit`): draw it with `graph_audit draw`")
    counts = Counter()
    per_relation: dict[str, Counter] = {}
    for n, row in enumerate(rows[1:], 2):
        kind = row.get("kind")
        if kind == "unit":
            labels = [_label(t.get("correct"), f"line {n} ({row.get('chunk_id')})") for t in row.get("triples") or []]
            missed = row.get("missed") or []
            if not isinstance(missed, list):
                raise ValueError(f"line {n}: `missed` is a list")
            for t, value in zip(row.get("triples") or [], labels):
                c = per_relation.setdefault(t.get("relation", "?"), Counter())
                c["labeled" if value is not None else "unlabeled"] += 1
                c["correct"] += value is True
            counts["units"] += 1
            counts["triples"] += len(labels)
            counts["triples_unlabeled"] += labels.count(None)
            counts["triples_correct"] += labels.count(True)
            counts["triples_wrong"] += labels.count(False)
            if None not in labels:
                counts["units_complete"] += 1
                counts["recall_correct"] += labels.count(True)
                counts["recall_missed"] += len(missed)
        elif kind in ("merge", "similar"):
            value = _label(row.get("same"), f"line {n} ({kind})")
            counts[f"{kind}s"] += 1
            counts[f"{kind}_unlabeled" if value is None else f"{kind}_same" if value else f"{kind}_different"] += 1
        else:
            raise ValueError(f"line {n}: unknown kind {kind!r}")
    labeled = counts["triples_correct"] + counts["triples_wrong"]
    return {
        "graph": rows[0].get("graph"), "pilot": rows[0].get("pilot"), "seed": rows[0].get("seed"),
        "units": counts["units"], "units_complete": counts["units_complete"],
        "triples": counts["triples"], "triples_unlabeled": counts["triples_unlabeled"],
        "triple_precision": _rate(counts["triples_correct"], labeled),
        "triple_recall": _rate(counts["recall_correct"], counts["recall_correct"] + counts["recall_missed"]),
        "missed": counts["recall_missed"],
        "by_relation": {r: {"labeled": c["labeled"], "unlabeled": c["unlabeled"],
                            "precision": _rate(c["correct"], c["labeled"])} for r, c in sorted(per_relation.items())},
        "merges": counts["merges"], "merges_unlabeled": counts["merge_unlabeled"],
        "merge_accuracy": _rate(counts["merge_same"], counts["merge_same"] + counts["merge_different"]),
        "similar": counts["similars"], "similar_unlabeled": counts["similar_unlabeled"],
        "similar_precision": _rate(counts["similar_same"], counts["similar_same"] + counts["similar_different"]),
    }


def _pct(value) -> str:
    return "–" if value is None else f"{value:.3f}"


def format_score(s: dict) -> str:
    g = s.get("graph") or {}
    what = (f"pilot {s['pilot']}: {g.get('ontology')} ({g.get('model')}, {g.get('prompt')})" if s.get("pilot") else
            f"graph: {g.get('ontology')} ({g.get('builder')}, build_id {g.get('build_id')})")
    lines = [f"{what}, seed {s['seed']}",
             f"triples: precision {_pct(s['triple_precision'])} over {s['triples'] - s['triples_unlabeled']} labeled "
             f"({s['triples_unlabeled']} unlabeled); recall {_pct(s['triple_recall'])} over {s['units_complete']} of "
             f"{s['units']} units fully labeled ({s['missed']} missed)"]
    for r, c in s["by_relation"].items():
        lines.append(f"  {r:<24} precision {_pct(c['precision'])} ({c['labeled']} labeled, {c['unlabeled']} unlabeled)")
    lines.append(f"merges: accuracy {_pct(s['merge_accuracy'])} over {s['merges'] - s['merges_unlabeled']} labeled "
                 f"({s['merges_unlabeled']} unlabeled)")
    lines.append(f"similar_to: precision {_pct(s['similar_precision'])} over {s['similar'] - s['similar_unlabeled']} "
                 f"labeled ({s['similar_unlabeled']} unlabeled)")
    return "\n".join(lines)


def write(rows: list[dict], out: Path, root: Path) -> None:
    out = Path(out)
    if out.resolve() in _golden_files(root):
        raise ValueError(f"{out} is listed under golden.files in labkit.yaml: labkit would read the audit set as "
                         "questions; write it to another name (golden/graph_audit_v1.jsonl)")
    if out.exists():
        raise FileExistsError(f"{out} exists: a drawn audit file is frozen once labeled; write a new version")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str]) -> int:
    from labkit.config import load_config
    from labkit.env import setup
    from labkit.paths import project_root

    setup()
    parser = argparse.ArgumentParser(prog="python -m graphrag_ko.graph_audit")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw", help="write a seeded sample of a built graph or an extraction pilot for labeling")
    source = d.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="a graph config whose graph is built")
    source.add_argument("--pilot", help="an extraction pilot's name (out/pilot/<name>/)")
    d.add_argument("--units", type=int, default=None, help="default: 20 of a graph, every unit of a pilot")
    d.add_argument("--pairs", type=int, default=20, help="merges and similar_to pairs, each")
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--out", required=True)
    s = sub.add_parser("score", help="triple precision and recall, merge accuracy from a labeled audit file")
    s.add_argument("--audit", required=True)
    s.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    root = project_root()
    try:
        if args.command == "draw":
            if args.pilot:
                rows = draw_pilot(args.pilot, args.units, args.seed, root)
            else:
                rows = draw(load_config(args.config), 20 if args.units is None else args.units, args.pairs, args.seed,
                            root)
            write(rows, Path(args.out), root)
            kinds = Counter(r["kind"] for r in rows[1:])
            print(f"wrote {args.out}: {kinds['unit']} units with {sum(len(r['triples']) for r in rows if r['kind'] == 'unit')} "
                  f"triples, {kinds['merge']} merges, {kinds['similar']} similar_to pairs; label `correct`, `same` and "
                  "`missed`, and record the seed and reviewer in golden/review_log.md")
        else:
            result = score(index.read_pages(Path(args.audit)))
            print(json.dumps(result, ensure_ascii=False, indent=1) if args.json else format_score(result))
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        print(str(e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
