"""Paired comparison of two evaluated experiments per question type (golden `set`), with a 95% bootstrap interval
per type (docs/ONTOLOGY.md section 8: one average over all questions is not a conclusion). No model.

    python -m graphrag_ko.eval_by_type --a dev_000_baseline_retrieval --b dev_001_graph_rules_retrieval --metric target_recall
    python -m graphrag_ko.eval_by_type --a dev_000_baseline --b dev_003_graph --metric correctness [--json]
    python -m graphrag_ko.eval_by_type --a test_000_baseline --b test_003_graph --metric correctness --final
    python -m graphrag_ko.eval_by_type --a dev_000_baseline --b dev_003_graph --without-correct dev_002_closed_book

`--metric correctness` reads the judge grades (grades.jsonl, divided by the summary's max_score); any other name is a
column of metrics.jsonl (labkit.measures and graphrag_ko.measures: target_recall, all_targets_hit, gold, evid, ...),
so retrieval-only results compare per type too. A question counts when both experiments have a number for it; a
type is read from the golden `set` each result recorded, and a question whose set differs between the two is refused
(the golden file changed between them).

Per type and for all questions: n, both means, the difference B - A with its 95% interval (labkit.eval.paired,
bootstrap with a fixed seed), and the question IDs B does better and A does better. Below labkit's SMALL_N paired
questions an interval says little, and the line says so. A test experiment needs --final, as in `labkit compare`.
`--without-correct <experiment>` leaves out the questions that experiment answered fully correctly (its grade is the
maximum), of every type: with the closed-book control, the questions the model could answer without retrieval say
little about retrieval. The same questions leave both sides; a compared question that experiment has no grade for is
refused, not guessed.
For an answer comparison that separates judge-only changes from answer changes, use graphrag_ko.pairs.
"""

import argparse
import json
import sys
from pathlib import Path

from labkit.eval import load_jsonl, load_summary
from labkit.eval.paired import SMALL_N, compare
from labkit.harness import guard_test
from labkit.paths import check_experiment_name, results_dir

ALL = "(all)"


def load_values(name: str, metric: str, final: bool = False, root: Path | None = None) -> tuple[dict, dict]:
    """({qid: value}, {qid: set}) of one experiment for one metric."""
    check_experiment_name(name)
    folder = results_dir(root) / name
    if not (folder / "summary.json").exists():
        raise FileNotFoundError(f"{folder / 'summary.json'} does not exist: run `labkit evaluate --experiment {name}`")
    summary = load_summary(folder / "summary.json")
    guard_test(summary.get("split") or name.split("_", 1)[0], final)
    rows = load_jsonl(folder / "metrics.jsonl")
    sets = {r["qid"]: r.get("set") or "all" for r in rows}
    if metric == "correctness":
        if summary.get("retrieval_only"):
            raise ValueError(f"{name} is a retrieval-only result: it has no grades; pick a metrics.jsonl column")
        if not (folder / "grades.jsonl").exists():
            raise FileNotFoundError(f"{name} has no grades: run `labkit grade --experiment {name}`, then evaluate")
        max_score = summary.get("max_score") or 1
        values = {g["qid"]: g["correctness"] / max_score for g in load_jsonl(folder / "grades.jsonl")
                  if g.get("correctness") is not None}
    else:
        values = {r["qid"]: r[metric] for r in rows
                  if isinstance(r.get(metric), (int, float)) and not isinstance(r.get(metric), bool)}
        if not values and not any(metric in r for r in rows):
            raise ValueError(f"{name}: metrics.jsonl has no column {metric!r}")
    return values, sets


def without_correct(a: dict, b: dict, control: dict, name: str) -> tuple[dict, dict, list[str]]:
    """(a, b) without the questions `control` answered fully correctly, and those questions."""
    both = a.keys() & b.keys()
    missing = sorted(both - control.keys())
    if missing:
        raise ValueError(f"{name} has no grade for {len(missing)} compared questions: {missing[:5]}")
    out = sorted(q for q in both if control[q] == 1)
    if len(out) == len(both):
        raise ValueError(f"{name} answered every compared question fully correctly: nothing is left to compare")
    return {q: a[q] for q in both - set(out)}, {q: b[q] for q in both - set(out)}, out


def by_type(a: dict, b: dict, sets_a: dict, sets_b: dict) -> dict:
    both = sorted(a.keys() & b.keys())
    moved = [q for q in both if sets_a.get(q) != sets_b.get(q)]
    if moved:
        raise ValueError(f"questions changed set between the two results (golden file changed?): {moved[:5]}")
    groups = {ALL: both}
    for q in both:
        groups.setdefault(sets_a[q], []).append(q)
    out = {}
    for name in [ALL, *sorted(k for k in groups if k != ALL)]:
        qids = groups[name]
        r = compare({q: a[q] for q in qids}, {q: b[q] for q in qids})
        out[name] = {k: r[k] for k in ("n", "mean_a", "mean_b", "diff", "ci95", "b_better", "a_better", "same")}
    return out


def format_table(result: dict, name_a: str, name_b: str, metric: str) -> str:
    lines = [f"{metric}: B = {name_b} vs A = {name_a}, per question type (golden `set`)",
             f"{'type':<16}{'n':>4}{'A':>8}{'B':>8}{'B-A':>8}  95% CI            B better / A better"]
    for name, r in result.items():
        warn = "  (n small: read the IDs)" if r["n"] < SMALL_N else ""
        lines.append(f"{name:<16}{r['n']:>4}{r['mean_a']:>8.3f}{r['mean_b']:>8.3f}{r['diff']:>+8.3f}  "
                     f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  {len(r['b_better'])} / {len(r['a_better'])}{warn}")
        if name != ALL and (r["b_better"] or r["a_better"]):
            lines.append(f"{'':<16}B better: {', '.join(r['b_better']) or '-'}; A better: {', '.join(r['a_better']) or '-'}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    from labkit.env import setup

    setup()
    parser = argparse.ArgumentParser(prog="python -m graphrag_ko.eval_by_type")
    parser.add_argument("--a", required=True, help="the experiment compared against")
    parser.add_argument("--b", required=True)
    parser.add_argument("--metric", default="correctness")
    parser.add_argument("--final", action="store_true", help="allow test experiments (last workflow step only)")
    parser.add_argument("--without-correct", metavar="EXPERIMENT",
                        help="leave out the questions this experiment (the closed-book control) got fully correct")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    a, sets_a = load_values(args.a, args.metric, args.final)
    b, sets_b = load_values(args.b, args.metric, args.final)
    if args.without_correct:
        control, _ = load_values(args.without_correct, "correctness", args.final)
        a, b, left_out = without_correct(a, b, control, args.without_correct)
        print(f"without {len(left_out)} questions {args.without_correct} got fully correct: {', '.join(left_out) or '-'}",
              file=sys.stderr if args.json else sys.stdout)
    result = by_type(a, b, sets_a, sets_b)
    print(json.dumps(result, ensure_ascii=False, indent=1) if args.json else format_table(result, args.a, args.b, args.metric))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
