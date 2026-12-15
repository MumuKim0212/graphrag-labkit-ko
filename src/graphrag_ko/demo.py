"""The quick start without a key: a labkit project over the synthetic statutes (tests/statutes.py) with fake models,
the template's prompts and the test ontology, then four systems compared retrieval-only, per question type.

    python -m graphrag_ko.demo ../graphrag-demo

Writes a new folder (refused when it exists and is not empty): labkit.yaml from the template, a baseline with the
fake provider and fake embeddings (no network, no cost), ontology/v1.yaml, three cards with their configs (graph over
the rule-based graph, hybrid-neighbors, decompose), the corpus and a five-question golden set. Then, as a task would:
builds the baseline index and the graph, runs each system with `labkit run --retrieval-only` on the dev split,
evaluates, and prints graphrag_ko.eval_by_type's target_recall table of each against the baseline. The numbers say
that the machinery works, not which system is better: nine chunks and five questions decide nothing.

Runs from a copy of this repository (it reads tests/ and prompts/); every command it runs is printed, so the same
steps can be repeated by hand in the folder.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests"

BASELINE = """name: 000_baseline
card: null
description: demo - hybrid over the synthetic statutes, fake models
system: hybrid
corpus:
  pages: corpus/pages.jsonl
chunking:
  max_chars: 200
retrieval:
  method: hybrid
  tokenizer: ko_kiwi_content
  k: 3
  pool: 6
embedding: {provider: fake, model: fake-embedding, dims: 64}
answer: {provider: fake, model: fake-answer, prompt: prompts/answer_v1.md, temperature: 0}
judge: {name: rubric-v1, provider: fake, model: fake-judge, prompt: prompts/judge_v1.md}
run: {concurrency: 2, timeout_s: 60, max_retries: 0}
"""

PRICING = """currency: USD
unit: per_1m_tokens
models:
  fake-answer: {input: 0.0, output: 0.0}
  fake-judge: {input: 0.0, output: 0.0}
  fake-embedding: {input: 0.0}
"""

GRAPH = "graph:\n  ontology: ontology/v1.yaml\n  builder: rules\n"
VARIANTS = (  # (number, slug, change, config keys)
    ("001", "graph-rules", "graph expansion over the rule-based graph, at most 3 chunks added",
     "system: graph\n" + GRAPH + "expansion: {max_units: 3}\n"),
    ("002", "neighbors", "adjacent chunks, the non-graph control at equal size",
     "system: hybrid-neighbors\nexpansion: {max_units: 3}\n"),
    ("003", "decompose", "question decomposition, the strongest non-graph alternative",
     "system: decompose\ndecompose: {provider: fake, model: fake-answer, prompt: prompts/decompose_v1.md, "
     "max_queries: 2, k_per_query: 3, max_units: 6}\n"),
)


def write_project(folder: Path) -> list[str]:
    """The demo project's files; returns the variant config paths."""
    sys.path.insert(0, str(TESTS))
    try:
        import statutes
        from cards import write_card
    finally:
        sys.path.remove(str(TESTS))
    text = (REPO / "labkit.yaml").read_text(encoding="utf-8")
    if "\npythonpath: [src]\n" not in text:
        raise RuntimeError("labkit.yaml has no line `pythonpath: [src]` to point at this repository")
    (folder / "labkit.yaml").write_text(  # the demo has no src/: labkit imports graphrag_ko from this repository
        text.replace("\npythonpath: [src]\n", f"\npythonpath: [{json.dumps((REPO / 'src').as_posix())}]\n"),
        encoding="utf-8")
    shutil.copytree(REPO / "prompts", folder / "prompts")
    (folder / "configs").mkdir()
    (folder / "configs" / "baseline.yaml").write_text(BASELINE, encoding="utf-8")
    (folder / "configs" / "pricing.yaml").write_text(PRICING, encoding="utf-8")
    (folder / "ontology").mkdir()
    shutil.copy(TESTS / "data" / "ontology_statutes.yaml", folder / "ontology" / "v1.yaml")
    (folder / "experiments").mkdir()
    shutil.copy(REPO / "experiments" / "_TEMPLATE.md", folder / "experiments" / "_TEMPLATE.md")
    statutes.write_project_data(folder)
    return [write_card(folder, *v) for v in VARIANTS]


def run(folder: Path, *args: str) -> str:
    print("$ " + " ".join(args), flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(REPO / "src")}
    done = subprocess.run(list(args), cwd=folder, capture_output=True, text=True, encoding="utf-8", env=env)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed:\n{done.stdout}{done.stderr}")
    return done.stdout


def main(argv: list[str]) -> int:
    from labkit.env import setup

    setup()
    if len(argv) != 1:
        print("usage: python -m graphrag_ko.demo <new folder>", file=sys.stderr)
        return 2
    folder = Path(argv[0]).resolve()
    if folder.exists() and any(folder.iterdir()):
        print(f"{folder} exists and is not empty: give a new folder", file=sys.stderr)
        return 2
    folder.mkdir(parents=True, exist_ok=True)
    configs = write_project(folder)
    py = sys.executable
    labkit = str(Path(py).with_name("labkit.exe" if sys.platform == "win32" else "labkit"))
    try:
        run(folder, py, "-m", "graphrag_ko.index", "--config", "configs/baseline.yaml")
        print(run(folder, py, "-m", "graphrag_ko.graph_build", "--config", configs[0]).strip())
        names = []
        for config in ["configs/baseline.yaml", *configs]:
            stem = "000_baseline" if config.endswith("baseline.yaml") else Path(config).stem.replace("-", "_")
            name = f"dev_{stem}_retrieval"
            run(folder, labkit, "run", "--config", config, "--split", "dev", "--retrieval-only")
            run(folder, labkit, "evaluate", "--experiment", name)
            names.append(name)
        for name in names[1:]:
            out = run(folder, py, "-m", "graphrag_ko.eval_by_type", "--a", names[0], "--b", name,
                      "--metric", "target_recall")
            print(out)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 1
    print(f"done: {folder}. Results are in results/ (summary.json, metrics.jsonl); `labkit show {names[1]}` lists "
          f"one run question by question; the graph: python -m graphrag_ko.graph_inspect --config {configs[0]} "
          f"--entity 공영주차장 --mermaid (with src/ of this repository on PYTHONPATH).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
