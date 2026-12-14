"""M1's done-when (docs/DESIGN.md section 5): `labkit run --limit 1` works on the synthetic statute corpus, with the
`hybrid` system, fake embeddings and fake answer and judge models (no network). Then a whole dev run is graded and
evaluated, so the result contract, the judge and the index build's cost record all pass through labkit itself."""

import json
import os
import subprocess
import sys
from pathlib import Path

import statutes

SRC = Path(__file__).resolve().parents[1] / "src"
LABKIT = Path(sys.executable).with_name("labkit.exe" if sys.platform == "win32" else "labkit")


def labkit(project: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(LABKIT), *args], cwd=project, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})


def build_index(project: Path) -> dict:
    run = subprocess.run([sys.executable, "-m", "graphrag_ko.index", "--config", "configs/baseline.yaml"], cwd=project,
                         capture_output=True, text=True, encoding="utf-8",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})
    assert run.returncode == 0, run.stderr
    (build,) = (project / "out" / "index").glob("*/default/build.json")
    return json.loads(build.read_text(encoding="utf-8"))


def test_golden_check_passes_on_the_statute_corpus(statute_project):
    run = labkit(statute_project, "golden-check", "--split", "dev")
    assert run.returncode == 0, run.stdout + run.stderr


def test_smoke_run_of_one_question_then_show(statute_project):
    record = build_index(statute_project)
    assert record["calls"] and {c["kind"] for c in record["calls"]} == {"embedding"}
    run = labkit(statute_project, "run", "--config", "configs/baseline.yaml", "--split", "dev", "--limit", "1")
    assert run.returncode == 0, run.stdout + run.stderr
    show = labkit(statute_project, "show", "dev_000_baseline", "--json")
    assert show.returncode == 0, show.stdout + show.stderr
    assert "S01" in show.stdout and "answered" in show.stdout


def test_a_whole_dev_run_is_graded_and_evaluated(statute_project):
    build_index(statute_project)
    for args in (("run", "--config", "configs/baseline.yaml", "--split", "dev"),
                 ("grade", "--experiment", "dev_000_baseline"),
                 ("evaluate", "--experiment", "dev_000_baseline")):
        run = labkit(statute_project, *args)
        assert run.returncode == 0, f"{args}: {run.stdout}{run.stderr}"
    summary = json.loads((statute_project / "results" / "dev_000_baseline" / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_questions"] == len(statutes.GOLDEN)
    assert summary["cost"]["index_build_usd"] == 0.0  # build.json was found and priced
    assert set(summary["by_set"]) == {"single", "multi", "unanswerable"}
