"""The non-graph alternatives (graphrag_ko.system: `decompose`, `closed_book`) and the per-type paired comparison
(graphrag_ko.eval_by_type), on the statute project with fake models; then through labkit."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cards import write_card
from conftest import PROMPTS
from labkit.config import load_config
from labkit.contract import check_result, plain
from graphrag_ko import eval_by_type, index
from graphrag_ko.qagen import Reply
from graphrag_ko.system import ClosedBookSystem, DecomposeSystem, HybridSystem
import statutes

SRC = Path(__file__).resolve().parents[1] / "src"
LABKIT = Path(sys.executable).with_name("labkit.exe" if sys.platform == "win32" else "labkit")
M01 = next(g for g in statutes.GOLDEN if g["qid"] == "M01")
DECOMPOSE = {"provider": "fake", "model": "fake-answer", "prompt": "prompts/decompose_v1.md", "max_queries": 2,
             "k_per_query": 2, "max_units": 4}


def labkit(project, *args):
    return subprocess.run([str(LABKIT), *args], cwd=project, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})


@pytest.fixture
def cfg(statute_project):
    for name in ("decompose_v1.md", "closed_book_v1.md"):
        (statute_project / "prompts" / name).write_bytes((PROMPTS / name).read_bytes())
    cfg = copy.deepcopy(load_config(statute_project / "configs" / "baseline.yaml"))
    index.build(cfg)
    return cfg


def test_decompose_settings_are_checked(cfg):
    for section, message in (({}, "needs"), ({**DECOMPOSE, "window": 1}, "unknown keys"),
                             ({**DECOMPOSE, "max_units": 0}, "max_units"), ({**DECOMPOSE, "k_per_query": True}, "k_per_query"),
                             ({**DECOMPOSE, "k_per_query": 7}, "retrieval.pool")):
        with pytest.raises(ValueError, match=message):
            DecomposeSystem({**cfg, "system": "decompose", "decompose": section})
    missing = DecomposeSystem({**cfg, "decompose": {**DECOMPOSE, "prompt": "prompts/none.md"}})
    ok, why = missing.ready()
    assert not ok and "decompose.prompt" in why


def test_decompose_keeps_the_question_first_and_merges_without_repeats(cfg):
    system = DecomposeSystem({**cfg, "decompose": DECOMPOSE})
    assert system.ready() == (True, "")
    steps = {"calls": []}
    context = system.retrieve(M01["question"], "default", steps)
    hybrid_steps = {"calls": []}
    own = HybridSystem(cfg).retrieve(M01["question"], "default", hybrid_steps)[:2]
    assert context[:2] == own and steps["first_context"] == own
    ids = [u["chunk_id"] for u in context]
    assert len(ids) == len(set(ids)) <= 4
    assert [c["node"] for c in steps["calls"]].count("decompose") == 1
    trace = steps["decompose"]
    assert trace["fallback"] is None and len(trace["queries"]) == 1  # the fake model gives one query
    assert [s["query"] for s in steps["searches"]] == [M01["question"], trace["queries"][0]]
    assert set(ids) <= {i for s in steps["searches"] for i in s["chunk_ids"]}
    assert steps["lists"] == hybrid_steps["lists"]  # the sub-questions' searches do not replace the question's
    result = system.run(M01["question"], "default")
    assert result["status"] == "answered" and result["n_searches"] == 2
    assert [c["node"] for c in result["steps"]["calls"]] == ["retrieve.embed", "decompose", "retrieve.embed", "answer"]
    assert check_result(plain(result)) is None


def test_an_unusable_decompose_reply_falls_back_to_the_question_alone(cfg, monkeypatch):
    system = DecomposeSystem({**cfg, "decompose": DECOMPOSE})
    system._setup()
    system_prompt, user, _ = system._decomposer
    for reply in ('{"queries": "not a list"}', '{"queries": []}', f'{{"queries": [{json.dumps(M01["question"])}]}}'):
        system._decomposer = (system_prompt, user, lambda *a, reply=reply, **k: Reply(reply, "fake-answer", 1, 1))
        steps = {"calls": []}
        context = system.retrieve(M01["question"], "default", steps)
        assert steps["decompose"]["fallback"] and steps["decompose"]["queries"] == []
        assert context == steps["first_context"] and len(steps["searches"]) == 1


def test_closed_book_has_no_context_and_lists_sources_it_was_not_given(cfg):
    closed = {**cfg, "system": "closed_book",
              "answer": {**cfg["answer"], "prompt": "prompts/closed_book_v1.md"}}
    system = ClosedBookSystem(closed)
    assert system.ready() == (True, "")
    assert not hasattr(system, "retrieve")
    result = system.run(M01["question"], "default")
    assert result["status"] == "answered" and result["context"] == [] and result["citations"] == []
    assert result["steps"]["invalid_sources"] == [1]  # the fake model always cites [1]
    assert [c["node"] for c in result["steps"]["calls"]] == ["answer"]
    assert check_result(plain(result)) is None
    wrong = ClosedBookSystem(cfg)  # the hybrid answer prompt has {context}: not a closed-book prompt
    ok, why = wrong.ready()
    assert not ok and "answer.prompt" in why


def test_by_type_splits_the_comparison_and_refuses_moved_questions():
    a = {"S01": 0.0, "S02": 1.0, "M01": 0.0, "M02": 0.5}
    b = {"S01": 0.0, "S02": 1.0, "M01": 1.0, "M02": 1.0, "U01": 1.0}
    sets = {"S01": "single", "S02": "single", "M01": "multi", "M02": "multi", "U01": "unanswerable"}
    out = eval_by_type.by_type(a, b, sets, sets)
    assert list(out) == ["(all)", "multi", "single"]
    assert out["multi"]["b_better"] == ["M01", "M02"] and out["multi"]["diff"] == pytest.approx(0.75)
    assert out["single"]["diff"] == 0 and out["(all)"]["n"] == 4
    assert "(n small" in eval_by_type.format_table(out, "a", "b", "m")
    with pytest.raises(ValueError, match="changed set"):
        eval_by_type.by_type(a, b, sets, {**sets, "M01": "single"})


def test_questions_the_control_got_right_leave_both_sides():
    a, b = {"S01": 0.0, "S02": 1.0, "M01": 0.5}, {"S01": 1.0, "S02": 1.0, "M01": 0.5, "U01": 1.0}
    left, right, out = eval_by_type.without_correct(a, b, {"S01": 0.5, "S02": 1.0, "M01": 0.0}, "closed")
    assert out == ["S02"] and left == {"S01": 0.0, "M01": 0.5} and right == {"S01": 1.0, "M01": 0.5}
    with pytest.raises(ValueError, match="no grade for 1"):
        eval_by_type.without_correct(a, b, {"S01": 1.0, "S02": 1.0}, "closed")
    with pytest.raises(ValueError, match="nothing is left"):
        eval_by_type.without_correct(a, b, dict.fromkeys(a, 1.0), "closed")


def test_alternatives_through_labkit(cfg, statute_project):
    root = statute_project
    decompose = write_card(root, "003", "decompose", "question decomposition, the strongest non-graph alternative",
                           "system: decompose\ndecompose: " + json.dumps(DECOMPOSE) + "\n")
    closed = write_card(root, "004", "closed-book", "no retrieval, the closed-book control",
                        "system: closed_book\nanswer: {provider: fake, model: fake-answer, "
                        "prompt: prompts/closed_book_v1.md, temperature: 0}\n", gates="n/a")
    runs = (("configs/baseline.yaml", "dev_000_baseline_retrieval", ("--retrieval-only",)),
            (decompose, "dev_003_decompose_retrieval", ("--retrieval-only",)),
            ("configs/baseline.yaml", "dev_000_baseline", ()),
            (closed, "dev_004_closed_book", ()))
    for config, name, extra in runs:
        grade = () if extra else (("grade", "--experiment", name),)
        for args in (("run", "--config", config, "--split", "dev", *extra), *grade, ("evaluate", "--experiment", name)):
            done = labkit(root, *args)
            assert done.returncode == 0, f"{args}: {done.stdout}{done.stderr}"
    refused = labkit(root, "run", "--config", closed, "--split", "dev", "--retrieval-only")
    assert refused.returncode != 0 and "retrieve" in refused.stdout + refused.stderr
    rows = [json.loads(line) for line in
            (root / "results" / "dev_003_decompose_retrieval" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and all(r["status"] == "retrieval_only" for r in rows)
    out = eval_by_type.load_values("dev_003_decompose_retrieval", "target_recall", root=root)
    assert out[1]["M01"] == "multi"
    done = subprocess.run([sys.executable, "-m", "graphrag_ko.eval_by_type", "--a", "dev_000_baseline_retrieval",
                           "--b", "dev_003_decompose_retrieval", "--metric", "target_recall", "--json"], cwd=root,
                          capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(SRC)})
    assert done.returncode == 0, done.stderr
    table = json.loads(done.stdout)
    assert {"(all)", "multi", "single"} <= set(table) and table["multi"]["mean_b"] >= table["multi"]["mean_a"]
    (a, sets_a), (b, sets_b) = (eval_by_type.load_values(n, "correctness", root=root)
                                for n in ("dev_000_baseline", "dev_004_closed_book"))
    graded = eval_by_type.by_type(a, b, sets_a, sets_b)
    assert graded["(all)"]["n"] == len(a.keys() & b.keys()) >= 1 and all(0 <= v <= 1 for v in a.values())
    with pytest.raises(ValueError, match="retrieval-only"):
        eval_by_type.load_values("dev_000_baseline_retrieval", "correctness", root=root)
    with pytest.raises(ValueError, match="no column"):
        eval_by_type.load_values("dev_000_baseline_retrieval", "no_such_metric", root=root)
