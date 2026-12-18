"""The answer step of `hybrid` with a scripted model: what it sends, how it maps sources to pages, when it
abstains, and what it does with a reply it cannot use. The prompt under test is the repository's prompts/answer_v1.md."""

import copy
import json
import shutil
from pathlib import Path

import pytest

from labkit.config import load_config
from labkit.contract import check_result, plain
from graphrag_ko import index, promptfile, providers
from graphrag_ko.qagen import Reply, UnusableReply
from graphrag_ko.system import HybridSystem

PROMPTS = Path(__file__).parent / "data" / "prompts"  # test copies, apart from the project's own prompts/
QUESTION = "비밀번호는 최소 몇 자여야 하나요?"


@pytest.fixture
def setup(project, monkeypatch):
    (project / "prompts").mkdir()
    shutil.copy(PROMPTS / "answer_v1.md", project / "prompts" / "answer_v1.md")
    cfg = copy.deepcopy(load_config(project / "configs" / "baseline.yaml"))
    cfg["answer"] = {"provider": "scripted", "model": "answer-model", "prompt": "prompts/answer_v1.md", "temperature": 0}
    index.build(cfg)
    state = {"reply": '{"answerable": true, "answer": "8자 이상입니다.", "sources": [1]}', "sent": [], "raise": None}

    def factory(model):
        def complete(messages, temperature):
            state["sent"].append({"messages": messages, "temperature": temperature})
            reply = Reply(text=state["reply"], model=model, input_tokens=400, output_tokens=30)
            if state["raise"]:
                raise UnusableReply(state["raise"], reply)
            return reply
        return complete
    monkeypatch.setitem(providers.PROVIDERS, "scripted", factory)
    return cfg, state


def test_an_answer_passes_labkit_contract_with_its_sources_mapped_to_pages(setup):
    cfg, state = setup
    system = HybridSystem(cfg)
    state["reply"] = '{"answerable": true, "answer": "8자 이상입니다.", "sources": [1, 3]}'
    result = system.run(QUESTION, "default")
    assert check_result(plain(result)) is None
    assert result["status"] == "answered"
    ctx = result["context"]
    assert ctx == system.retrieve(QUESTION, "default") and len(ctx) == cfg["retrieval"]["k"]
    assert result["citations"] == [{k: ctx[i][k] for k in ("chunk_id", "source", "page")} for i in (0, 2)]
    assert result["answer"] == (f"8자 이상입니다.\n\n출처: [1] {ctx[0]['source']} p.{ctx[0]['page']}; "
                                f"[3] {ctx[2]['source']} p.{ctx[2]['page']}")
    assert result["steps"]["answer_text"] == "8자 이상입니다."
    (call,) = result["steps"]["calls"]
    assert call["node"] == "answer" and call["model"] == "answer-model"
    assert result["steps"]["pool"] and result["steps"]["index_key"]


def test_the_model_reads_the_numbered_passages_with_file_and_page(setup):
    cfg, state = setup
    result = HybridSystem(cfg).run(QUESTION, "default")
    (sent,) = state["sent"]
    system, user = sent["messages"]
    assert "<!--" not in system["content"] and "=== USER ===" not in system["content"] + user["content"]
    first = result["context"][0]
    assert f"[1] {first['source']} p.{first['page']}\n{first['content']}" in user["content"]
    assert user["content"].endswith(f"Question: {QUESTION}") and sent["temperature"] == 0.0
    assert not promptfile.PLACEHOLDER.search(system["content"] + user["content"])


def label_file(cfg, project, drop=None):
    """Labels that differ from the page numbers, as article numbers do (`<page + 100>조의2`)."""
    pages = sorted({(c["source"], c["page"]) for c in HybridSystem(cfg)._scope("default")[0]})
    rows = [f"{s}\t{p}\t{p + 100}조의2\tsome title" for s, p in pages if (s, p) != drop]
    (project / "corpus" / "labels.tsv").write_text("# file\tpage\tlabel\ttitle\n" + "\n".join(rows) + "\n", encoding="utf-8")
    cfg["answer"]["source_labels"] = {"file": "corpus/labels.tsv", "format": "제{label}"}
    return pages


def test_source_labels_replace_the_page_for_the_model_and_the_reader_but_not_in_the_citations(setup, project):
    cfg, state = setup
    plain_context = HybridSystem(cfg).run(QUESTION, "default")["context"]
    label_file(cfg, project)
    system = HybridSystem(cfg)
    assert system.ready() == (True, "")
    result = system.run(QUESTION, "default")
    first, user = result["context"][0], state["sent"][-1]["messages"][1]["content"]
    assert result["context"] == plain_context  # retrieval does not see the labels
    assert f"[1] {first['source']} 제{first['page'] + 100}조의2\n{first['content']}" in user
    assert not any(f"] {u['source']} p.{u['page']}" in user for u in result["context"])
    assert result["answer"] == f"8자 이상입니다.\n\n출처: [1] {first['source']} 제{first['page'] + 100}조의2"
    assert result["citations"] == [{k: first[k] for k in ("chunk_id", "source", "page")}]
    assert check_result(plain(result)) is None


def test_an_indexed_page_without_a_label_stops_the_batch(setup, project):
    cfg, _ = setup
    pages = label_file(cfg, project)
    label_file(cfg, project, drop=pages[0])
    ok, why = HybridSystem(cfg).ready()
    assert not ok and "no label for 1 indexed page" in why and pages[0][0] in why


def test_a_missing_or_broken_label_file_stops_the_batch(setup, project):
    cfg, _ = setup
    cfg["answer"]["source_labels"] = {"file": "corpus/none.tsv"}
    assert not HybridSystem(cfg).ready()[0]
    for text in ("a\tb\tc\n", "a\t1\n", "a\t1\tx\na\t1\ty\n"):
        (project / "corpus" / "labels.tsv").write_text(text, encoding="utf-8")
        cfg["answer"]["source_labels"] = {"file": "corpus/labels.tsv"}
        ok, why = HybridSystem(cfg).ready()
        assert not ok and "labels.tsv line" in why


@pytest.mark.parametrize("value", ["corpus/labels.tsv", {}, {"file": 3}, {"file": "a.tsv", "format": "제"},
                                   {"file": "a.tsv", "prefix": "제"}])
def test_a_bad_source_labels_section_is_refused(setup, value):
    cfg, _ = setup
    cfg["answer"]["source_labels"] = value
    with pytest.raises(ValueError, match="source_labels"):
        HybridSystem(cfg)


def test_not_answerable_is_an_abstention_without_citations(setup):
    cfg, state = setup
    state["reply"] = '{"answerable": false, "answer": "제공된 문서에서 답을 찾을 수 없습니다.", "sources": [2]}'
    result = HybridSystem(cfg).run(QUESTION, "default")
    assert result["status"] == "abstained" and result["citations"] == []
    assert result["answer"] == result["steps"]["answer_text"] == "제공된 문서에서 답을 찾을 수 없습니다."


def test_a_source_number_outside_the_passages_is_dropped_and_recorded(setup):
    cfg, state = setup
    state["reply"] = '{"answerable": true, "answer": "답", "sources": [0, 2, 9, 2]}'
    result = HybridSystem(cfg).run(QUESTION, "default")
    assert [c["chunk_id"] for c in result["citations"]] == [result["context"][1]["chunk_id"]]
    assert result["steps"]["invalid_sources"] == [0, 9]
    assert result["answer"].endswith(f"출처: [2] {result['context'][1]['source']} p.{result['context'][1]['page']}")


def test_a_question_that_shares_no_word_with_the_corpus_abstains_without_a_call(setup):
    cfg, state = setup
    result = HybridSystem(cfg).run("zzzz qqqq", "default")
    assert result["status"] == "abstained" and result["context"] == [] and state["sent"] == []
    assert result["steps"]["calls"] == [] and check_result(plain(result)) is None


@pytest.mark.parametrize("reply", ['{"answerable": "yes", "answer": "a", "sources": []}', '{"answerable": true, "answer": "", "sources": [1]}',
                                   '{"answerable": true, "answer": "a", "sources": ["1"]}', '{"answerable": true, "answer": "a"}',
                                   "8자 이상입니다.", "[1]"])
def test_a_reply_that_is_not_the_answer_object_is_a_failed_question_with_its_call_kept(setup, reply):
    cfg, state = setup
    state["reply"] = reply
    result = HybridSystem(cfg).run(QUESTION, "default")
    assert result["status"] == "error" and "answer reply" in result["error"]
    assert len(result["steps"]["calls"]) == 1 and check_result(plain(result)) is None


def test_a_refused_reply_is_a_failed_question_and_its_billed_call_is_kept(setup):
    cfg, state = setup
    state["raise"] = "asked answer-model but another model answered"
    result = HybridSystem(cfg).run(QUESTION, "default")
    assert result["status"] == "error" and "UnusableReply" in result["error"]
    assert result["steps"]["calls"][0]["model"] == "answer-model"


def test_a_broken_answer_prompt_stops_the_batch_before_the_first_question(setup):
    cfg, state = setup
    path = Path("prompts/answer_v1.md")
    path.write_text(path.read_text(encoding="utf-8").replace("{context}", "(passages)"), encoding="utf-8")
    ok, why = HybridSystem(cfg).ready()
    assert not ok and "missing ['context']" in why


def test_a_retrieval_only_config_without_the_prompt_file_is_still_ready(setup):
    cfg, _ = setup
    Path("prompts/answer_v1.md").unlink()
    assert HybridSystem(cfg).ready() == (True, "")


def test_the_gemini_adapter_is_asked_for_the_answer_schema(setup):
    cfg, _ = setup
    HybridSystem(cfg).run(QUESTION, "default")
    system, _ = promptfile.load(Path("prompts/answer_v1.md"), ("question", "context"))
    schema, field = providers._schema_for(system)
    assert field is None and schema["required"] == ["answerable", "answer", "sources"]
