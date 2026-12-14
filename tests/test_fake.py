"""The fake provider's replies to JSON prompts (graphrag_ko.providers.fake_json): what the answer step and the judge
parse, so a run with fake models is answered and graded, never an error."""

import json

from graphrag_ko import judge, providers
from graphrag_ko.system import ANSWER_SCHEMA, parse_answer


def test_the_fake_answers_an_answer_prompt_in_the_answer_schema():
    providers.register_json_prompt("fake answer system", ANSWER_SCHEMA)
    reply = providers.get_provider("fake", "fake-answer")(
        [{"role": "system", "content": "fake answer system"}, {"role": "user", "content": "Passages:\n[1] a p.1\n본문"}], 0)
    answerable, answer, sources = parse_answer(reply.text)
    assert answerable is True and answer and sources == [1]
    assert reply.model == "fake-answer" and reply.input_tokens > 0


def test_the_fake_judge_gives_full_marks_and_a_reason():
    providers.register_json_prompt("fake judge system", judge.SCHEMA)
    reply = providers.get_provider("fake", "fake-judge")(
        [{"role": "system", "content": "fake judge system"}, {"role": "user", "content": "질문과 답"}], 0)
    assert judge.parse_grade(reply.text) == (judge.MAX_SCORE, "질문과 답")
    assert json.loads(reply.text)["correctness"] == judge.MAX_SCORE
