"""The synthetic statute corpus with cross-references: three short ordinances of a fictional city (가람시), written for
this template's tests (M1-M4). Test data, not a project's corpus; a fixture writes it into a temporary project.

What is deliberate, for the graph stages to find without a model (docs/DESIGN.md section 5, M2):
- articles cite articles of the same ordinance (`제5조에 따른`, `제3조제2항`) and of another one
  (`「가람시 장애인 복지 조례」 제2조`), so a question can need two or three pages (multi-hop);
- a defined short name (`(이하 "주차장조례"라 한다)`), later used alone (`주차장조례 제7조`): an alias to resolve;
- defined terms (`"공영주차장"이란 ... 말한다`) used on other pages;
- an article split over two pages of one file (제7조 starts on p.3 and ends on p.4), an article number with a
  branch (`제5조의2`) and a deleted article (`제6조 삭제`): article ids are not page numbers (DESIGN section 8);
- one page that cites no article (복지조례 p.3), so a graph that adds neighbors everywhere shows up as noise.

Pages are whole numbers per file, as labkit needs. GOLDEN holds `set` = the question type (`single`, `multi`,
`unanswerable`), which labkit's `by_set` and `eval_by_type` read.
"""

import json
from pathlib import Path

PARKING = "가람시 주차장 조례"
WELFARE = "가람시 장애인 복지 조례"
FEES = "가람시 수수료 조례"

PAGES = {
    PARKING: [
        "제1조(목적) 이 조례는 가람시 공영주차장의 설치와 운영에 필요한 사항을 정함을 목적으로 한다.\n"
        "제2조(정의) 이 조례에서 사용하는 용어의 뜻은 다음과 같다.\n"
        "1. \"공영주차장\"이란 가람시장이 설치하여 운영하는 주차장을 말한다.\n"
        "2. \"정기권\"이란 한 달 단위로 주차요금을 미리 내고 공영주차장을 이용하는 권리를 말한다.",
        "제3조(주차요금) ① 공영주차장의 주차요금은 30분마다 1천 원으로 한다.\n"
        "② 제5조에 따른 감면 대상자는 주차요금의 100분의 50을 감면한다.\n"
        "제4조(정기권) ① 정기권의 요금은 월 6만 원으로 한다.\n"
        "② 정기권 이용자에게는 제3조제2항을 적용하지 아니한다.",
        "제5조(감면 대상) 다음 각 호의 어느 하나에 해당하는 사람은 감면 대상자로 한다.\n"
        "1. 「가람시 장애인 복지 조례」 제2조에 따른 장애인\n"
        "2. 배기량 1천 시시 미만의 경차를 운전하는 사람\n"
        "제5조의2(감면 신청) 제5조에 따라 감면을 받으려는 사람은 「가람시 수수료 조례」 제3조에 따른 신청서를 내야 한다.\n"
        "제6조 삭제 <2026. 1. 1.>\n"
        "제7조(과태료) ① 제3조를 위반하여 주차요금을 내지 아니한 사람에게는",
        "10만 원 이하의 과태료를 부과한다.\n"
        "② 과태료는 가람시장이 부과하고 징수한다.",
    ],
    WELFARE: [
        "제1조(목적) 이 조례는 가람시에 사는 장애인의 복지 증진에 필요한 사항을 정함을 목적으로 한다.\n"
        "제2조(정의) 이 조례에서 \"장애인\"이란 「장애인복지법」에 따라 등록한 사람으로서 가람시에 주소를 둔 사람을 말한다.",
        "제3조(이동 지원) ① 가람시장은 장애인이 공영주차장을 편리하게 이용할 수 있도록 지원하여야 한다.\n"
        "② 장애인은 「가람시 주차장 조례」(이하 \"주차장조례\"라 한다) 제5조에 따라 주차요금을 감면받을 수 있다.\n"
        "③ 주차장조례 제7조에도 불구하고 장애인이 처음 위반한 경우에는 과태료 대신 경고를 할 수 있다.",
        "제4조(복지위원회) 가람시장은 장애인 복지 정책을 심의하기 위하여 위원 9명 이내의 복지위원회를 둔다.",
    ],
    FEES: [
        "제1조(목적) 이 조례는 가람시가 받는 수수료와 신청서 양식에 관한 사항을 정함을 목적으로 한다.\n"
        "제2조(수수료) 각종 증명서 발급 수수료는 1통에 500원으로 한다.\n"
        "제3조(신청서) 감면이나 면제를 받으려는 사람은 가람시장이 정한 감면신청서에 신분증 사본을 붙여 내야 한다.",
    ],
}

GOLDEN = [
    {"qid": "S01", "set": "single", "split": "dev", "question": "가람시 공영주차장 정기권 요금은 한 달에 얼마인가요?",
     "answerable": True, "expected_behavior": "answer_with_citation", "target_answer": "월 6만 원입니다.",
     "evidence": ["정기권의 요금은 월 6만 원으로 한다."], "targets": [{"file": PARKING, "page": 2}]},
    {"qid": "S02", "set": "single", "split": "dev", "question": "복지위원회 위원은 몇 명 이내인가요?",
     "answerable": True, "expected_behavior": "answer_with_citation", "target_answer": "9명 이내입니다.",
     "evidence": ["위원 9명 이내의 복지위원회를 둔다."], "targets": [{"file": WELFARE, "page": 3}]},
    {"qid": "M01", "set": "multi", "split": "dev",
     "question": "가람시에 주소를 둔 등록 장애인은 공영주차장 주차요금을 얼마나 감면받나요?",
     "answerable": True, "expected_behavior": "answer_with_citation",
     "target_answer": "감면 대상자이므로 주차요금의 100분의 50(절반)을 감면받습니다.",
     "evidence": ["제5조에 따른 감면 대상자는 주차요금의 100분의 50을 감면한다.",
                  "「가람시 장애인 복지 조례」 제2조에 따른 장애인",
                  "등록한 사람으로서 가람시에 주소를 둔 사람을 말한다."],
     "targets": [{"file": PARKING, "page": 2}, {"file": PARKING, "page": 3}, {"file": WELFARE, "page": 1}]},
    {"qid": "M02", "set": "multi", "split": "dev", "question": "주차요금 감면을 신청할 때 신청서에 무엇을 붙여야 하나요?",
     "answerable": True, "expected_behavior": "answer_with_citation", "target_answer": "감면신청서에 신분증 사본을 붙여 내야 합니다.",
     "evidence": ["「가람시 수수료 조례」 제3조에 따른 신청서를 내야 한다.", "감면신청서에 신분증 사본을 붙여 내야 한다."],
     "targets": [{"file": PARKING, "page": 3}, {"file": FEES, "page": 1}]},
    {"qid": "U01", "set": "unanswerable", "split": "dev", "question": "가람시 공영주차장은 몇 시에 문을 닫나요?",
     "answerable": False, "expected_behavior": "abstain", "target_answer": "", "evidence": [], "targets": []},
]


def write_project_data(root: Path) -> None:
    """corpus/pages.jsonl and golden/golden.jsonl under `root`."""
    (root / "corpus").mkdir(parents=True, exist_ok=True)
    (root / "golden").mkdir(parents=True, exist_ok=True)
    with (root / "corpus" / "pages.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for file, pages in PAGES.items():
            for i, text in enumerate(pages, 1):
                f.write(json.dumps({"file": file, "page": i, "text": text}, ensure_ascii=False) + "\n")
    with (root / "golden" / "golden.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for item in GOLDEN:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
