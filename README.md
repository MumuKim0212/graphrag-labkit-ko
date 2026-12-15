# graphrag-ontology-ko

한국어 문서를 위한 **GraphRAG + 온톨로지 참조 시스템이자 프로젝트 템플릿**.
[rag-labkit](https://github.com/MumuKim0212/rag-labkit)의 계약에 맞춰 만들고, labkit의 8단계 실험 절차(베이스라인, 노이즈 측정, 카드당 변경 1개, test 1회)로 실행한다.
형제 저장소 [rag-labkit-ko](https://github.com/MumuKim0212/rag-labkit-ko)의 그래프·온톨로지 판이다.

상태: **M5 완료**(2026-12-15). 다음은 실제 법령 데이터로 하는 시험 실행(M6)이다.

- **시스템 5개**:
  - `hybrid`: 베이스라인.
  - `graph`: 그래프 확장. 시드는 검색된 청크나 질문과 가까운 트리플에서 고르고, 순위는 BFS나 PPR로 매긴다.
  - `hybrid-neighbors`: 비그래프 대조군.
  - `decompose`: 질문 분해. 가장 강한 비그래프 경쟁자다.
  - `closed_book`: 검색 없는 대조군.
- **그래프 구축**: 온톨로지 파일에서 규칙 기반으로 만들거나, 온톨로지로 제약한 LLM 추출로 만든다. LLM 추출은 캐시와 비용 기록, 파일럿을 거친다. 어느 쪽이든 개체 해소를 하고 병합을 기록한다.
- **평가 도구**:
  - 그래프용 측정: 전체 정답 페이지 재현율, 확장 잡음.
  - 질문 유형별 쌍대 비교: `eval_by_type`.
  - 그래프 감사 세트: `graph_audit`. 트리플 정밀도·재현율과 병합 정확도를 사람이 붙인 라벨로 잰다.

합성 코퍼스와 가짜 모델로 네트워크 없이 테스트한다.

## 만들 것

| 부분 | 내용 |
|---|---|
| 그래프 구축 | 온톨로지 파일에 따라 규칙 기반, LLM 추출 그래프를 만들고 검사·시각화 |
| 검색과 답변 | 하이브리드 베이스라인, 이웃 확장 대조군, 그래프 검색, 답변, judge |
| 템플릿 | 빈 `report/`, `experiments/`, `golden/`, `results/`와 예시 설정 |
| 테스트 | 합성 한국어 코퍼스와 가짜 모델(네트워크 없음) |
| 시험 실행 | 별도 폴더에서 한국 법령 데이터로 전 과정을 한 번 돌리고 수치를 여기에 기록 |

도메인 지식(클래스, 관계, 인식 패턴, 프롬프트)은 코드가 아니라 파일에 둔다. 설계는 [docs/DESIGN.md](docs/DESIGN.md).

## 빠른 시작

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows; 다른 OS는 .venv/bin/pip
.venv/Scripts/python -m pytest -q                  # 네트워크 없이 약 2분
PYTHONPATH=src .venv/Scripts/python -m graphrag_ko.demo ../graphrag-demo
```

`demo`는 키 없이 돈다. 새 폴더에 labkit 프로젝트를 만든다:

- 내용: 합성 조례 3개(9청크), 질문 5개, 가짜 모델, 테스트 온톨로지.
- 처리: 인덱스와 그래프를 만들고, 시스템 4개(`hybrid`, `graph`, `hybrid-neighbors`, `decompose`)를 `labkit run --retrieval-only`로 돌린다.
- 출력: 질문 유형별 target_recall 비교표.

실행한 명령을 모두 출력하므로 그 폴더에서 손으로 따라 할 수 있다. 수치는 기계가 돈다는 뜻일 뿐, 어느 시스템이 나은지는 말하지 않는다.

실제 과제는 이 저장소를 복사해 `CLAUDE.md`와 `docs/WORKFLOW.md`의 8단계를 따른다. `python -m graphrag_ko.*` 명령은 `src/`를 `PYTHONPATH`에 두고 실행한다.

| 할 일 | 명령·파일 |
|---|---|
| PDF → 페이지 | `python -m graphrag_ko.pdfparse corpus/raw corpus/pages.jsonl` |
| 베이스라인 인덱스 | `python -m graphrag_ko.index --config configs/baseline.yaml` |
| 온톨로지 | `ontology/v1.yaml`(형식은 `src/graphrag_ko/ontology.py` docstring, 예시는 `tests/data/ontology_statutes.yaml`) |
| 추출 파일럿(비용·정밀도) | `python -m graphrag_ko.graph_extract --config … --pilot 20 --seed 0 --name pilot1` |
| 그래프 구축·검사·보기 | `python -m graphrag_ko.graph_build`, `.graph_validate`, `.graph_inspect --config … --entity … --mermaid` |
| 그래프 감사 세트 | 파일럿: `python -m graphrag_ko.graph_audit draw --pilot pilot1 --seed 0 --out golden/graph_audit_pilot1.jsonl`, 구축한 그래프: `draw --config … --seed 0 --out golden/graph_audit_v1.jsonl`. 라벨 후 `score --audit …` |
| 실험 설정 | `configs/examples/`(시스템·그래프 옵션별 예시, 카드와 함께 `configs/`로 복사) |
| 유형별 비교 | `python -m graphrag_ko.eval_by_type --a dev_000_baseline --b dev_001_graph --metric correctness` |

## 문서

| 문서 | 내용 |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | 템플릿 도구 설계: 모듈, 파일 형식, 구축 순서, 일정 |
| [docs/ONTOLOGY.md](docs/ONTOLOGY.md) | 템플릿으로 만든 프로젝트가 따르는 그래프·온톨로지 규칙 |
| `docs/WORKFLOW.md`, `CLAUDE.md` | labkit 작업 절차 |
| `notes/` | 조사 기록: GraphRAG·온톨로지 |

## 가져온 코드

`src/graphrag_ko/`의 다음 모듈은 형제 저장소 [rag-labkit-ko](https://github.com/MumuKim0212/rag-labkit-ko)(MIT, Copyright (c) 2026 MumuKim0212)의
`src/labkit_ko/`에서 커밋 `49240fd`(2026-12-14) 그대로 복사했고, 패키지 이름만 `labkit_ko`에서 `graphrag_ko`로 바꿨다.

| 모듈 | 바꾼 것 |
|---|---|
| `providers`, `promptfile`, `qagen`(+`autorag_prompts.json`), `drafting`, `qafilter`, `pagefilter`, `pdfparse`, `glyphmaps`, `embeddings`, `tokenizers`, `fusion`, `chunking`, `index`, `judge`, `pairs` | 없음. 단 `providers`의 `fake`는 JSON 프롬프트(답변, judge)에 스키마 모양의 답을 돌려준다(네트워크 없이 `labkit run`과 `grade`를 끝까지 돌리기 위해) |
| `system` | `kiwi-bm25`를 `hybrid`로 등록, 클래스 `HybridSystem`, `retrieval.method`는 기본값 없이 설정에 적는다. 그 위에 새 시스템 4개를 더했다 |
| `index` | `embed_chunks`가 호출 이름(`node`)과 제목을 받는다(그래프 트리플 임베딩에 재사용) |

테스트(`tests/`)도 같은 커밋에서 복사했다. `prompts/answer_v1.md`, `judge_v1.md`(와 `tests/data/prompts/`의 사본)는 같은 커밋의 프롬프트에서 도메인 문장만 일반화했다.
AutoRAG에서 온 코드는 `third_party/autorag/`(Apache 2.0)에 출처와 라이선스가 있다.

## 라이선스

MIT([LICENSE](LICENSE)). `third_party/autorag/`의 코드는 Apache 2.0을 따른다.
