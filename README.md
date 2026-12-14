# graphrag-ontology-ko

한국어 문서를 위한 **GraphRAG + 온톨로지 참조 시스템이자 프로젝트 템플릿**.
[rag-labkit](https://github.com/MumuKim0212/rag-labkit)의 계약에 맞춰 만들고, labkit의 8단계 실험 절차(베이스라인, 노이즈 측정, 카드당 변경 1개, test 1회)로 실행한다.
형제 저장소 [rag-labkit-ko](https://github.com/MumuKim0212/rag-labkit-ko)의 그래프·온톨로지 판이다.

상태: **M4 완료**(2026-12-14). 베이스라인 `hybrid`, 그래프 검색 `graph`, 비그래프 대조군 `hybrid-neighbors` 시스템과 그래프용 측정(전체 정답 페이지 재현율, 확장 잡음)이 있다. 그래프는 온톨로지 파일에서 규칙 기반 또는 온톨로지로 제약한 LLM 추출(캐시, 비용 기록, 파일럿)로 만들고 개체 해소(병합 기록)를 거친다. 합성 코퍼스와 가짜 모델로 네트워크 없이 테스트한다. 다음은 템플릿 정리(M5).

## 만들 것

| 부분 | 내용 |
|---|---|
| 그래프 구축 | 온톨로지 파일에 따라 규칙 기반, LLM 추출 그래프를 만들고 검사·시각화 |
| 검색과 답변 | 하이브리드 베이스라인, 이웃 확장 대조군, 그래프 검색, 답변, judge |
| 템플릿 | 빈 `report/`, `experiments/`, `golden/`, `results/`와 예시 설정 |
| 테스트 | 합성 한국어 코퍼스와 가짜 모델(네트워크 없음) |
| 시험 실행 | 별도 폴더에서 한국 법령 데이터로 전 과정을 한 번 돌리고 수치를 여기에 기록 |

도메인 지식(클래스, 관계, 인식 패턴, 프롬프트)은 코드가 아니라 파일에 둔다. 설계는 [docs/DESIGN.md](docs/DESIGN.md).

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
| `system` | `kiwi-bm25`를 `hybrid`로 등록, 클래스 `HybridSystem`, `retrieval.method`는 기본값 없이 설정에 적는다 |

테스트(`tests/`)도 같은 커밋에서 복사했고, 프롬프트는 `tests/data/prompts/`에 도메인 문장만 일반화한 사본을 둔다.
AutoRAG에서 온 코드는 `third_party/autorag/`(Apache 2.0)에 출처와 라이선스가 있다.
