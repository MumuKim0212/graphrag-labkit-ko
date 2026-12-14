# GraphRAG와 온톨로지 조사 요약 (2026-12-14)

웹 검색 결과(초록·요약 수준) 기반. 논문 본문과 벤치마크 수치는 직접 확인하지 않았다. 블로그·Medium 수치는 근거로 쓰지 않는다.

## 개념

- **온톨로지**: 도메인의 개체 유형, 관계 유형, 제약(domain/range)을 미리 정의한 스키마(OWL/RDF/JSON 스키마).
- **지식 그래프(KG)**: (개체)-[관계]->(개체) 트리플 집합. 스키마 없이 LLM이 자유 추출하거나, 온톨로지로 제약해서 추출한다.
- **GraphRAG**: 검색에 그래프 구조(이웃 탐색, 커뮤니티, 경로, PageRank)를 쓰는 RAG의 총칭. 온톨로지는 필수가 아니라 추출 품질을 통제하는 선택 장치.

## 방식 비교

| 방식 | 핵심 | 비고 |
|---|---|---|
| Microsoft GraphRAG | 개체·관계 추출 → 계층 커뮤니티 → 커뮤니티 요약, global search는 map-reduce | 인덱싱 비용이 큼. 요약·전역 질문에 적합 |
| LightRAG | 커뮤니티 요약 없이 그래프+벡터 이중 수준 검색 | 단순. 개체 매칭은 임베딩/문자열 유사도 |
| HippoRAG(2) | 추출 KG 위에서 Personalized PageRank | 학습 불필요. 그래프를 검색 보조로 사용 |
| 온톨로지 기반 구축(OMD-GraphRAG, Wikontic 등) | 스키마를 프롬프트에 주입 + 사후 타입 검사 + 개체 정규화 | 프리프린트 수준. 정량 수치는 원문 미확인 |

## 효과에 대한 증거 (이 프로젝트의 가설 설정에 쓸 것)

- *RAG vs. GraphRAG* 체계적 평가: 두 방식은 보완적이며 과제 유형마다 우열이 갈림.
- *When to use Graphs in RAG*(GraphRAG-Bench): 사실 검색 / 복잡 추론 / 맥락 요약 / 창작으로 나눠 비교. HotpotQA 다중 홉에서 그래프 검색의 추론 깊이 향상이 4.5%에 그치고 지연은 평균 2.3배라는 선행 연구를 인용.
- 한 논문은 정답 기준이 아니라 LLM-as-judge로 평가하면 GraphRAG가 과대평가되고, 정답 기준에서는 커뮤니티 기반 GraphRAG(특히 global search)가 일반 RAG보다 대체로 낮다고 주장 → 이 프로젝트의 judge 고정 규칙과 직접 관련. 정답·검색 지표를 함께 쓴다.
- 구조화된 컬럼 집계 질문에서는 그래프가 이득이 없고 토큰 비용만 약 24배라는 사례(엔터프라이즈 논문 1편).

해석: 그래프의 이득은 **다중 홉·교차 문서 추론**에서 가장 기대되고, 단순 사실 검색과 요약에서는 불분명하다. 이 점이 법령 도메인 선택과 질문 층화(1/2/3홉)의 근거다. "그래프가 이기지 못했다"도 유효한 결과로 보고한다.

## 구현상 반복적으로 보고되는 함정

1. **개체 정규화(entity resolution)**: 가장 자주 언급되는 실패 원인. MS GraphRAG와 LightRAG는 단순 문자열 일치로 중복을 판단한다(Deg-RAG 논문). 같은 개체가 여러 노드로 갈라진다.
2. **인덱싱 비용**: 모든 청크, 개체, 관계, 커뮤니티 요약에 LLM 호출이 필요. 큰 코퍼스에서 수만 달러가 들었다는 일화(비검증). LLM 없는 인덱싱(LazyGraphRAG 등)이 대안으로 거론됨.
3. **스키마 없는 추출의 타입 불일치**: 같은 개념이 다른 타입으로 추출됨 → 온톨로지 제약의 동기.
4. **그래프 노후화**: 병합된 개체는 원천 데이터가 바뀌면 낡음(주기적 감사 권고).
5. **한국어**: 한국어 GraphRAG 정량 벤치마크는 찾지 못함. 사례는 일화 수준: 동명이인 노드(예: "현대" 17개 노드), 외국어 별칭 누락, 한국어 금융 공시에서 관계 분류 정밀도 약 71%(공급사 유형). 한국어는 조사·어미로 표면형이 달라져 정규화가 영어보다 어려울 것이라는 추론은 **가설**일 뿐 검증되지 않음.

법령 도메인의 이점: 약칭 정의("이하 '법'이라 한다")가 텍스트에 명시되어 별칭 사전을 규칙으로 만들 수 있고, 조문 간 인용이 정규식으로 잡힌다. 즉 **LLM 없이 만든 구조 그래프**가 가능하다.

## 구현 선택에 대한 판단

- 처음 구현은 **직접 최소 구현**(networkx 인메모리 그래프)으로 한다. 이유: labkit은 모든 모델 호출을 `record_call`로 기록하고, 검색 결과를 `source/page/chunk_id/content` 단위로 돌려줘야 한다. MS GraphRAG·LightRAG 같은 외부 패키지는 호출 비용 기록과 출처 단위 매핑을 따로 감싸야 한다.
- 외부 방식(LightRAG, HippoRAG식 PPR)은 **비교 카드**로 나중에 추가하되 LLM 클라이언트를 감싸 비용을 기록한다.
- Neo4j, OWL 내보내기는 실험이 끝난 뒤 선택 사항.
- 가장 강한 경쟁자는 그래프가 아니라 **반복 검색/질문 분해**(IRCoT, Self-Ask 류)다. KoBLEX 논문도 이들을 베이스라인으로 쓴다. 공정한 결론을 위해 step 7 카드로 포함한다.

## 출처

- Graph RAG 서베이: https://arxiv.org/html/2408.08921v1 , https://arxiv.org/html/2501.13958v1 , https://arxiv.org/pdf/2501.00309 , https://arxiv.org/html/2504.10499v2
- RAG vs. GraphRAG: https://arxiv.org/html/2502.11371v2
- When to use Graphs in RAG / GraphRAG-Bench: https://arxiv.org/pdf/2506.05690 , https://arxiv.org/pdf/2506.02404
- HippoRAG 2: https://arxiv.org/pdf/2502.14802
- 온톨로지 기반 구축: OMD-GraphRAG https://arxiv.org/pdf/2603.25152 , Wikontic https://arxiv.org/html/2512.00590v2 , OntoGraphRAG https://pypi.org/project/ontographrag
- 그래프 잡음 제거·개체 정규화: https://arxiv.org/html/2510.14271v1
- 한국어 자료: https://blog.pebblous.ai/report/graphrag-ontology-auto-construction/ko/ , https://brunch.co.kr/@uxn00b/572 , https://wikidocs.net/390007
- 한국어 일화(단일 벤더 저자, 참고만): https://dev.to/hannune/query-time-entity-disambiguation-in-graph-rag-when-one-name-means-seventeen-nodes-4kfg
