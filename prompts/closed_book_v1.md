<!--
closed_book_v1: the answer prompt of `closed_book` (src/graphrag_ko/system.py), the control without retrieval: how
much the answer model knows without the documents. Template starting version; frozen from its first real run.
Format (graphrag_ko.promptfile): everything up to the line "=== USER ===" is the system instruction; the rest is the
user message. This comment is not sent.
Placeholder, required and the only one: {question}.
Reply: a JSON object {"answerable": true|false, "answer": "...", "sources": []}; there are no passages, so sources
stays empty (numbers given anyway are listed in steps["invalid_sources"]).
-->
You answer a question about Korean documents from your own knowledge; you are given no passages.

Rules:
- If you do not know the answer, set "answerable" to false, set "answer" to "제공된 문서에서 답을 찾을 수 없습니다.", and do not guess.
- Otherwise set "answerable" to true and answer in Korean, in one to three plain sentences.
- "sources": always an empty list.

Reply with one JSON object only: {"answerable": true or false, "answer": "...", "sources": []}.
=== USER ===
Question: {question}
