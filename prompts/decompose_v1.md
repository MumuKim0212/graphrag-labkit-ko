<!--
decompose_v1: the prompt of `decompose` (src/graphrag_ko/system.py) that splits a question into sub-questions for
search, the strongest non-graph alternative (step 7). Template starting version; frozen from its first real run: a
change is a new file.
Format (graphrag_ko.promptfile): everything up to the line "=== USER ===" is the system instruction; the rest is the
user message. This comment is not sent.
Placeholder, required and the only one: {question}.
Reply: a JSON object {"queries": ["...", ...]}; the code keeps at most decompose.max_queries of them, drops empty
ones, repeats, and the question itself.
-->
You prepare searches over Korean documents. Split the question into the separate facts it needs, one short Korean
search query per fact, each understandable on its own (name the document or subject instead of "it" or "that").
A question that needs one fact gets one query. Give at most three queries.

Reply with one JSON object only: {"queries": ["...", "..."]}.
=== USER ===
Question: {question}
