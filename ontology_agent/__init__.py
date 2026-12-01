"""Tool-grounded LLM agents with citations, write validation and a human gate.

One pattern, two reference domains (see `domain.py`): a typed object store
that an agent may read only through a fixed catalog of typed tools, each
returning the ids its answer came from; may change only by proposing a
JSON-Schema-validated action that waits for a human; and must refuse when a
question cannot be grounded. `retrieval/` adds search over per-object
documentation so a question can describe an object instead of naming its
id, and `agent_graph.py` wires retrieval, tool choice and execution into a
compiled LangGraph graph.
"""
