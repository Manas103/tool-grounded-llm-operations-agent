"""Retrieval over object documentation (RAG).

The typed tools answer questions about an object only when the question
names its id. Retrieval closes that gap: every object in the store gets a
short documentation passage (`passages.py`) holding its static, descriptive
attributes, and a question that describes an object instead of naming it
("the ion implant tool in Bay 4") is matched against those passages to
find the id. The answer itself still comes from a typed tool call, never
from passage text, so retrieval changes which object is looked up, not how
an answer is produced or cited.

Three retrievers share one interface (`search(query, k) -> list[Hit]`):
`BM25Retriever` (lexical, no dependencies), `DenseRetriever` (a
sentence-transformers embedding model on CPU) and `HybridRetriever`
(reciprocal rank fusion of the two).
"""
from ontology_agent.retrieval.bm25 import BM25Retriever
from ontology_agent.retrieval.passages import Passage, clinical_passages, equipment_passages
from ontology_agent.retrieval.types import Hit, Retriever

__all__ = [
    "BM25Retriever",
    "Hit",
    "Passage",
    "Retriever",
    "clinical_passages",
    "equipment_passages",
]
