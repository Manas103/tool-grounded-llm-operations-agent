"""A lexical grounding check on a retrieved passage, before its id is used.

Retrieval always returns something, including for a question that
describes an object the store does not have. Using the top passage blindly
turns "no such object" into a confident answer about a different object.
This check refuses unless every term of the question that the corpus knows
appears in the chosen passage:

    content(q) = tokens(q) & vocabulary - template_words
    grounded   = content(q) is a subset of tokens(passage)

Terms the corpus has never seen (a synonym, a misspelling) are ignored
rather than counted against the passage, so a paraphrase is not refused
for wording alone; a term the corpus knows but this passage lacks ("Bay 6"
when the passage says Bay 2) is a contradiction and refuses.

A bag of terms cannot tell "Bay 3" from "chamber 3" when a passage holds
both words and both numbers. With `bind_numbers`, a number written right
after a known word ("bay 3", "chamber 2", "revision 7") must also appear
right after that word in the passage. Both variants are measured in
`scripts/run_rag_end_to_end.py`; neither catches a contradiction phrased
in words the corpus does not contain.
"""
from __future__ import annotations

from ontology_agent.retrieval.types import Passage, tokenize

ENGLISH_STOPWORDS = frozenset(
    "a an and are as at be by does do for from has have in is it of on or s the this "
    "to was were what when which who with".split()
)


def vocabulary(passages: list[Passage]) -> frozenset[str]:
    vocab: set[str] = set()
    for p in passages:
        vocab.update(tokenize(p.text))
    return frozenset(vocab)


def ungrounded_terms(
    question: str,
    passage: Passage,
    vocab: frozenset[str],
    template_words: frozenset[str] = frozenset(),
    bind_numbers: bool = False,
) -> list[str]:
    """Question terms the corpus knows but the passage does not support."""
    passage_seq = tokenize(passage.text)
    passage_tokens = set(passage_seq)
    passage_pairs = set(zip(passage_seq, passage_seq[1:]))
    question_seq = tokenize(question)
    missing = []
    for i, token in enumerate(question_seq):
        if token in ENGLISH_STOPWORDS or token in template_words or token not in vocab:
            continue
        if token not in passage_tokens:
            if token not in missing:
                missing.append(token)
            continue
        if bind_numbers and token.isdigit() and i > 0:
            prev = question_seq[i - 1]
            if prev.isalpha() and prev in vocab and prev not in ENGLISH_STOPWORDS \
                    and (prev, token) not in passage_pairs:
                label = f"{prev} {token}"
                if label not in missing:
                    missing.append(label)
    return missing
