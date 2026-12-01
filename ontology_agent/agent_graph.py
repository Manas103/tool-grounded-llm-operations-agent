"""The agent as a compiled LangGraph graph, for either reference domain.

    retrieve -> choose_tool -> execute_tool -> END

`retrieve` runs only when a retriever is attached and the question names no
object id: it returns the top-k object documentation passages
(`retrieval/`). When the question's intent is recognized, the search is
limited to passages of the object type that intent's tool takes (a
metadata filter: a chamber question searches chamber passages). `choose_tool` is pluggable:

- `DeterministicChooser`: questions that name an id go through the domain's
  marker-phrase router (the path every id-based benchmark measures);
  questions that describe an object use a marker phrase for the intent and
  the highest-ranked retrieved passage of the right object type for the id,
  after a lexical grounding check (`retrieval/grounding.py`).
- `ClaudeCLIChooser`: a real `claude -p` subprocess reads the tool catalog,
  the question and any retrieved passages, and answers with one line of
  JSON naming a tool and its arguments, or null.

`execute_tool` is the same for both: a scope check against the domain's
declared catalog, then the typed tool call; a missing object or unusable
arguments become a refusal, never a guess. The answer's citations are the
`source_object_ids` the typed tool returned; passage text never becomes
answer text.
"""
from __future__ import annotations

import json
import re
import subprocess
from typing import Callable, TypedDict

from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from ontology_agent.domain import DomainSpec
from ontology_agent.retrieval.grounding import ungrounded_terms
from ontology_agent.retrieval.types import Passage

CLAUDE_CLI_PATH = "claude"
DEFAULT_TOP_K = 5


class AgentState(TypedDict):
    question: str
    passages: list[Passage]
    tool: str | None
    args: dict[str, str]
    refused: bool
    answer_summary: str | None
    source_object_ids: list[str]
    refusal_reason: str | None


# (tool or None, args, reason when no tool was chosen)
ToolChoice = tuple[str | None, dict[str, str], str | None]
ToolChooser = Callable[[str, list[Passage]], ToolChoice]


# off: use the top passage of the right type as is; terms: every corpus term
# of the question must be in the passage; terms+numbers: also "bay 3"-style
# word-number pairs must be adjacent in the passage (retrieval/grounding.py).
GROUNDING_MODES = ("off", "terms", "terms+numbers")


class DeterministicChooser:
    """Free, exactly reproducible chooser used for every full-size benchmark."""

    def __init__(
        self,
        domain: DomainSpec,
        vocab: frozenset[str] = frozenset(),
        template_words: frozenset[str] = frozenset(),
        grounding_check: str = "terms+numbers",
        scan_retrieved: bool = False,
    ):
        """`scan_retrieved`: with a grounding check on, take the highest-ranked
        retrieved passage that passes it, instead of checking only the top one."""
        if grounding_check not in GROUNDING_MODES:
            raise ValueError(f"grounding_check must be one of {GROUNDING_MODES}")
        self.domain = domain
        self.vocab = vocab
        self.template_words = template_words
        self.grounding_check = grounding_check
        self.scan_retrieved = scan_retrieved and grounding_check != "off"

    def __call__(self, question: str, passages: list[Passage]) -> ToolChoice:
        d = self.domain
        if d.id_pattern.search(question):
            try:
                tool, args = d.route_by_id(question)
            except d.routing_errors as exc:
                return None, {}, str(exc)
            return tool, args, None
        if not passages:
            return None, {}, "the question names no object id and no passage was retrieved"
        tool = d.descriptive_intent(question)
        if tool is None:
            return None, {}, "no known intent matched the question"
        required = d.required_args[tool]
        if len(required) != 1:
            return None, {}, f"{tool} needs {len(required)} ids; describing objects supports one"
        object_type = d.arg_object_type[required[0]]
        candidates = [p for p in passages if p.object_type == object_type]
        if not candidates:
            return None, {}, f"no retrieved passage describes a {object_type}"
        if self.grounding_check == "off":
            return tool, {required[0]: candidates[0].doc_id}, None
        first_missing = None
        for passage in candidates if self.scan_retrieved else candidates[:1]:
            missing = ungrounded_terms(
                question, passage, self.vocab, self.template_words,
                bind_numbers=self.grounding_check == "terms+numbers",
            )
            if not missing:
                return tool, {required[0]: passage.doc_id}, None
            first_missing = first_missing or missing
        which = "no retrieved" if self.scan_retrieved else "the best"
        return None, {}, (
            f"{which} {object_type} passage contains every question term "
            f"(best: {candidates[0].doc_id}, missing {first_missing})"
        )


TOOL_SELECTION_PROMPT_TEMPLATE = """You are a tool-routing component for {role}. \
You may not answer questions from general knowledge. Your only job is to \
choose exactly one tool from the catalog below and the arguments to call it with, \
based on the {asker}'s question. {id_hint}

Tool catalog:
{catalog}
{passages_block}
Respond with exactly one line of JSON and nothing else, in this shape:
{{"tool": "<tool_name>", "args": {{"<arg_name>": "<value from the question>"}}}}

If the question does not name {id_source} that lets you call one of these tools, \
respond with:
{{"tool": null, "args": {{}}}}

Question: {question}
"""

PASSAGES_BLOCK_TEMPLATE = """
The question may describe an object instead of naming its id. These documentation \
passages were retrieved for it; each starts with the object's id. Use an id from a \
passage only if that passage matches every detail the question gives (names, types, \
numbers, dates). If no passage matches every detail, respond with null as below.

Passages:
{passages}
"""


def build_prompt(domain: DomainSpec, question: str, passages: list[Passage]) -> str:
    catalog = "\n".join(
        f"- {name}({', '.join(args)})" for name, args in domain.required_args.items()
    )
    if passages:
        block = PASSAGES_BLOCK_TEMPLATE.format(
            passages="\n".join(f"[{i}] {p.text}" for i, p in enumerate(passages, 1))
        )
        id_source = "or describe (through a matching passage) an object id"
    else:
        block = ""
        id_source = "a resource id" if domain.name == "clinical" else "an object id"
    return TOOL_SELECTION_PROMPT_TEMPLATE.format(
        role=domain.user_role, asker=domain.asker, id_hint=domain.id_hint,
        catalog=catalog, passages_block=block, id_source=id_source, question=question,
    )


class ClaudeCLIChooser:
    """Real LLM chooser: one `claude -p "<prompt>"` subprocess per question.
    Counts its calls so a script can report exactly how many were made."""

    def __init__(self, domain: DomainSpec, claude_path: str = CLAUDE_CLI_PATH,
                 timeout_seconds: int = 90):
        self.domain = domain
        self.claude_path = claude_path
        self.timeout_seconds = timeout_seconds
        self.calls = 0
        self.raw_outputs: list[str] = []

    def __call__(self, question: str, passages: list[Passage]) -> ToolChoice:
        prompt = build_prompt(self.domain, question, passages)
        self.calls += 1
        try:
            result = subprocess.run(
                [self.claude_path, "-p", prompt], capture_output=True, text=True,
                encoding="utf-8", timeout=self.timeout_seconds, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.raw_outputs.append(f"<error: {exc}>")
            return None, {}, f"LLM call failed: {exc}"
        raw = result.stdout.strip()
        self.raw_outputs.append(raw)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None, {}, f"no JSON object in LLM output: {raw[:200]!r}"
        try:
            choice = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None, {}, f"unparseable LLM output: {raw[:200]!r}"
        tool = choice.get("tool")
        if not tool:
            return None, {}, "the model declined to choose a tool"
        return tool, (choice.get("args") or {}), None


def build_agent_graph(
    domain: DomainSpec,
    session: Session,
    tool_chooser: ToolChooser,
    retriever=None,
    top_k: int = DEFAULT_TOP_K,
    filter_by_intent: bool = True,
):
    guard = domain.scope_guard()

    def retrieve(state: AgentState) -> AgentState:
        question = state["question"]
        if retriever is None or domain.id_pattern.search(question):
            return {**state, "passages": []}
        object_type = None
        if filter_by_intent:
            tool = domain.descriptive_intent(question)
            if tool is not None and len(domain.required_args[tool]) == 1:
                object_type = domain.arg_object_type[domain.required_args[tool][0]]
        hits = retriever.search(question, top_k, object_type)
        return {**state, "passages": [h.passage for h in hits]}

    def choose_tool(state: AgentState) -> AgentState:
        tool, args, reason = tool_chooser(state["question"], state["passages"])
        return {**state, "tool": tool, "args": args, "refusal_reason": reason}

    def refuse(state: AgentState, reason: str) -> AgentState:
        return {**state, "refused": True, "answer_summary": None, "source_object_ids": [],
                "refusal_reason": reason}

    def execute_tool(state: AgentState) -> AgentState:
        tool_name = state["tool"]
        if not tool_name:
            return refuse(state, state["refusal_reason"] or "no tool could be chosen")
        scope = guard.check(tool_name)
        if not scope.in_scope or scope.kind != "read_tool":
            return refuse(state, scope.refusal_reason or f"{tool_name!r} is not a read tool")
        required = domain.required_args[tool_name]
        missing = [a for a in required if a not in state["args"]]
        if missing:
            return refuse(state, f"tool call is missing argument(s) {missing}")
        try:
            result = domain.catalog[tool_name](
                session, **{a: state["args"][a] for a in required}
            )
        except domain.not_found_errors as exc:
            return refuse(state, str(exc))
        except TypeError as exc:
            return refuse(state, f"tool call could not be executed: {exc}")
        return {**state, "refused": False, "answer_summary": result.summary,
                "source_object_ids": result.source_object_ids, "refusal_reason": None}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("choose_tool", choose_tool)
    graph.add_node("execute_tool", execute_tool)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "choose_tool")
    graph.add_edge("choose_tool", "execute_tool")
    graph.add_edge("execute_tool", END)
    return graph.compile()


def run_agent(app, question: str) -> AgentState:
    initial: AgentState = {
        "question": question, "passages": [], "tool": None, "args": {}, "refused": False,
        "answer_summary": None, "source_object_ids": [], "refusal_reason": None,
    }
    return app.invoke(initial)
