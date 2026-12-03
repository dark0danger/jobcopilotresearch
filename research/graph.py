"""The research agent as a LangGraph state machine.

planner -> researcher (one question per pass) -> reviewer -> back to researcher
or on to writer. The reviewer sends a question back once with a wider query if
nothing was found for it.
"""
import json
import operator
from typing import Annotated, List, TypedDict

from langgraph.graph import END, START, StateGraph

from . import prompts


class State(TypedDict, total=False):
    company: str
    role: str
    questions: List[str]
    cursor: int
    retried: bool
    evidence: Annotated[List[dict], operator.add]
    trail: Annotated[List[str], operator.add]
    brief: str


def _text(msg) -> str:
    return msg.content if hasattr(msg, "content") else str(msg)


def build_graph(llm, search_tool, max_questions: int = 5):
    def planner(state: State):
        msg = llm.invoke(prompts.PLANNER.format(company=state["company"], role=state["role"]))
        qs = [ln.strip("-*0123456789. ").strip() for ln in _text(msg).splitlines() if ln.strip()]
        qs = qs[:max_questions]
        return {"questions": qs, "cursor": 0, "retried": False, "trail": [f"planner: {len(qs)} questions"]}

    def researcher(state: State):
        i = state["cursor"]
        q = state["questions"][i]
        if state.get("retried"):
            q = f"{state['company']} {state['role']} " + q
        hits = json.loads(search_tool.invoke({"query": q}))
        found = [{"question": state["questions"][i], **h} for h in hits]
        return {"evidence": found, "trail": [f"researcher: '{q}' -> {len(hits)} source(s)"]}

    def reviewer(state: State):
        i = state["cursor"]
        have = [e for e in state["evidence"] if e["question"] == state["questions"][i]]
        if not have and not state.get("retried"):
            return {"retried": True, "trail": ["reviewer: nothing found, widening the query"]}
        return {"cursor": i + 1, "retried": False, "trail": [f"reviewer: question {i + 1} done"]}

    def after_review(state: State):
        if state.get("retried"):
            return "researcher"
        return "researcher" if state["cursor"] < len(state["questions"]) else "writer"

    def writer(state: State):
        ev = []
        seen = {}
        for e in state["evidence"]:
            if e["url"] not in seen:
                seen[e["url"]] = len(seen) + 1
                ev.append(f"[{seen[e['url']]}] {e['title']}: {e['text']}")
        msg = llm.invoke(prompts.WRITER.format(company=state["company"], role=state["role"], evidence="\n".join(ev)))
        refs = "\n".join(f"[{n}] {u}" for u, n in seen.items())
        return {"brief": _text(msg).strip() + "\n\n## Sources\n\n" + refs + "\n", "trail": [f"writer: {len(seen)} source(s) cited"]}

    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("reviewer", reviewer)
    g.add_node("writer", writer)
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "reviewer")
    g.add_conditional_edges("reviewer", after_review, {"researcher": "researcher", "writer": "writer"})
    g.add_edge("writer", END)
    return g.compile()
