import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from research import tools
from research.cli import run
from research.graph import build_graph
from research.llm import DEMO_BRIEF, DEMO_PLAN, get_llm


def test_notes_search_ranks_matches():
    hits = json.loads(tools.search_notes.invoke({"query": "interview process ML engineer"}))
    assert hits and hits[0]["id"] == "n2"
    assert json.loads(tools.search_notes.invoke({"query": "zzzz qqqq"})) == []


def test_demo_run_cites_sources():
    s = run("Northwind Labs", "ML Engineer", get_llm(True), "notes")
    assert len(s["questions"]) == 4
    assert "[2]" in s["brief"] and "## Sources" in s["brief"]
    assert "samples/notes.json#n2" in s["brief"]
    assert s["trail"][0].startswith("planner") and s["trail"][-1].startswith("writer")


def test_reviewer_retries_once_then_moves_on():
    llm = FakeListChatModel(responses=["zzzz qqqq", DEMO_BRIEF])
    s = build_graph(llm, tools.search_notes).invoke({"company": "Northwind Labs", "role": "ML Engineer", "evidence": [], "trail": []})
    assert sum("widening" in t for t in s["trail"]) == 1
    assert s["trail"][-1].startswith("writer")
