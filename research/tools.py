"""LangChain tools the researcher can call."""
import json
import re
from pathlib import Path

import requests
from langchain_core.tools import tool

NOTES = Path("samples/notes.json")


def _words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@tool
def search_notes(query: str) -> str:
    """Search the local notes file and return the best matches as JSON (title, url, text)."""
    q = _words(query)
    docs = json.loads(NOTES.read_text())
    scored = sorted(((len(q & _words(d["title"] + " " + d["text"])), d) for d in docs), key=lambda x: -x[0])
    return json.dumps([d for s, d in scored if s > 0][:3])


@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia and return the top matches as JSON (title, url, text)."""
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": 3},
        headers={"User-Agent": "jobcopilot-research/0.1"},
        timeout=15,
    )
    r.raise_for_status()
    out = []
    for h in r.json()["query"]["search"]:
        title = h["title"]
        text = re.sub(r"<[^>]+>", "", h["snippet"])
        out.append({"title": title, "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"), "text": text})
    return json.dumps(out)


TOOLS = {"notes": search_notes, "wikipedia": search_wikipedia}
