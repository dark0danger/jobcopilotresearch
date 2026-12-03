import argparse
from pathlib import Path

from .graph import build_graph
from .llm import get_llm
from .tools import TOOLS


def run(company: str, role: str, llm, source: str = "notes", trace: bool = False) -> dict:
    graph = build_graph(llm, TOOLS[source])
    state = graph.invoke({"company": company, "role": role, "evidence": [], "trail": []})
    if trace:
        for line in state["trail"]:
            print("  " + line)
    return state


def main() -> None:
    ap = argparse.ArgumentParser(prog="research")
    ap.add_argument("company", nargs="?", default="Northwind Labs")
    ap.add_argument("role", nargs="?", default="ML Engineer")
    ap.add_argument("--source", choices=list(TOOLS), default="wikipedia")
    ap.add_argument("--demo", action="store_true", help="fixed run on the local notes, no key needed")
    ap.add_argument("--trace", action="store_true", help="print each step")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.demo:
        print("demo: scripted run on samples/notes.json\n")
        a.source, a.trace = "notes", True
    state = run(a.company, a.role, get_llm(a.demo), a.source, a.trace)
    if a.out:
        Path(a.out).write_text(state["brief"])
    print("\n" + state["brief"])


if __name__ == "__main__":
    main()
