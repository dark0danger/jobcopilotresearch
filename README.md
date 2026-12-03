# Job Copilot research agent

An autonomous research agent built with LangGraph and LangChain. Give it a company and a role and it plans its own research questions, searches for sources, checks that each question got an answer, and writes an interview prep brief with numbered citations.

Same use case in two more repos: [single agent](https://github.com/dark0danger/jobcopilotagent) and [swarm and supervisor](https://github.com/dark0danger/jobcopilotswarm).

## How it works

```mermaid
flowchart LR
    S([start]) --> P[planner]
    P --> R[researcher]
    R --> V[reviewer]
    V -->|next question or retry| R
    V -->|all questions done| W[writer]
    W --> E([end])
```

| Node | Does |
|---|---|
| planner | Asks the LLM for four research questions about the company and role |
| researcher | Takes one question, calls a LangChain search tool, stores the sources |
| reviewer | If a question found nothing, sends it back once with the company and role added. Otherwise moves to the next question |
| writer | Asks the LLM for the brief, using only the collected sources, then adds the source list |

The state (questions, evidence, a step trail, the brief) is a typed dict that every node reads and updates.

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/dark0danger/jobcopilotresearch.git
cd jobcopilotresearch
pip install -r requirements.txt
export GROQ_API_KEY=...        # free key from console.groq.com
python -m research "Northwind Labs" "ML Engineer" --trace --out brief.md
```

Sources are chosen with `--source`. `wikipedia` is the default and searches Wikipedia live. `notes` searches `samples/notes.json`, a small file of company notes you can replace with your own.

## Demo without a key

```bash
python -m research --demo
```

The demo runs the same graph on the notes file with a fixed script in place of the model, and prints each step.

## Tests

```bash
pytest -q
```

They cover the notes search, a full run with citations, and the reviewer retry.

## Layout

```
research/graph.py    the LangGraph graph
research/tools.py    LangChain search tools
research/prompts.py  planner and writer prompts
research/llm.py      Groq setup and the demo script
research/cli.py      command line
samples/notes.json   example notes
tests/
```
