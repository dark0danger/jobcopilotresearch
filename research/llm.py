import os

from langchain_core.language_models.fake_chat_models import FakeListChatModel

DEMO_PLAN = """What does Northwind Labs do
How does the engineering team work
What is the ML Engineer interview process
What do ML engineers get paid"""

DEMO_BRIEF = """# Northwind Labs, ML Engineer

## Company
Northwind Labs builds computer vision and search models for logistics customers [1].

## Team
Models are served behind FastAPI services on Kubernetes. The team moved from batch jobs to a serving layer with Docker and cut latency by caching embeddings [1][3].

## Interview
Recruiter call, a Python coding round, a system design round on model serving, then the hiring manager [2].

## Pay
Offers vary a lot by city, and remote roles often follow the hiring country's band [4].

## Questions to prepare
- How would you serve an image model with low latency?
- Walk through a RAG service you built.
- What would you do first on Kubernetes if you had not used it before?"""


def get_llm(demo: bool = False):
    if demo:
        return FakeListChatModel(responses=[DEMO_PLAN, DEMO_BRIEF])
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set GROQ_API_KEY (free key from console.groq.com) or use --demo.")
    from langchain_groq import ChatGroq

    return ChatGroq(model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"), api_key=key, temperature=0.2)
