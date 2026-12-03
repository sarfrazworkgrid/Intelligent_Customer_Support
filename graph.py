import os
from typing import Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

# Load environment variables from .env
load_dotenv()

# Read API key
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Check your .env file."
    )

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
    temperature=0.1
)


class SupportState(TypedDict, total=False):
    query: str
    messages: Sequence[BaseMessage]
    response: str


def respond_to_customer(state: SupportState) -> SupportState:
    messages = state.get("messages") or [HumanMessage(content=state["query"])]
    response = llm.invoke(messages)
    return {"response": str(response.content)}


workflow = StateGraph(SupportState)
workflow.add_node("respond_to_customer", respond_to_customer)
workflow.add_edge(START, "respond_to_customer")
workflow.add_edge("respond_to_customer", END)

graph = workflow.compile()


def get_workflow_diagram() -> str:
    return graph.get_graph().draw_mermaid()