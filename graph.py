"""Multi-agent workflow built with LangGraph.

Graph shape:

    START -> planner -> worker -> critic -> END
                            ^         |
                            └── retry (if critic flags a failure) ──┘

The planner breaks the incoming prompt into a concrete task, the worker
produces an answer, and the critic reviews it against simple quality
checks. If the critic rejects the output, the worker gets one retry with
the critic's feedback appended before the graph terminates either way.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.agents.models import complete, select_model_for_task


class WorkflowState(TypedDict, total=False):
    prompt: str
    plan: str
    draft: str
    critique: str
    approved: bool
    retries: int
    model_used: str


MAX_RETRIES = 1


def planner_node(state: WorkflowState) -> WorkflowState:
    model = select_model_for_task("planner")
    plan = complete(
        f"Break this request into a short, concrete plan:\n{state['prompt']}",
        model=model,
        step_name="planner",
    ).text
    return {"plan": plan, "model_used": model}


def worker_node(state: WorkflowState) -> WorkflowState:
    model = select_model_for_task("worker")
    feedback = f"\nPrevious feedback to address: {state['critique']}" if state.get("critique") else ""
    draft = complete(
        f"Plan:\n{state['plan']}\n\nWrite the final answer for:\n{state['prompt']}{feedback}",
        model=model,
        step_name="worker",
    ).text
    return {"draft": draft}


def critic_node(state: WorkflowState) -> WorkflowState:
    model = select_model_for_task("critic")
    critique = complete(
        f"Review this answer for correctness and clarity. Reply APPROVE or REVISE with a one-line reason:\n{state['draft']}",
        model=model,
        step_name="critic",
    ).text
    approved = "APPROVE" in critique.upper()
    return {
        "critique": critique,
        "approved": approved,
        "retries": state.get("retries", 0) + (0 if approved else 1),
    }


def should_retry(state: WorkflowState) -> str:
    if state.get("approved") or state.get("retries", 0) > MAX_RETRIES:
        return "end"
    return "retry"


def build_graph():
    graph = StateGraph(WorkflowState)
    graph.add_node("planner", planner_node)
    graph.add_node("worker", worker_node)
    graph.add_node("critic", critic_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "worker")
    graph.add_edge("worker", "critic")
    graph.add_conditional_edges("critic", should_retry, {"retry": "worker", "end": END})

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_workflow(prompt: str) -> WorkflowState:
    graph = get_graph()
    initial_state: WorkflowState = {"prompt": prompt, "retries": 0}
    return graph.invoke(initial_state)
