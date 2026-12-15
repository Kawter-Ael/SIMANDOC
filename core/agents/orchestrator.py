"""Sous-graphes specialises et routage metier du RAG."""

from functools import partial
from time import monotonic
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from core import agent
from .tracing import publish
from .tools import retrieval_tools

RETRIEVAL = "retrieval_agent"
REASONING = "reasoning_agent"
VALIDATION = "validation_agent"
STEPS = {
    RETRIEVAL: ("analyze", "plan", "retrieve", "rewrite", "clarify"),
    REASONING: ("evaluate", "context", "generate"),
    VALIDATION: ("validate",),
}
OWNER = {step: name for name, steps in STEPS.items() for step in steps}
TOOLS = {
    RETRIEVAL: {"search_text", "search_images", "search_tables", "search_hybrid", "extract_ocr"},
    REASONING: {"rerank_evidence", "build_context", "generate_answer"},
    VALIDATION: {"validate_answer"},
}


class MultiAgentState(agent.AgentState, total=False):
    """Conserver le contrat AgentState et la prochaine operation autorisee."""

    deadline: float
    next_step: str
    decision: Literal["NEEDS_RETRIEVAL", "NEEDS_CLARIFICATION", "INSUFFICIENT_EVIDENCE",
                      "EVIDENCE_READY", "ANSWER_READY", "NEEDS_CORRECTION", "APPROVED", "ABSTENTION"]


def _decision(step, target, state):
    """Classer chaque transition a partir des decisions deterministes."""
    if target == "clarify" or step == "clarify":
        return "NEEDS_CLARIFICATION"
    if target == "rewrite":
        return "NEEDS_RETRIEVAL"
    if step == "validate":
        if target == "generate":
            return "NEEDS_CORRECTION"
        return "APPROVED" if state["validation_status"] == "valid" else "ABSTENTION"
    if target == "validate":
        return "ANSWER_READY"
    if target == "finalize":
        return "INSUFFICIENT_EVIDENCE" if step == "evaluate" else "ABSTENTION"
    return "EVIDENCE_READY" if target in {"evaluate", "context"} else "NEEDS_RETRIEVAL"


def _step(name, function, verify):
    """Adapter un noeud existant a son sous-graphe sans modifier son contrat RAG."""
    execute = agent._with_graph_trace(name, function, verify)

    def run(state):
        if monotonic() >= state["deadline"]:
            raise TimeoutError("Budget global du graphe atteint.")
        usage = {}
        token = agent.rag.MODEL_USAGE.set(usage)
        try:
            update = execute(state)
        finally:
            agent.rag.MODEL_USAGE.reset(token)
        if usage:
            update["trace"][-1]["tokens"] = usage
        merged = state | update
        target = agent._GRAPH_ROUTES[name][0](merged) if name in agent._GRAPH_ROUTES else "finalize"
        if name == "validate" and target == "finalize":
            report = merged.get("validation") or {}
            if (merged["status"] == "pending" and merged["validation_status"] == "invalid"
                    and merged["iteration"] < merged["max_iterations"]
                    and merged["correction_count"] == 0
                    and report.get("source_vérifiée") and report.get("preuves_insuffisantes")
                    and any(not item["passage_retrouvé"] for item in report.get("affirmations", []))):
                target = "rewrite"
                update.update(evidence_sufficient=False, response=None)
        decision = _decision(name, target, merged)
        update["trace"][-1].update(agent=OWNER[name], decision=decision)
        return update | {"next_step": target, "decision": decision}

    return run


def _specialist(steps, functions, verify):
    """Compiler le parcours interne; rendre la main lorsque la specialite change."""
    child = StateGraph(MultiAgentState)
    for step in steps:
        child.add_node(step, _step(step, functions[step], verify))
        targets = agent._GRAPH_ROUTES.get(step, (None, []))[1]
        edges = {target: target for target in targets if target in steps}
        child.add_conditional_edges(step, lambda state: state["next_step"]
                                    if state["next_step"] in steps else END, edges | {END: END})
    child.add_conditional_edges(START, lambda state: state["next_step"], list(steps))
    return child.compile()


class MultiAgentGraph:
    """Adapter le streaming imbrique au contrat attendu par Streamlit."""

    def __init__(self, graph):
        self.graph = graph

    def invoke(self, state, config):
        """Executer le graphe sans transmettre son etat aux traceurs automatiques."""
        with tracing_context(enabled=False):
            result = self.graph.invoke(state, config=config)
        publish(result["trace"], result["status"])
        return result

    def stream(self, state, config, stream_mode):
        """Diffuser les etapes internes avec les noms existants."""
        with tracing_context(enabled=False):
            for namespace, update in self.graph.stream(
                    state, config=config, stream_mode=stream_mode, subgraphs=True):
                if "finalize" in update:
                    final = update["finalize"]
                    publish(final["trace"], final["status"])
                events = {name: payload for name, payload in update.items()
                          if name in (*OWNER, "finalize") and isinstance(payload, dict)}
                if events:
                    yield events

    def get_graph(self):
        """Exposer le graphe compile pour le rendu Mermaid local."""
        return self.graph.get_graph(xray=True)


def build_multi_agent_graph(store, *, registry=None, generate=None, model=None,
                            classification_options=None, plan_options=None,
                            generation_options=None, verify=None, timeout=600):
    """Composer les trois specialistes et appliquer les gardes avant chaque etape."""
    tools = (agent.create_tool_registry(store, generate=generate, model=model)
             if registry is None else registry)
    scoped = {name: {key: tool for key, tool in tools.items() if key in allowed}
              for name, allowed in TOOLS.items()}
    scoped[RETRIEVAL] = retrieval_tools(scoped[RETRIEVAL])
    analysis = classification_options or {}
    functions = {
        "analyze": partial(agent.analyze_node, **analysis),
        "plan": partial(agent.plan_node, registry=scoped[RETRIEVAL], **(plan_options or {})),
        "retrieve": partial(agent.retrieve_node, registry=scoped[RETRIEVAL], store=store),
        "rewrite": partial(agent.rewrite_node, registry=scoped[RETRIEVAL], plan_options=plan_options),
        "clarify": partial(agent.clarify_node, document_title=analysis.get("document_title")),
        "evaluate": agent.evaluate_node,
        "context": partial(agent.context_node, registry=scoped[REASONING]),
        "generate": partial(agent.generate_node, registry=scoped[REASONING], **(generation_options or {})),
        "validate": partial(agent.validate_node, registry=scoped[VALIDATION]),
    }

    def security(state):
        """Demarrer le budget et revérifier l'autorisation serveur."""
        if verify is not None:
            verify()
        return {"next_step": "analyze", "deadline": monotonic() + timeout}

    final_node = agent._with_graph_trace("finalize", agent.finalize_node, verify)

    def finalize(state):
        """Refuser la publication quand le budget global est epuise."""
        if monotonic() >= state["deadline"]:
            raise TimeoutError("Budget global du graphe atteint.")
        return final_node(state)

    graph = StateGraph(MultiAgentState)
    graph.add_node("security_governance", security)
    graph.add_edge(START, "security_governance")
    graph.add_edge("security_governance", RETRIEVAL)
    graph.add_node("finalize", finalize)
    graph.add_edge("finalize", END)
    destinations = {RETRIEVAL: [REASONING], REASONING: [RETRIEVAL, VALIDATION],
                    VALIDATION: [REASONING, RETRIEVAL]}
    for name, steps in STEPS.items():
        graph.add_node(name, _specialist(steps, functions, verify))
        graph.add_conditional_edges(name, lambda state: OWNER.get(state["next_step"], "finalize"),
                                    [*destinations[name], "finalize"])
    compiled = graph.compile()
    compiled.step_timeout = timeout
    return MultiAgentGraph(compiled)
