"""Execution des appels d'outils documentaires deja valides par le plan."""

import json
from functools import wraps

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def retrieval_tools(tools):
    """Executer uniquement les StructuredTool du registre Retrieval dans ToolNode."""
    if not tools:
        return {}
    builder = StateGraph(MessagesState)
    builder.add_node("assistant", lambda state: {})
    builder.add_node("tools", ToolNode(list(tools.values()), handle_tool_errors=False))
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", END)
    graph = builder.compile()

    def wrap(tool):
        @wraps(tool.func)
        def invoke(**params):
            message = AIMessage(content="", tool_calls=[
                {"name": tool.name, "args": params, "id": "retrieval-tool"},
            ])
            reply = graph.invoke({"messages": [message]}, config={"recursion_limit": 5})["messages"][-1]
            if not isinstance(reply, ToolMessage) or reply.status != "success":
                raise ToolException("L'outil documentaire a echoue.")
            return json.loads(reply.content)
        return tool.model_copy(update={"func": invoke})

    return {name: wrap(tool) for name, tool in tools.items()}
