from langgraph.graph import StateGraph, START, END
from graph.state import ChatState
from graph.node import retrieve_node, chatbot_node

def build_graph():
    builder = StateGraph(ChatState)

    builder.add_node("retrieve", retrieve_node)
    builder.add_node("chatbot", chatbot_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "chatbot")
    builder.add_edge("chatbot", END)

    return builder.compile()