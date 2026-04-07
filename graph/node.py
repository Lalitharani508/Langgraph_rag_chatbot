from langchain_openai import ChatOpenAI
from rag.retriever import get_retriever

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def retrieve_node(state): # Retrieve the context from the vector database
    query = state["messages"][-1].content # Get the last message from the messages list
    retriever = get_retriever() # Get the retriever from the vector database
    docs = retriever.invoke(query)

    context = "\n".join([doc.page_content for doc in docs])

    return {
        "context": context,
        "messages": state["messages"]
    }


def chatbot_node(state):
    context = state["context"]
    messages = state["messages"]

    prompt = f"""
Use the below context to answer:

{context}

Question: {messages[-1].content}
"""

    response = llm.invoke(prompt) # Invoke the LLM with the prompt

    return {
        "messages": messages + [response], # Add the response to the messages   
        "context": context # Add the context to the state
    }