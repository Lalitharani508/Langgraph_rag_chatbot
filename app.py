import os
from pathlib import Path
from langchain_core.messages import HumanMessage
from rag.loader import load_pdf
from rag.chunking import split_docs
from rag.vectorstore import create_vectorstore
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent  # Get the base directory of the project
load_dotenv(BASE_DIR / ".env") # Load the environment variables from the .env file

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")

# -------------------------
# 1. Load & Index PDF (only first time)
# -------------------------
file_path = BASE_DIR / "data" / "sample.pdf" # Get the path to the PDF file
db_path = BASE_DIR / "db" / "chroma" # Get the path to the Chroma database

if not db_path.exists():
    print("Creating vector DB...")

    docs = load_pdf(str(file_path))
    chunks = split_docs(docs)
    create_vectorstore(chunks)

    print("Vector DB created!")

# -------------------------
# 2. Build Graph
# -------------------------
from graph.graph import build_graph

graph = build_graph()

state = {
    "messages": [],
    "context": ""
}

print("RAG Chatbot started! Type 'exit' to stop.\n")

# -------------------------
# 3. Chat Loop
# -------------------------
while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    state["messages"].append(HumanMessage(content=user_input))

    result = graph.invoke(state)

    answer = result["messages"][-1].content
    print("Bot:", answer)

    state = result