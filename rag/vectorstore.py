from langchain_community.vectorstores import Chroma
from rag.embeddings import get_embeddings

def create_vectorstore(docs):
    return Chroma.from_documents(
        docs,
        embedding=get_embeddings(),
        persist_directory="db/chroma"
    )

def load_vectorstore():
    return Chroma(
        persist_directory="db/chroma",
        embedding_function=get_embeddings()
    )