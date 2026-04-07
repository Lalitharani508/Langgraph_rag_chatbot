from typing import TypedDict, Annotated # TypedDict is a dictionary with typed keys
from langchain_core.messages import BaseMessage

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], "chat history"] # chat history is a list of BaseMessage objects
    context: str # context is a string