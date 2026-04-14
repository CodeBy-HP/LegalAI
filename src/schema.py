from typing import List

from langgraph.graph import MessagesState


class GraphState(MessagesState):
    question: str
    route: str
    documents: List[str]
    generation: str
    rewrite_count: int
    regen_count: int
    max_rewrites: int
    max_regens: int
    final_status: str
