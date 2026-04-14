from src.config import Settings
from src.graph import build_chat_graph


class AdaptiveRAGChatbot:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.graph = build_chat_graph(settings)

    def ask(self, question: str, thread_id: str) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke(
            {
                "messages": [{"role": "user", "content": question}],
                "max_rewrites": self.settings.max_rewrites,
                "max_regens": self.settings.max_regens,
            },
            config=config,
        )
        return {
            "answer": result.get("generation", ""),
            "status": result.get("final_status", "unknown"),
            "question": result.get("question", question),
            "source_key": result.get("source_key", ""),
            "index_name": result.get("index_name", ""),
        }
