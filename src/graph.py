from langchain_openai import AzureChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.config import Settings
from src.prompt import (
    GENERATE_PROMPT,
    GRADE_DOC_PROMPT,
    GROUNDING_PROMPT,
    LEGAL_ROUTER_PROMPT,
    REWRITE_PROMPT,
)
from src.retrieval import build_retriever_for_index, load_index_map
from src.schema import GraphState
from src.utility import (
    ask_label,
    format_history,
    get_last_user_question,
    normalize_source_choice,
)


def build_chat_graph(settings: Settings):
    llm = AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=settings.azure_chat_deployment,
        temperature=0,
    )
    index_map = load_index_map(settings.index_map_path)
    if not index_map:
        raise ValueError(
            "No legal index map found. Run: python -m src.ingest after adding PDFs."
        )

    retrievers = {}
    for source_key, index_name in index_map.items():
        retrievers[source_key] = build_retriever_for_index(settings, index_name)

    source_keys = list(index_map.keys())

    def prepare_question(state: GraphState):
        question = state.get("question") or get_last_user_question(state["messages"])
        return {
            "question": question,
            "rewrite_count": state.get("rewrite_count", 0),
            "regen_count": state.get("regen_count", 0),
            "max_rewrites": state.get("max_rewrites", settings.max_rewrites),
            "max_regens": state.get("max_regens", settings.max_regens),
            "final_status": state.get("final_status", "running"),
        }

    def route_source(state: GraphState):
        if len(source_keys) == 1:
            chosen = source_keys[0]
        else:
            raw = llm.invoke(
                LEGAL_ROUTER_PROMPT.format_messages(
                    source_keys=", ".join(source_keys),
                    question=state["question"],
                )
            ).content
            chosen = normalize_source_choice(raw, source_keys, default=source_keys[0])
        return {"source_key": chosen, "index_name": index_map[chosen]}

    def retrieve(state: GraphState):
        docs = retrievers[state["source_key"]].invoke(state["question"])
        return {"documents": [doc.page_content for doc in docs]}

    def grade_documents(state: GraphState):
        relevant = []
        for doc in state.get("documents", []):
            label = ask_label(
                llm,
                GRADE_DOC_PROMPT,
                {"question": state["question"], "document": doc},
                ["yes", "no"],
                default="no",
            )
            if label == "yes":
                relevant.append(doc)
        return {"documents": relevant}

    def decide_after_grading(state: GraphState):
        if state.get("documents"):
            return "generate"
        if state.get("rewrite_count", 0) < state.get("max_rewrites", settings.max_rewrites):
            return "transform_query"
        return "final_fail"

    def transform_query(state: GraphState):
        rewritten = llm.invoke(
            REWRITE_PROMPT.format_messages(question=state["question"])
        ).content.strip()
        return {"question": rewritten, "rewrite_count": state.get("rewrite_count", 0) + 1}

    def generate(state: GraphState):
        history = format_history(state.get("messages", []), keep_last=6)
        context = "\n\n".join(state.get("documents", []))
        answer = llm.invoke(
            GENERATE_PROMPT.format_messages(
                history=history,
                question=state["question"],
                context=context,
            )
        ).content.strip()
        return {"generation": answer, "regen_count": state.get("regen_count", 0) + 1}

    def check_grounding(state: GraphState):
        context = "\n\n".join(state.get("documents", []))
        label = ask_label(
            llm,
            GROUNDING_PROMPT,
            {"context": context, "answer": state.get("generation", "")},
            ["yes", "no"],
            default="no",
        )
        if label == "yes":
            return "grounded"
        if state.get("regen_count", 0) < state.get("max_regens", settings.max_regens):
            return "retry_generate"
        return "final_fail"

    def append_answer_message(state: GraphState):
        return {
            "messages": [{"role": "assistant", "content": state.get("generation", "")}],
            "final_status": "answered",
        }

    def final_fail(state: GraphState):
        message = (
            "I am not confident I can provide a grounded legal answer from the selected law documents. "
            "Please rephrase your question."
        )
        return {
            "generation": message,
            "messages": [{"role": "assistant", "content": message}],
            "final_status": "failed",
        }

    builder = StateGraph(GraphState)
    builder.add_node("prepare_question", prepare_question)
    builder.add_node("route_source", route_source)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("transform_query", transform_query)
    builder.add_node("generate", generate)
    builder.add_node("append_answer_message", append_answer_message)
    builder.add_node("final_fail", final_fail)

    builder.add_edge(START, "prepare_question")
    builder.add_edge("prepare_question", "route_source")
    builder.add_edge("route_source", "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "generate": "generate",
            "transform_query": "transform_query",
            "final_fail": "final_fail",
        },
    )
    builder.add_edge("transform_query", "retrieve")
    builder.add_conditional_edges(
        "generate",
        check_grounding,
        {
            "grounded": "append_answer_message",
            "retry_generate": "generate",
            "final_fail": "final_fail",
        },
    )
    builder.add_edge("append_answer_message", END)
    builder.add_edge("final_fail", END)

    return builder.compile(checkpointer=InMemorySaver())
