from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_openai import AzureChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.config import Settings
from src.prompt import (
    GENERATE_PROMPT,
    GRADE_DOC_PROMPT,
    GROUNDING_PROMPT,
    REWRITE_PROMPT,
    ROUTER_PROMPT,
)
from src.retrieval import build_retriever, web_results_to_documents
from src.schema import GraphState
from src.utility import ask_label, format_history, get_last_user_question

from dotenv import load_dotenv

load_dotenv()


def build_chat_graph(settings: Settings):
    llm = AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_version=settings.azure_openai_api_version,
        azure_deployment=settings.azure_chat_deployment,
        temperature=0,
    )
    retriever = build_retriever(settings)
    web_search_tool = TavilySearchResults(k=settings.web_k)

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

    def route_question(state: GraphState):
        return ask_label(
            llm,
            ROUTER_PROMPT,
            {"question": state["question"]},
            ["vectorstore", "web_search"],
            default="web_search",
        )

    def retrieve(state: GraphState):
        docs = retriever.invoke(state["question"])
        return {"documents": [doc.page_content for doc in docs], "route": "vectorstore"}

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

    def web_search(state: GraphState):
        results = web_search_tool.invoke({"query": state["question"]})
        documents = web_results_to_documents(results)
        return {"documents": documents, "route": "web_search"}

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
            "I am not confident I can provide a grounded answer with the available context. "
            "Please rephrase your question or provide more details."
        )
        return {
            "generation": message,
            "messages": [{"role": "assistant", "content": message}],
            "final_status": "failed",
        }

    builder = StateGraph(GraphState)
    builder.add_node("prepare_question", prepare_question)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("transform_query", transform_query)
    builder.add_node("web_search", web_search)
    builder.add_node("generate", generate)
    builder.add_node("append_answer_message", append_answer_message)
    builder.add_node("final_fail", final_fail)

    builder.add_edge(START, "prepare_question")
    builder.add_conditional_edges(
        "prepare_question",
        route_question,
        {"vectorstore": "retrieve", "web_search": "web_search"},
    )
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
    builder.add_edge("web_search", "generate")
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

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)
