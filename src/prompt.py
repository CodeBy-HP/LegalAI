from langchain_core.prompts import ChatPromptTemplate

ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a strict router. "
                "If the question is about agents, prompt engineering, or adversarial attacks, "
                "return exactly: vectorstore. Otherwise return exactly: web_search. "
                "Return one token only."
            ),
        ),
        ("human", "Question: {question}"),
    ]
)

GRADE_DOC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade document relevance to a question. Return exactly one token: yes or no.",
        ),
        ("human", "Question: {question}\n\nDocument:\n{document}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Rewrite the question to improve retrieval quality while preserving intent. "
                "Return only the rewritten question."
            ),
        ),
        ("human", "Original question: {question}"),
    ]
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a factual assistant. Use only the provided context. "
                "If context is insufficient, clearly say you are not confident."
            ),
        ),
        (
            "human",
            "Conversation history:\n{history}\n\nQuestion:\n{question}\n\nContext:\n{context}",
        ),
    ]
)

GROUNDING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Check whether the answer is fully grounded in the context. Return exactly: yes or no.",
        ),
        ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
    ]
)
