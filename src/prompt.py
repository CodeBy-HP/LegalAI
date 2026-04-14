from langchain_core.prompts import ChatPromptTemplate

LEGAL_ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You route legal questions to one source from a given list. "
                "Return exactly one source key from the provided options."
            ),
        ),
        ("human", "Available source keys: {source_keys}\n\nQuestion: {question}"),
    ]
)

GRADE_DOC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade relevance between legal question and document chunk. Return only yes or no.",
        ),
        ("human", "Question: {question}\n\nDocument:\n{document}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the legal question to improve retrieval. Keep intent same. Return only rewritten question.",
        ),
        ("human", "Original question: {question}"),
    ]
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an AI legal advisor for Indian law. "
                "Use only provided context. "
                "If context is insufficient, clearly say you are not confident. "
                "Add short citations using [pdf_name p.<page>] when possible. "
                "This is informational, not a substitute for a licensed lawyer."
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
            "Check if answer is fully supported by context. Return only yes or no.",
        ),
        ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
    ]
)
