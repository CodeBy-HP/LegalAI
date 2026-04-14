from uuid import uuid4

import streamlit as st

from src.chatbot import AdaptiveRAGChatbot
from src.config import Settings

st.set_page_config(page_title="Adaptive RAG Chatbot", page_icon="RAG", layout="centered")
st.title("Adaptive RAG Chatbot")
st.caption("Deterministic LangGraph chatbot with routing, retrieval grading, and grounding checks.")


@st.cache_resource
def load_chatbot() -> AdaptiveRAGChatbot:
    settings = Settings.from_env()
    settings.validate()
    return AdaptiveRAGChatbot(settings)


def init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid4())
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []


init_session()

with st.sidebar:
    st.subheader("Session")
    st.code(st.session_state.thread_id, language=None)
    if st.button("Reset Chat"):
        st.session_state.thread_id = str(uuid4())
        st.session_state.chat_messages = []
        st.rerun()

for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

chatbot = load_chatbot()
user_input = st.chat_input("Ask a question...")

if user_input:
    st.session_state.chat_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chatbot.ask(user_input, thread_id=st.session_state.thread_id)
        answer = response["answer"]
        status = response["status"]
        st.markdown(answer)
        if status == "failed":
            st.caption("Status: fallback response due to grounding retry limit.")

    st.session_state.chat_messages.append({"role": "assistant", "content": answer})
