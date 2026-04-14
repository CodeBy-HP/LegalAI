from langchain_core.messages import AnyMessage


def get_last_user_question(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if getattr(message, "type", "") == "human":
            return message.content
    return ""


def normalize_label(raw: str, allowed: list[str], default: str) -> str:
    value = (raw or "").strip().lower()
    return value if value in allowed else default


def ask_label(llm, prompt, variables: dict, allowed: list[str], default: str) -> str:
    response = llm.invoke(prompt.format_messages(**variables)).content
    return normalize_label(response, allowed, default)


def format_history(messages: list[AnyMessage], keep_last: int = 6) -> str:
    lines = []
    for message in messages[-keep_last:]:
        role = "user" if message.type == "human" else "assistant"
        lines.append(f"{role}: {message.content}")
    return "\n".join(lines)


def normalize_source_choice(raw: str, allowed: list[str], default: str) -> str:
    value = (raw or "").strip()
    if value in allowed:
        return value
    lower_map = {item.lower(): item for item in allowed}
    return lower_map.get(value.lower(), default)
