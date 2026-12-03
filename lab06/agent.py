import logging
from typing import List
from uuid import uuid4

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from config import Config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты полезный ассистент с доступом к инструменту fetchURL.

Не выдумывай содержимое страниц: если вопрос касается веб-страницы, URL или
онлайн-содержимого, сначала получи её инструментом и опирайся только на результат.
Следуй подсказкам, которые возвращает инструмент, и при необходимости вызывай его
снова с другим адресом. Если получить текстовый источник не удалось, честно
объясни это ограничение.
Отвечай на языке пользователя и указывай URL, который использовал."""


def build_model(config: Config) -> ChatOpenAI:
    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        temperature=config.temperature,
        timeout=config.timeout_seconds,
        max_retries=2,
        use_responses_api=False,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": config.enable_thinking,
            }
        },
    )


def _tool_error_message(exc: Exception) -> str:
    """Сообщение об ошибке инструмента, которое увидит модель."""
    return (f"Инструмент завершился ошибкой: {exc}. Проверь аргументы и попробуй снова или выбери другой источник.")


class LangGraphChatAgent:
    """
    Агент на LangGraph: граф model -> tools -> model.
    """
    def __init__(
        self,
        model: ChatOpenAI,
        tools: List[BaseTool],
        system_prompt: str = SYSTEM_PROMPT,
        max_round_trips: int = 100,
    ) -> None:
        self._model = model.bind_tools(list(tools))
        self._system_prompt = system_prompt
        self._recursion_limit = 2 * max_round_trips + 1
        self._checkpointer = InMemorySaver()
        self._thread_id = str(uuid4())

        builder = StateGraph(MessagesState)
        builder.add_node("model", self._call_model)
        builder.add_node("tools", ToolNode(list(tools), handle_tool_errors=_tool_error_message))
        builder.add_edge(START, "model")
        builder.add_conditional_edges("model", tools_condition, {"tools": "tools", "__end__": END})
        builder.add_edge("tools", "model")
        self._graph = builder.compile(checkpointer=self._checkpointer)

    def _call_model(self, state: MessagesState) -> dict:
        messages = [SystemMessage(self._system_prompt), *state["messages"]]
        return {"messages": [self._model.invoke(messages)]}

    def _config(self) -> dict:
        return {"configurable": {"thread_id": self._thread_id}, "recursion_limit": self._recursion_limit}

    def reset(self) -> None:
        self._checkpointer.delete_thread(self._thread_id)
        self._thread_id = str(uuid4())

    def chat(self, user_message: str) -> str:
        try:
            result = self._graph.invoke({"messages": [("user", user_message)]}, self._config())
        except GraphRecursionError:
            logger.warning("Recursion limit reached: %d graph steps", self._recursion_limit)
            return ("Остановлено: модель превысила максимальное число раундов вызова инструмента.")

        text = _message_text(result["messages"][-1])
        return text if text.strip() else "Модель вернула пустой ответ."


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)
