import argparse
import logging

from agent import SYSTEM_PROMPT, LangGraphChatAgent, build_model
from config import load_config
from url_tool import UrlFetcher, build_fetch_tool

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", metavar="TEXT", help="задать один вопрос и выйти",)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    config = load_config()
    fetcher = UrlFetcher(max_bytes=config.fetch_max_bytes, max_chars=config.fetch_max_chars)
    tools = [build_fetch_tool(fetcher)]
    model = build_model(config)

    # Агент в виде графа model -> tools -> model с памятью по thread_id. Базовая конструкция в langgraph
    agent = LangGraphChatAgent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        max_round_trips=config.max_tool_round_trips)

    if args.ask:
        print(agent.chat(args.ask))
        return

    print("Команды: /exit = выход, /reset = очистить историю.")
    while True:
        try:
            user_message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_message:
            continue
        if user_message in {"/exit", "/quit"}:
            break
        if user_message == "/reset":
            agent.reset()
            print("assistant> История очищена.")
            continue

        try:
            answer = agent.chat(user_message)
        except Exception as exc:
            logger.exception("Request failed")
            print(f"error> {exc}")
            continue

        print(f"assistant> {answer}")


if __name__ == "__main__":
    main()
