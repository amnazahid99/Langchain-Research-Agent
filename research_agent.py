"""
Research AI Agent

A AI-based research assistant that leverages web search, Wikipedia,
and arXiv to gather and synthesize information on any topic.

It contains the following features:
✔ HITL approve / edit / reject
✔ SqliteSaver persistence
✔ Command(resume=...) graph continuation
"""

import time
import functools
import json
from datetime import datetime

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool

from langchain_community.tools import (
    DuckDuckGoSearchResults,
    WikipediaQueryRun,
    ArxivQueryRun
)

from langchain_community.utilities import (
    DuckDuckGoSearchAPIWrapper,
    WikipediaAPIWrapper,
    ArxivAPIWrapper
)

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from langchain.agents import create_agent
from langchain_ollama import ChatOllama


# ============================================================
# REAL MIDDLEWARE
# ============================================================

def retry_middleware(max_retries=2, backoff_factor=1.5):

    def decorator(func):

        @functools.wraps(func)
        def wrapper(*args, **kwargs):

            delay = 1.0

            for attempt in range(max_retries + 1):

                try:
                    return func(*args, **kwargs)

                except Exception as e:

                    if attempt == max_retries:
                        print(f"[Middleware] Tool '{func.__name__}' failed after {max_retries} retries: {e}")
                        raise

                    print(f"[Middleware] Attempt {attempt + 1} failed. Retrying in {delay:.1f}s...")
                    time.sleep(delay)
                    delay *= backoff_factor

        return wrapper

    return decorator


def error_handler_middleware(func):

    @functools.wraps(func)
    def wrapper(*args, **kwargs):

        try:
            return func(*args, **kwargs)

        except Exception as e:
            print(f"[Middleware] Error in tool '{func.__name__}': {e}")
            return f"Tool error: {str(e)}"

    return wrapper


class ToolCallLimiter:

    def __init__(self, limit=10):
        self.limit = limit
        self.count = 0

    def check(self, tool_name: str):

        if self.count >= self.limit:
            print(f"[Middleware] Tool call limit ({self.limit}) reached.")
            return False

        self.count += 1
        print(f"[Middleware] Tool call {self.count}/{self.limit}: '{tool_name}'")

        return True

    def reset(self):
        self.count = 0


tool_limiter = ToolCallLimiter(limit=10)


# ============================================================
# RESEARCH TOOLS
# ============================================================

ddgs_wrapper = DuckDuckGoSearchAPIWrapper(max_results=5)

ddgs_tool = DuckDuckGoSearchResults(
    api_wrapper=ddgs_wrapper,
    name="web_search",
    description="Search the web using DuckDuckGo for current information."
)

wiki_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)

wiki_tool = WikipediaQueryRun(
    api_wrapper=wiki_wrapper,
    name="wikipedia",
    description="Search Wikipedia for encyclopedia-style information."
)

arxiv_wrapper = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=2000)

arxiv_tool = ArxivQueryRun(
    api_wrapper=arxiv_wrapper,
    name="arxiv",
    description="Search arXiv for academic papers and research."
)


@tool
@error_handler_middleware
@retry_middleware(max_retries=2, backoff_factor=1.5)
def get_current_datetime() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


tools = [ddgs_tool, wiki_tool, arxiv_tool, get_current_datetime]


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_RESEARCH_PROMPT = """
You are a professional Research AI Agent.

Guidelines:
• Use tools when necessary
• Combine multiple sources
• Provide structured responses
• Keep answers concise but informative
"""


# ============================================================
# AGENT CREATION
# ============================================================

def create_research_agent():

    llm = ChatOllama(
        model="minimax-m2.5:cloud",
        temperature=0
    )

    memory = SqliteSaver.from_conn_string("research_agent.db")

    agent = create_agent(
        llm,
        tools,
        system_prompt=SYSTEM_RESEARCH_PROMPT,
        checkpointer=memory,
        interrupt_before=["tools"]
    )

    return agent


# ============================================================
# HUMAN IN THE LOOP
# ============================================================

def handle_human_approval(agent, config):

    state = agent.get_state(config)
    last_message = state.values["messages"][-1]

    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return Command(resume=True)

    print("\n[Human-in-the-Loop] Agent proposes tool usage:\n")

    for tc in last_message.tool_calls:
        print(f"Tool: {tc['name']}")
        print(f"Arguments: {tc['args']}")
        print("------")

    for tc in last_message.tool_calls:
        if not tool_limiter.check(tc["name"]):
            return Command(resume=False)

    while True:

        decision = input(
            "\nApprove tool call?\n"
            "[y] approve\n"
            "[e] edit arguments\n"
            "[n] reject\n> "
        ).lower()

        if decision == "y":

            return Command(resume=True)

        elif decision == "e":

            for tc in last_message.tool_calls:

                print(f"\nEditing tool: {tc['name']}")
                print(f"Current args: {tc['args']}")

                new_args = input("Enter new arguments as JSON:\n")

                try:
                    tc["args"] = json.loads(new_args)

                except:
                    print("Invalid JSON. Keeping original args.")

            return Command(resume=True)

        elif decision == "n":

            return Command(
                resume=False,
                update={
                    "messages": [
                        HumanMessage(
                            content="Tool usage rejected. Provide answer without tools."
                        )
                    ]
                }
            )

        else:

            print("Invalid input.")


# ============================================================
# STREAM RESPONSE
# ============================================================

def stream_response(agent, query, config):

    tool_limiter.reset()

    input_messages = {
        "messages": [
            HumanMessage(content=query)
        ]
    }

    for chunk in agent.stream(
        input_messages,
        config,
        stream_mode="values"
    ):

        last_message = chunk["messages"][-1]

        if isinstance(last_message, AIMessage):

            if last_message.content:
                print(f"\nAgent: {last_message.content}")

            elif last_message.tool_calls:
                print("\n[Agent preparing tool call...]")

    command = handle_human_approval(agent, config)

    result = agent.invoke(command, config)

    final_message = result["messages"][-1]

    if isinstance(final_message, AIMessage):
        print(f"\nAgent: {final_message.content}")


# ============================================================
# BANNER 
# ============================================================

def banner():

    purple = "\033[95m"
    pink = "\033[38;5;213m"
    blue = "\033[94m"
    white = "\033[97m"
    gold = "\033[93m"
    reset = "\033[0m"

    print(pink + r"""
██████╗ ███████╗███████╗███████╗ █████╗ ██████╗  ██████╗██╗  ██╗
██╔══██╗██╔════╝██╔════╝██╔════╝██╔══██╗██╔══██╗██╔════╝██║  ██║
██████╔╝█████╗  ███████╗█████╗  ███████║██████╔╝██║     ███████║
██╔══██╗██╔══╝  ╚════██║██╔══╝  ██╔══██║██╔══██╗██║     ██╔══██║
██║  ██║███████╗███████║███████╗██║  ██║██║  ██║╚██████╗██║  ██║
╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝
""" + reset)

    print(purple + r"""
 █████╗  ██████╗ ███████╗███╗   ██╗████████╗
██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝
███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║   
██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║   
██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║   
╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝   
""" + reset)

    print(blue + "────────────────────────────────────────────────────" + reset)
    print(white + " 🔍 Web Search    📚 Wikipedia    📄 arXiv    ⏱ DateTime " + reset)
    print(blue + "────────────────────────────────────────────────────" + reset)

    print(gold + " ✦ Intelligent Research   •   Multi-Source   •   AI Powered ✦\n" + reset)
    print(purple + " Type 'quit', 'exit', or 'q' to stop.\n" + reset)


# ============================================================
# MAIN
# ============================================================

def main():

    banner()

    agent = create_research_agent()

    config = {
        "configurable": {
            "thread_id": "research-session-1"
        }
    }

    while True:

        try:
            query = input("You: ").strip()

        except (KeyboardInterrupt, EOFError):

            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "q"):

            print("\nGoodBye! Happy Researching!")
            break

        try:

            stream_response(
                agent,
                query,
                config
            )

        except Exception as err:

            print(f"Error: {err}")


main()