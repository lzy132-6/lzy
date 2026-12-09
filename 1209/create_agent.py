
from typing import Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
import json
with open("config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

model = ChatOpenAI(
    model="qwen4-max",
    api_key=cfg["api_key"],
    base_url=cfg["base_url"],
    extra_body={"enable_thinking": False}
)

PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}


@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


SUB_SYSTEM = "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。你不能再派发任务。"

worker_agent = create_agent(
    model=model,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
)


class Todo(BaseModel):
    """一条任务。模型每次提交整份列表，并自己填写状态。"""

    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def validate_todos(todos: list) -> list[dict]:
    """整表替换，最多 20 条，只能有一个 in_progress。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    in_progress_count = 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")
        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")
        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


@tool
def todo_write(todos: list[Todo]) -> str:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return f"Error: {exc}"
    return render_todos(validated)


def _final_text(messages: list) -> str:
    """子智能体内部的工具过程不返回，只取最后一条没有工具调用的回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


@tool
def task(prompt: str) -> str:
    """用全新对话启动从智能体，只把最终文字交回主对话。prompt 必须自包含。

    调用前请确保你在上一条 todo_write 里已经把某一项标为 in_progress，
    并把该任务内容完整写进 prompt。从智能体看不到主对话。
    """
    if not prompt.strip():
        return "Error: prompt is required"

    print("\n[Subagent started]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  [sub] {call['name']}: {call['args']}")
    print("[Subagent done]")
    return _final_text(result["messages"])


MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""

master_agent = create_agent(
    model=model,
    tools=[todo_write, task],
    system_prompt=MASTER_PROMPT,
)


def _show(message) -> None:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            print(f"  -> {call['name']}({call['args']})")
        return
    if getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
        return
    print(f"  {message.content}")


if __name__ == "__main__":
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    for event in master_agent.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="updates",
    ):
        for node, update in event.items():
            print(f"\n[{node}]")
            messages = update.get("messages") if isinstance(update, dict) else None
            if messages:
                _show(messages[-1])